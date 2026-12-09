"""Exact consecutive-cell covering search on an NVIDIA GPU (Python 3, CUDA driver and NVRTC).

Example from the project root: python src/cuda/fork_cuda.py 10 374
The default looks for a run of at least the requested length. --island asks
for exactly that length with both neighboring cells unhit; this test alone
cannot exclude a longer run. See notebooks/fork_exploration.ipynb for the left-edge proof.
"""

import argparse
from array import array
import ctypes as ct
from ctypes.util import find_library
from itertools import product
import hashlib
import json
import os
from pathlib import Path
import sys
import time


PTR = ct.c_void_p
INT = ct.c_int
WORD = ct.c_uint64
SIZE = ct.c_size_t
STRING = ct.c_char_p
LOW64 = (1 << 64) - 1


def checked(function, *args):
    status = function(*args)
    if status:
        raise RuntimeError(f"{function.__name__} returned status {status}")


def load_nvrtc(explicit_path):
    if os.name != "nt":
        return ct.CDLL(explicit_path or find_library("nvrtc") or "libnvrtc.so")
    candidates = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    else:
        directories = []
        if os.getenv("CUDA_PATH"):
            directories.append(Path(os.environ["CUDA_PATH"]) / "bin")
        toolkit = Path(os.environ["ProgramFiles"]) / "NVIDIA GPU Computing Toolkit/CUDA"
        directories.extend(sorted(toolkit.glob("v*/bin"), reverse=True))
        directories.extend(Path(p) for p in os.get_exec_path() if p)
        ollama = Path(os.environ["LOCALAPPDATA"]) / "Programs/Ollama/lib/ollama"
        directories.extend(sorted(ollama.glob("cuda_v*"), reverse=True))
        for directory in directories:
            for subdir in (directory, directory / "x64"):
                candidates.extend(sorted(subdir.glob("nvrtc64_*.dll"), reverse=True))
    for candidate in candidates:
        if candidate.is_file() and ".alt." not in candidate.name:
            candidate = candidate.resolve()
            os.environ["PATH"] = str(candidate.parent) + os.pathsep + os.environ["PATH"]
            return ct.WinDLL(str(candidate))
    raise RuntimeError("Cannot locate NVRTC. Use --nvrtc PATH_TO_LIBRARY.")


class Cuda:
    def __init__(self, words, passes, length, nvrtc_path, dynamic=0):
        nvrtc = load_nvrtc(nvrtc_path)
        self.driver = ct.WinDLL("nvcuda.dll") if os.name == "nt" else ct.CDLL("libcuda.so.1")
        driver = self.driver
        checked(driver.cuInit, 0)
        self.device = INT()
        checked(driver.cuDeviceGet, ct.byref(self.device), 0)
        context = PTR()
        checked(driver.cuDevicePrimaryCtxRetain, ct.byref(context), self.device)
        checked(driver.cuCtxSetCurrent, context)

        major, minor = INT(), INT()
        checked(driver.cuDeviceGetAttribute, ct.byref(major), 75, self.device)
        checked(driver.cuDeviceGetAttribute, ct.byref(minor), 76, self.device)
        count = INT()
        checked(nvrtc.nvrtcGetNumSupportedArchs, ct.byref(count))
        archs = (INT * count.value)()
        checked(nvrtc.nvrtcGetSupportedArchs, archs)
        arch = max(a for a in archs if a <= 10 * major.value + minor.value)

        definitions = f"#define Words {words}\n#define PassCount {passes}\n#define Length {length}\n"
        definitions += f"#define DynamicPasses {dynamic}\n"
        source = definitions.encode() + Path(__file__).with_suffix(".cu").read_bytes()
        program = PTR()
        checked(nvrtc.nvrtcCreateProgram, ct.byref(program), source, b"fork_cuda.cu", 0, None, None)
        try:
            options = (STRING * 2)(f"--gpu-architecture=compute_{arch}".encode(), b"--std=c++17")
            status = nvrtc.nvrtcCompileProgram(program, len(options), options)
            if status:
                size = SIZE()
                checked(nvrtc.nvrtcGetProgramLogSize, program, ct.byref(size))
                log = ct.create_string_buffer(size.value)
                checked(nvrtc.nvrtcGetProgramLog, program, log)
                raise RuntimeError(log.value.decode(errors="replace"))
            size = SIZE()
            checked(nvrtc.nvrtcGetPTXSize, program, ct.byref(size))
            ptx = ct.create_string_buffer(size.value)
            checked(nvrtc.nvrtcGetPTX, program, ptx)
        finally:
            checked(nvrtc.nvrtcDestroyProgram, ct.byref(program))
        self.module, self.kernel = PTR(), PTR()
        checked(driver.cuModuleLoadData, ct.byref(self.module), ct.cast(ptx, PTR))
        checked(driver.cuModuleGetFunction, ct.byref(self.kernel), self.module, b"advance")
        self.buffers = set()

    def allocate(self, size):
        address = WORD()
        checked(self.driver.cuMemAlloc_v2, ct.byref(address), SIZE(size))
        self.buffers.add(address.value)
        return address

    def upload(self, values):
        size = len(values) * values.itemsize
        address = self.allocate(size)
        checked(self.driver.cuMemcpyHtoD_v2, address, PTR(values.buffer_info()[0]), SIZE(size))
        return address

    def release(self, address):
        checked(self.driver.cuMemFree_v2, address)
        self.buffers.remove(address.value)

    def clear(self):
        for address in tuple(self.buffers):
            self.release(WORD(address))

    def close(self):
        self.clear()
        checked(self.driver.cuModuleUnload, self.module)
        checked(self.driver.cuDevicePrimaryCtxRelease_v2, self.device)


def hits(length, period, distance, phase):
    mask = 0
    for residue in (phase, (phase + distance) % period):
        for x in range(residue, length, period):
            mask |= 1 << x
    return mask


def base_configurations(length, fixed, phases, hit_masks, reflection=None):
    roots = []

    def visit(i, holes, choices):
        if i == len(fixed):
            roots.append((holes, choices))
            return
        p = fixed[i]
        options = [(a, holes & ~hit_masks[p][a]) for a in phases[p]]
        for a, missing in options:
            if reflection and i < 2:
                # For an island, reversing the cells exchanges the endpoints.
                # Canonicalize only the first two passes, before dominance pruning.
                prefix = choices + (a,)
                mirrored = tuple(reflection[j][b] for j, b in zip(fixed, prefix))
                if prefix > mirrored:
                    continue
            if i >= 2 and any(
                b != a and other & ~missing == 0 and (other != missing or b < a)
                for b, other in options
            ):
                continue
            visit(i + 1, missing, choices + (a,))

    visit(0, (1 << length) - 1, ())
    # LIFO order visits the promising, small-hole configurations first.
    roots.sort(key=lambda root: -root[0].bit_count())
    return roots


def undominated(holes, choices, masks, period, gap):
    """Keep maximal sets of hits, breaking ties by phase number."""
    actual = {a: holes & masks[a] for a in choices}
    if not any(actual.values()):
        return choices[:1]
    result = []
    for a, hit in actual.items():
        if not hit:
            continue
        # A different phase sharing a cell must share one of these two residues.
        for b in ((a - gap) % period, (a + gap) % period):
            other = actual.get(b, 0)
            if (hit & ~other) == 0 and (other != hit or b < a):
                break
        else:
            result.append(a)
    return result


def append_table(length, words, period, gap, phases, hit_masks, columns, supports):
    masks = [hit_masks[a] for a in phases]
    masks.extend([0] * (64 - len(masks)))
    for w in range(words):
        columns.extend((mask >> (64 * w)) & LOW64 for mask in masks)
    mapped = {a: 1 << i for i, a in enumerate(phases)}
    residues = [mapped.get(r, 0) | mapped.get((r - gap) % period, 0) for r in range(period)]
    supports.extend((residues * ((length + period - 1) // period))[:length])


def search_partition(gpu, length, periods, gaps, fixed, shared, wide, roots, phase_lists,
                     hit_masks, batch, mode):
    words = (length + 63) // 64
    tail = shared + wide
    passes = len(tail)
    stride = 8 * (5 * words + passes + 1)
    columns = array("Q")
    supports = array("Q")
    slots = {}
    for j in shared:
        choices = phase_lists[j]
        append_table(length, words, periods[j], gaps[j], choices, hit_masks[j], columns, supports)
        slots[j] = {a: 1 << i for i, a in enumerate(choices)}

    states = array("Q")
    root_choices = []
    full_mask = (1 << passes) - 1
    for holes, prefix in roots:
        choices = {j: undominated(holes, phase_lists[j], hit_masks[j], periods[j], gaps[j])
                   for j in tail}
        domains = [sum(slots[j][a] for a in choices[j]) for j in shared]
        hole_words = [(holes >> (64 * w)) & LOW64 for w in range(words)]
        groups = [[choices[j][i:i + 64] for i in range(0, len(choices[j]), 64)] for j in wide]
        # Most wide passes now fit in one word. Split every exceptional list exhaustively.
        for partition in product(*groups):
            for j, phases in zip(wide, partition):
                append_table(length, words, periods[j], gaps[j], phases, hit_masks[j], columns, supports)
            index = len(root_choices)
            root_choices.append((prefix, partition))
            states.extend(hole_words)
            states.extend(domains)
            states.extend((1 << len(phases)) - 1 for phases in partition)
            states.append((index << 32) | full_mask)
            states.extend(hole_words + hole_words + [0] * (2 * words))

    driver = gpu.driver
    top = len(root_choices)
    capacity = max(top + 128 * batch, 1024)
    stack = gpu.allocate(stride * capacity)
    scratch = gpu.allocate(stride * batch * 64)
    dc, ds = gpu.upload(columns), gpu.upload(supports)
    checked(driver.cuMemcpyHtoD_v2, stack, PTR(states.buffer_info()[0]), SIZE(len(states) * 8))
    counter, winner, answer = gpu.allocate(4), gpu.allocate(4), gpu.allocate(stride)
    checked(driver.cuMemsetD32_v2, winner, 0, SIZE(1))
    nodes = 0
    started = time.monotonic()
    next_report = started + 30
    untouched = top
    while top:
        count = min(batch, top)
        top -= count
        untouched = min(untouched, top)
        args = [WORD(stack.value + top * stride), INT(count), dc, ds, scratch, counter, winner, answer]
        pointers = (PTR * len(args))(*(ct.cast(ct.byref(a), PTR) for a in args))
        checked(driver.cuMemsetD32_v2, counter, 0, SIZE(1))
        checked(driver.cuLaunchKernel, gpu.kernel, (count + 3) // 4, 1, 1, 128, 1, 1, 0, PTR(), pointers, None)
        children, found = INT(), INT()
        checked(driver.cuMemcpyDtoH_v2, ct.byref(children), counter, SIZE(4))
        checked(driver.cuMemcpyDtoH_v2, ct.byref(found), winner, SIZE(4))
        nodes += count
        if found.value:
            state = array("Q", [0]) * (stride // 8)
            checked(driver.cuMemcpyDtoH_v2, PTR(state.buffer_info()[0]), answer, SIZE(stride))
            result = [None] * len(periods)
            prefix, partition = root_choices[state[words + passes] >> 32]
            for j, a in zip(fixed, prefix):
                result[j] = a
            options = [phase_lists[j] for j in shared] + list(partition)
            for j, choices, domain in zip(tail, options, state[words:words + passes]):
                result[j] = choices[(domain & -domain).bit_length() - 1]
            cover = lambda x: any((x - a) % p in (0, d) for a, p, d in zip(result, periods, gaps))
            if (not all(cover(x) for x in range(length)) or
                (mode != "free" and cover(-1)) or (mode == "both" and cover(length))):
                raise RuntimeError("Independent witness check failed")
            return result, nodes

        size = children.value
        if not 0 <= size <= 64 * count:
            raise RuntimeError("Invalid frontier size")
        if top + size > capacity:
            capacity = max(2 * capacity, top + size)
            replacement = gpu.allocate(capacity * stride)
            checked(driver.cuMemcpyDtoD_v2, replacement, stack, SIZE(top * stride))
            gpu.release(stack)
            stack = replacement
        if size:
            checked(driver.cuMemcpyDtoD_v2, WORD(stack.value + top * stride), scratch, SIZE(size * stride))
        top += size
        now = time.monotonic()
        if now >= next_report:
            print(f"{nodes:,} states checked, {untouched:,}/{len(root_choices):,} roots untouched, "
                  f"{top:,} states on device, {now-started:.1f} s", flush=True)
            next_report = now + 30
    return None, nodes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("forks", type=int)
    parser.add_argument("length", type=int)
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--root-batch", type=int, default=128,
                        help="base configurations per independently verified checkpoint")
    parser.add_argument("--checkpoint", type=Path,
                        help="save and resume completed root batches in this file")
    parser.add_argument("--nvrtc", help="path to the NVIDIA runtime compiler library")
    edge = parser.add_mutually_exclusive_group()
    edge.add_argument("--island", action="store_true", help="require both neighboring cells to be unhit")
    edge.add_argument("--free", action="store_true", help="allow either state at both boundaries")
    args = parser.parse_args()
    if not (4 <= args.forks <= 12 and 1 <= args.length <= 768 and 1 <= args.batch <= 65536
            and 1 <= args.root_batch <= 8192):
        parser.error("supported ranges: 4..12 forks, 1..768 cells, batches of 1..65536")
    mode = "both" if args.island else "free" if args.free else "left"
    periods = [6*i + sign for i in range(1, args.forks+1) for sign in (-1, 1)]
    gaps = [2*i for i in range(1, args.forks+1) for _ in (-1, 1)]
    fixed = [i for i in (0, 1, 7, 10, 15) if i < len(periods)]
    tail = [i for i in range(len(periods)) if i not in fixed]
    allowed = []
    hit_masks = []
    for p, d in zip(periods, gaps):
        phases = [a for a in range(p) if
                  (mode == "free" or (-1-a) % p not in (0, d)) and
                  (mode != "both" or (args.length-a) % p not in (0, d))]
        allowed.append(phases)
        hit_masks.append({a: hits(args.length, p, d, a) for a in phases})
    started = time.monotonic()
    reflection = None
    if args.island:
        reflection = [[(args.length - 1 - a - d) % p for a in range(p)]
                      for p, d in zip(periods, gaps)]
    roots = base_configurations(args.length, fixed, allowed, hit_masks, reflection)
    shared = [j for j in tail if len(allowed[j]) <= 64]
    wide = [j for j in tail if len(allowed[j]) > 64]
    # Reverse the existing LIFO order to visit the hardest prefixes first across batches.
    roots.reverse()
    signature = dict(forks=args.forks, length=args.length, mode=mode, roots=len(roots))
    digest = hashlib.sha256()
    for path in (Path(__file__), Path(__file__).with_suffix(".cu")):
        digest.update(path.read_bytes())
    signature["solver"] = digest.hexdigest()
    finished, nodes = 0, 0
    if args.checkpoint and args.checkpoint.exists():
        saved = json.loads(args.checkpoint.read_text(encoding="utf-8"))
        if saved["search"] != signature:
            parser.error("checkpoint belongs to a different search or solver version")
        finished, nodes = saved["roots_done"], saved["states"]
        if not 0 <= finished <= len(roots):
            parser.error("invalid checkpoint position")
    gpu = Cuda((args.length + 63)//64, len(tail), args.length, args.nvrtc, len(wide))
    try:
        print(f"{len(roots):,} base configurations; mode={mode}; {finished:,} already checked", flush=True)
        for offset in range(finished, len(roots), args.root_batch):
            chunk = roots[offset:offset + args.root_batch]
            result, count = search_partition(gpu, args.length, periods, gaps, fixed, shared, wide,
                                             chunk, allowed, hit_masks, args.batch, mode)
            nodes += count
            gpu.clear()
            if result is not None:
                print("covered, left-tooth phases:", *result)
                break
            finished = offset + len(chunk)
            if args.checkpoint:
                saved = dict(search=signature, roots_done=finished, states=nodes)
                temp = args.checkpoint.with_name(args.checkpoint.name + ".tmp")
                temp.write_text(json.dumps(saved) + "\n", encoding="utf-8")
                temp.replace(args.checkpoint)
            if args.checkpoint or finished == len(roots):
                print(f"{finished:,}/{len(roots):,} base configurations exhausted; {nodes:,} states",
                      flush=True)
        else:
            print("no island of this exact length" if args.island else "uncoverable")
    finally:
        gpu.close()
    print(f"{nodes:,} states, {time.monotonic()-started:.2f} s including setup")


if __name__ == "__main__":
    main()
