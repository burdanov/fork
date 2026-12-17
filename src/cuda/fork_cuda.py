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
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import time


PTR = ct.c_void_p
INT = ct.c_int
WORD = ct.c_uint64
SIZE = ct.c_size_t
STRING = ct.c_char_p
LOW64 = (1 << 64) - 1


class CudaError(RuntimeError):
    def __init__(self, function, status):
        self.operation = function.__name__
        self.status = status
        super().__init__(f"{self.operation} returned status {status}")


def checked(function, *args):
    status = function(*args)
    if status:
        raise CudaError(function, status)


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
    def __init__(self, words, passes, length, nvrtc_path, dynamic=0, packed=False, *, kernel_path=None):
        self.words = words
        self.length = length
        self.packed = packed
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
        definitions += f"#define PackedRoots {int(packed)}\n"
        kernel_path = kernel_path or Path(__file__).with_suffix(".cu")
        source = definitions.encode() + kernel_path.read_bytes()
        program = PTR()
        checked(nvrtc.nvrtcCreateProgram, ct.byref(program), source, kernel_path.name.encode(), 0, None, None)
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


def canonical_roots(length, fixed, phases, hit_masks):
    """Reduce 5,7,25,35,49 globally before translating a maximal run.

    Only valid for the left-anchored decision, where extending a run is OK.
    For 25 and 49 a single visible tooth can always be paired with another
    visible one. For 25 the two resulting orientations modulo 5 are exchanged
    by reflection. For 35 an isolated tooth can have two equivalent phases.
    See README for the proof, including why the tie break must come last.
    """
    if tuple(fixed) != (0, 1, 7, 10, 15):
        raise ValueError("canonical roots require the five standard initial passes")
    p5, p7, p25, p35, p49 = fixed
    roots = []
    for x, y in product(phases[p5], phases[p7]):
        def visible(r):
            return (r - x) % 5 not in (0, 2) and (r - y) % 7 not in (0, 2)

        def keep35(a):
            left, right = visible(a), visible(a + 12)
            if left and right:
                return True
            if left:
                return not visible(a - 12) and a < (a - 12) % 35
            if right:
                return not visible(a + 24) and a < (a + 12) % 35
            return False

        us = [u for u in phases[p25] if (u - x) % 5 == 1]
        vs = [v for v in phases[p35] if keep35(v)]
        ws = [w for w in phases[p49] if (w - y) % 7 in (1, 3, 4, 6)]
        h = ((1 << length) - 1) & ~(hit_masks[p5][x] | hit_masks[p7][y])
        for u, v, w in product(us, vs, ws):
            missing = h & ~(hit_masks[p25][u] | hit_masks[p35][v] | hit_masks[p49][w])
            roots.append((missing, (x, y, u, v, w)))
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


def append_table(gpu, period, gap, slots, cells, columns, supports):
    """Store 96 hit columns per pass and a two-word phase mask for each cell."""
    if not 1 <= len(slots) <= 96:
        raise ValueError("the CUDA kernel supports 1..96 candidate phases per pass")
    masks = [0] * 96
    for cell, x in enumerate(cells):
        support = 0
        for phase in (x % period, (x - gap) % period):
            slot = slots.get(phase)
            if slot is not None:
                masks[slot] |= 1 << cell
                support |= 1 << slot
        supports.extend((support & LOW64, support >> 64))
    supports.extend([0] * (2 * (gpu.length - len(cells))))
    for w in range(gpu.words):
        columns.extend((mask >> (64 * w)) & LOW64 for mask in masks)


def valid_cover(phases, length, periods, gaps, mode):
    if len(phases) != len(periods) or any(not 0 <= a < p for a, p in zip(phases, periods)):
        return False

    def hit(x):
        return any((x - a) % p in (0, gap) for a, p, gap in zip(phases, periods, gaps))

    return ((mode == "free" or not hit(-1)) and (mode != "both" or not hit(length))
            and all(hit(x) for x in range(length)))


def search_partition(gpu, length, periods, gaps, fixed, shared, wide, roots, phase_lists,
                     hit_masks, batch, mode):
    words = gpu.words
    tail = shared + wide
    passes = len(tail)
    stride = 8 * (7 * words + 2 * passes + 1)
    columns = array("Q")
    supports = array("Q")
    slots = {j: {a: i for i, a in enumerate(phase_lists[j])} for j in tail}
    states = array("Q")
    for index, (holes, _) in enumerate(roots):
        if gpu.packed or index == 0:
            cells = range(length)
            if gpu.packed:
                # Later passes can only remove holes. Keep the original order
                # so the rare-cell tie break and the search tree are identical.
                cells = [x for x in cells if holes & (1 << x)]
                if len(cells) > gpu.length:
                    raise ValueError("too many root holes for CUDA kernel")
            for j in tail:
                append_table(gpu, periods[j], gaps[j], slots[j], cells, columns, supports)
        domains = []
        for j in tail:
            choices = undominated(holes, phase_lists[j], hit_masks[j], periods[j], gaps[j])
            domains.append(sum(1 << slots[j][a] for a in choices))
        if gpu.packed:
            holes = (1 << holes.bit_count()) - 1
        hole_words = [(holes >> (64 * w)) & LOW64 for w in range(words)]
        states.extend(hole_words)
        states.extend(domain & LOW64 for domain in domains)
        states.append((index << 32) | ((1 << passes) - 1))
        states.extend(domain >> 64 for domain in domains)
        # Six binary planes. Each uncovered cell starts with weight 7.
        states.extend(3 * hole_words + [0] * (3 * words))

    driver = gpu.driver
    top = len(roots)
    capacity = max(top + 8 * batch, 1024)
    max_children = 2 * passes
    stack = gpu.allocate(stride * capacity)
    scratch = gpu.allocate(stride * batch * max_children)
    dc, ds = gpu.upload(columns), gpu.upload(supports)
    checked(driver.cuMemcpyHtoD_v2, stack, PTR(states.buffer_info()[0]), SIZE(len(states) * 8))
    counter, answer = gpu.allocate(8), gpu.allocate(stride)
    winner = WORD(counter.value + 4)
    control = (ct.c_uint32 * 2)()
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
        checked(driver.cuMemcpyDtoH_v2, ct.byref(control), counter, SIZE(8))
        nodes += count
        if control[1] not in (0, 1):
            raise RuntimeError("CUDA solver exceeded the per-state search frontier bound")
        if control[1]:
            state = array("Q", [0]) * (stride // 8)
            checked(driver.cuMemcpyDtoH_v2, PTR(state.buffer_info()[0]), answer, SIZE(stride))
            result = [None] * len(periods)
            _, prefix = roots[state[words + passes] >> 32]
            for j, a in zip(fixed, prefix):
                result[j] = a
            for i, j in enumerate(tail):
                domain = state[words + i] | (state[words + passes + 1 + i] << 64)
                if not domain or domain.bit_length() > len(phase_lists[j]):
                    raise RuntimeError("CUDA solver returned an invalid witness domain")
                result[j] = phase_lists[j][(domain & -domain).bit_length() - 1]
            if not valid_cover(result, length, periods, gaps, mode):
                raise RuntimeError("Independent witness check failed")
            return result, nodes

        size = control[0]
        if not 0 <= size <= max_children * count:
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
            print(f"{nodes:,} states checked, {untouched:,}/{len(roots):,} roots untouched, "
                  f"{top:,} states on device, {now-started:.1f} s", flush=True)
            next_report = now + 30
    return None, nodes


class PeerLedger:
    """Consume only complete result rows for the same ordered set of roots."""

    def __init__(self, path, forks, length, mode, roots, periods, gaps, fixed):
        self.path = path
        self.header = f"FORK_GPU_ROOTS_V1 {forks} {length} {mode} {len(roots)}".encode("ascii")
        self.length = length
        self.mode = mode
        self.roots = roots
        self.periods = periods
        self.gaps = gaps
        self.fixed = fixed
        self.offset = 0
        self.exhausted = set()
        self.witness = None

    def refresh(self):
        if not self.path.exists():
            return
        with self.path.open("rb") as source:
            header = source.readline()
            if not header.endswith(b"\n") and self.offset == 0:
                return
            if header.strip() != self.header:
                raise ValueError(f"{self.path}: incompatible CPU result ledger")
            if self.offset == 0:
                self.offset = source.tell()
            if os.fstat(source.fileno()).st_size < self.offset:
                raise ValueError(f"{self.path}: CPU result ledger was truncated")
            source.seek(self.offset)
            while line := source.readline():
                if not line.endswith(b"\n"):
                    break
                kind, index, *values = line.split()
                index = int(index)
                phases = list(map(int, values))
                prefix = tuple(phases[:len(self.fixed)])
                if not 0 <= index < len(self.roots) or prefix != self.roots[index][1]:
                    raise ValueError(f"{self.path}: incompatible phase prefix for root {index}")
                if kind == b"U" and len(phases) == len(self.fixed):
                    self.exhausted.add(index)
                elif kind == b"W":
                    self.witness = phases[len(self.fixed):]
                    self.check_witness(index, prefix)
                else:
                    raise ValueError(f"{self.path}: invalid result for root {index}")
                self.offset = source.tell()

    def check_witness(self, index, prefix):
        phases = self.witness
        if not valid_cover(phases, self.length, self.periods, self.gaps, self.mode):
            raise ValueError(f"{self.path}: invalid covering witness for root {index}")
        if tuple(phases[j] for j in self.fixed) != prefix:
            raise ValueError(f"{self.path}: invalid witness phases for root {index}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("forks", type=int)
    parser.add_argument("length", type=int)
    parser.add_argument("--batch", type=int, default=8192,
                        help="maximum GPU states per launch (default: 8192)")
    parser.add_argument("--root-batch", type=int, default=128,
                        help="base configurations per independently verified checkpoint")
    parser.add_argument("--checkpoint", type=Path,
                        help="save and resume completed root batches in this file")
    parser.add_argument("--peer-ledger", type=Path, action="append", default=[],
                        help="read append-only CPU results for this same set of roots")
    parser.add_argument("--nvrtc", help="path to the NVIDIA runtime compiler library")
    parser.add_argument("--canonical", action="store_true",
                        help="reduce roots by global dominance and reflection (left mode, 8..16 forks)")
    edge = parser.add_mutually_exclusive_group()
    edge.add_argument("--island", action="store_true", help="require both neighboring cells to be unhit")
    edge.add_argument("--free", action="store_true", help="allow either state at both boundaries")
    args = parser.parse_args()
    if not (4 <= args.forks <= 16 and 1 <= args.length <= 1152 and 1 <= args.batch <= 65536
            and 1 <= args.root_batch <= 8192):
        parser.error("supported ranges: 4..16 forks, 1..1152 cells, batches of 1..65536")
    # Period 97 fits in the three 32-lane phase groups after excluding -1.
    if args.free and args.forks == 16:
        parser.error("--free supports at most 15 forks (96 phases per pass)")
    mode = "both" if args.island else "free" if args.free else "left"
    if args.canonical and (mode != "left" or args.forks < 8 or args.peer_ledger):
        parser.error("--canonical needs 8..16 forks, left mode and no CPU peer ledger")
    if args.peer_ledger and mode == "free":
        parser.error("--peer-ledger requires the left neighboring cell to be unhit")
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
    if args.canonical:
        roots = canonical_roots(args.length, fixed, allowed, hit_masks)
    else:
        roots = base_configurations(args.length, fixed, allowed, hit_masks, reflection)
    shared = [j for j in tail if len(allowed[j]) <= 64]
    wide = [j for j in tail if len(allowed[j]) > 64]
    # Keep the same root indices as the CPU ledger; sort ties retain their enumeration order.
    roots.reverse()
    peers = [PeerLedger(path, args.forks, args.length, mode, roots, periods, gaps, fixed)
             for path in args.peer_ledger]
    signature = dict(forks=args.forks, length=args.length, mode=mode, roots=len(roots))
    if args.canonical:
        signature["canonical"] = True
    if args.peer_ledger:
        # A combined checkpoint can include roots proved by the CPU. Keep it
        # distinct from an independent GPU-only proof and require the same ledgers on resume.
        signature["peer_ledgers"] = sorted({str(path.resolve()) for path in args.peer_ledger})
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
        if (type(finished) is not int or not 0 <= finished <= len(roots)
                or type(nodes) is not int or nodes < 0):
            parser.error("invalid counts in checkpoint")
    gpu = None
    batch = args.batch
    try:
        print(f"{len(roots):,} base configurations; mode={mode}; {finished:,} already checked", flush=True)
        for offset in range(finished, len(roots), args.root_batch):
            for peer in peers:
                peer.refresh()
            exhausted = set().union(*(peer.exhausted for peer in peers))
            result = next((peer.witness for peer in peers if peer.witness is not None), None)
            end = min(offset + args.root_batch, len(roots))
            chunk = [roots[i] for i in range(offset, end) if i not in exhausted]
            if result is None and chunk:
                full_words = (args.length + 63) // 64
                holes = max(h.bit_count() for h, _ in chunk)
                packed_words = max(1, (holes + 63) // 64)
                while True:
                    # Packed roots save seven words per removed block of 64
                    # cells in every state, at the cost of a table per root.
                    # Use shared tables for large root groups and small batches.
                    packed = (args.forks >= 11 and args.root_batch <= 128
                              and packed_words < full_words and batch >= 32 * args.root_batch)
                    words = packed_words if packed else full_words
                    # Roots are ordered by hole count, so recompilation is rare.
                    if gpu is not None and gpu.words != words:
                        gpu.close()
                        gpu = None
                    if gpu is None:
                        width = words * 64 if packed else args.length
                        gpu = Cuda(words, len(tail), width, args.nvrtc, len(wide), packed)
                    try:
                        result, count = search_partition(gpu, args.length, periods, gaps, fixed,
                                                         shared, wide, chunk, allowed, hit_masks,
                                                         batch, mode)
                        break
                    except CudaError as error:
                        if error.status != 2 or error.operation != "cuMemAlloc_v2" or batch == 1:
                            raise
                        gpu.clear()
                        batch = max(1, batch // 2)
                        print(f"GPU allocation failed; retrying the same roots with batch={batch}",
                              flush=True)
                nodes += count
                gpu.clear()
            if result is not None:
                print("covered, left-tooth phases:", *result)
                break
            finished = end
            if args.checkpoint:
                saved = dict(search=signature, roots_done=finished, states=nodes)
                temp = args.checkpoint.with_name(f"{args.checkpoint.name}.{os.getpid()}.tmp")
                temp.write_text(json.dumps(saved) + "\n", encoding="utf-8")
                temp.replace(args.checkpoint)
            if args.checkpoint or finished == len(roots):
                print(f"{finished:,}/{len(roots):,} base configurations exhausted; {nodes:,} states",
                      flush=True)
                if args.peer_ledger:
                    total_done = finished + sum(i >= finished for i in exhausted)
                    print(f"{total_done:,}/{len(roots):,} total roots completed "
                          f"including CPU; {len(exhausted):,} CPU proofs", flush=True)
        else:
            for peer in peers:
                peer.refresh()
            result = next((peer.witness for peer in peers if peer.witness is not None), None)
            if result is None:
                print("no island of this exact length" if args.island else "uncoverable")
            else:
                print("covered, left-tooth phases:", *result)
    finally:
        if gpu is not None:
            gpu.close()
    print(f"{nodes:,} states, {time.monotonic()-started:.2f} s including setup")


if __name__ == "__main__":
    main()
