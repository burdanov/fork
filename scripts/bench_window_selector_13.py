"""Audit adaptive CUDA inputs on CPU. Only --sample N launches a GPU benchmark."""
import argparse
from array import array
import ctypes as ct
from dataclasses import dataclass
from pathlib import Path
import time

import run_free_13_windows as runner
import window_selector_13 as adaptive
import window_right_13 as right
from window_selector_13 import w

base = w.base
TAIL = base.PIVOT_SMALL + base.WIDE
EARLY = [(lane, j) for lane, j in enumerate(TAIL) if base.PERIODS[j] in w.EARLY]
HEADER = base.ROOT/"src/cuda/window_selector_13.cuh"
RIGHT_HEADER = base.ROOT/"src/cuda/window_right_13.cuh"
PAIR_HEADER = base.ROOT/"src/cuda/window_pairs_13.cuh"
TABLE_WORDS = 8*len(TAIL)+2
RIGHT_WORDS = 24*len(TAIL)+2


@dataclass(frozen=True)
class Job:
    i: int
    j: int
    rule: adaptive.Selector
    periods: tuple = w.EARLY
    all_right: bool = False

    @property
    def groups(self):
        # Pass the window-specific data through Inputs.solve's prepare hook.
        return (self.rule.left, self.rule.chain)

    def domains(self):
        domains = w.Window(self.i, self.j, False, False).domains()
        if len(self.rule.left) == 1:
            x = self.rule.left[0]-w.hole(self.i)-1
            for j in TAIL:
                q = base.PERIODS[j]
                if q in self.periods:
                    domains[j] = [a for a in domains[j] if (x-a) % q not in (0, w.GAP[q])]
        return domains


def support_table(job, domains, inputs):
    """Match the original (pre-dominance) slots in search_partition."""
    rule = job.rule
    points = rule.chain + rule.left
    if len(points) != 8 or len(EARLY) != len(w.EARLY):
        raise ValueError("unexpected selector layout")
    holes, _ = inputs.root(job)
    if job.all_right:
        if job.periods not in right.SETS.values():
            raise ValueError("unknown set of early passes")
        table = array("I", [0]*RIGHT_WORDS)
        if table.itemsize != 4:
            raise ValueError("32-bit unsigned entries required")
        table[TABLE_WORDS-2] = rule.left_bits
        table[TABLE_WORDS-1] = rule.reject_bits
        for lane, j in enumerate(TAIL):
            domain = domains[j]
            limit = 32 if base.PERIODS[j] in job.periods else 96
            if not 1 <= len(domain) <= limit:
                raise ValueError("invalid number of phase slots")
            _, tags, _ = right.phase_data(job, inputs, holes, j, domain)
            for slot, a in enumerate(domain):
                plane, k = divmod(slot, 32)
                offset = 0 if not plane else 8*len(TAIL)*plane + 2
                code = tags.get(a, 0)
                while code:
                    bit = code.bit_length()-1
                    table[offset+bit*len(TAIL)+lane] |= 1 << k
                    code ^= 1 << bit
        return table
    if job.periods != w.EARLY:
        raise ValueError("custom early periods require all-right mode")
    table = array("I", [0]*TABLE_WORDS)
    table[-2:] = array("I", [rule.left_bits, rule.reject_bits])
    origin = w.hole(job.i)+1
    for lane, j in EARLY:
        q, gap = base.PERIODS[j], base.GAPS[j]
        domain = domains[j]
        # Changing a designated phase can change the representative. Fail
        # closed if the ordinary GPU preprocessing would remove such a phase.
        if (not 1 <= len(domain) <= 32 or
                base.cuda.undominated(holes, domain, inputs.hits[j], q, gap) != domain):
            raise ValueError(f"unpreserved early domain at {job.i}, period {q}")
        slots = {a: 1 << k for k, a in enumerate(domain)}
        for bit, x in enumerate(points):
            a = (x-origin) % q
            table[bit*len(TAIL)+lane] = slots.get(a, 0) | slots.get((a-gap) % q, 0)
    if table.itemsize != 4:
        raise ValueError("32-bit unsigned entries required")
    return table


class Kernel(base.Kernel):
    name = "window_selector_13.cu"

    def __init__(self, pairs=None, all_right=None):
        if pairs not in (None, "boundary", "weighted"):
            raise ValueError("invalid pair check")
        self.pairs = pairs
        self.all_right = all_right
        self.periods = right.SETS[all_right] if all_right else w.EARLY
        self.words = RIGHT_WORDS if all_right else TABLE_WORDS

    def job(self, i, j, rule):
        return Job(i, j, rule, self.periods, bool(self.all_right))

    def read_bytes(self):
        src = super().read_bytes().decode()
        function = 'extern "C" __global__ void advance('
        start = '    if (!mask)\n        return;'
        if src.count(function) != 1 or src.count(start) != 1:
            raise RuntimeError("CUDA window insertion point changed")
        mask = sum(1 << lane for lane, j in enumerate(TAIL) if base.PERIODS[j] in self.periods)
        header = RIGHT_HEADER if self.all_right else HEADER
        code = (f"#define AllRight {int(bool(self.all_right))}\n"
                f"constexpr unsigned EarlyLanes = {mask}u;\n"+header.read_text(encoding="utf-8"))
        if self.pairs:
            marker = "    // Ordering only."
            if (src.count(marker) != 1 or
                    not src.index("lastSlack = slack;") < src.index(marker) < src.index("if (branch == 1)")):
                raise RuntimeError("CUDA pair check insertion point changed")
            code += f"\n#define PairScores {int(self.pairs == 'weighted')}\n"
            code += PAIR_HEADER.read_text(encoding="utf-8")
            call = ("    if (filter_pair(lane, own, domains[warp], scores[warp], "
                    "maxima[warp], lastSlack, branch)) return;\n")
            src = src.replace(marker, call+marker)
        src = src.replace(function, code+"\n"+function)
        return src.replace(start, start+"\n    if (skip_window(lane, own)) return;").encode()


class Device(base.cuda.Cuda):
    def __init__(self, nvrtc, kernel):
        super().__init__(3, len(TAIL), 192, nvrtc, len(base.WIDE), True, kernel_path=kernel)
        self.selector = kernel
        self.address = base.cuda.WORD()
        size = base.cuda.SIZE()
        try:
            base.cuda.checked(self.driver.cuModuleGetGlobal_v2, ct.byref(self.address),
                              ct.byref(size), self.module, b"selector_table")
            if size.value != 4*kernel.words:
                raise RuntimeError("unexpected selector table size")
        except BaseException:
            self.close()
            raise

    def prepare(self, job, domains):
        if (job.periods != self.selector.periods or
                job.all_right != bool(self.selector.all_right)):
            raise ValueError("inconsistent window and CUDA selector")
        table = support_table(job, domains, self.inputs)
        addr, count = table.buffer_info()
        base.cuda.checked(self.driver.cuMemcpyHtoD_v2, self.address,
                          ct.c_void_p(addr), base.cuda.SIZE(count*table.itemsize))


def control(kernel):
    win, row = w.check_control()
    pairs = w.minimal(674)
    t = pairs.index((win.i, win.j))
    job = kernel.job(win.i, win.j, adaptive.selector(adaptive.transitions(pairs, set()), t))
    runner.check_witness(job, row)
    tag = 0
    for j in TAIL:
        q = base.PERIODS[j]
        if q in job.periods or job.all_right:
            mask = 255 if q in job.periods else right.b_bits(job.rule)
            tag |= job.rule.tag(q, row[j]+w.hole(job.i)+1) & mask
    if job.rule.reject(tag):
        raise ValueError("selector rejected the known cover")
    return job, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true", help="CPU only (default)")
    mode.add_argument("--sample", type=int, metavar="N", help="launch GPU on N windows")
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--cpu", type=Path)
    parser.add_argument("--seed", type=int, default=675)
    parser.add_argument("--batch", type=int, default=32768)
    parser.add_argument("--all-right", choices=list(right.SETS),
                        help="use all passes at B cells, with the selected early set at L and A")
    parser.add_argument("--pairs", choices=("boundary", "weighted"), nargs="?", const="weighted",
                        help="check the last two early domains jointly, optionally including weights")
    parser.add_argument("--nvrtc")
    args = parser.parse_args()
    original = base.PivotProblem(675)
    excluded = w.prior_exclusions(original, args.prior, args.cpu)
    pairs = w.minimal(675, excluded)
    if not 1 <= args.batch <= 65536 or (args.sample is not None and not 1 <= args.sample <= len(pairs)):
        parser.error("invalid sample size or batch")
    w.audit([w.Window(i, j, False, False) for i, j in pairs], 675, excluded)
    edges = adaptive.transitions(pairs, excluded)
    kernel = Kernel(args.pairs, args.all_right)
    jobs = [kernel.job(i, j, adaptive.selector(edges, t)) for t, (i, j) in enumerate(pairs)]
    inputs = runner.Inputs(675)
    kernel.read_bytes()
    for job in jobs:
        support_table(job, job.domains(), inputs)
    positive, example = control(kernel)
    trial = runner.Inputs(674)
    domains = positive.domains()
    for j in base.PivotProblem.control_keys:
        domains[j] = [example[j]]
    support_table(positive, domains, trial)
    print(f"{len(jobs)} windows checked. {sum(len(job.rule.left)==1 for job in jobs)} "
          f"with a singleton left restriction. Pair check: {args.pairs or 'off'}. "
          f"All-right: {args.all_right or 'off'}.", flush=True)
    if args.sample is None:
        return
    jobs.sort(key=lambda job: (job.j-job.i, job.i))
    gpu = Device(args.nvrtc, kernel)
    try:
        gpu.inputs = trial
        row, _ = trial.solve(gpu, positive, args.batch, example)
        if row is None:
            raise RuntimeError("adaptive CUDA positive control failed")
        runner.check_witness(positive, row)
        gpu.inputs = inputs
        for t in base.benchmark_indices(len(jobs), args.sample, args.seed):
            job = jobs[t]
            start = time.monotonic()
            row, nodes = inputs.solve(gpu, job, args.batch)
            elapsed = time.monotonic()-start
            print(f"GPU window {job.i}: {nodes:,} states, {elapsed:.3f}s.", flush=True)
            if row is not None:
                runner.check_witness(job, row)
                print("Verified cover of length at least 675:", *row)
                return
        print("Benchmark only. No proof ledger was written.")
    finally:
        gpu.close()


if __name__ == "__main__":
    main()
