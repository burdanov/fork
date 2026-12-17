"""Run or audit the window search for 675. With no arguments this uses no GPU."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import threading
import time

import check_free_13_windows as windows
import window_groups_13 as groups
import window_priority_13 as priority
from check_free_13_windows import base, hole, prefix


def span(w):
    return hole(w.j) - hole(w.i) - 1


def cpu_eligible(w):
    return w.left != w.right and not getattr(w, "groups", ())


def reflect(domains, length):
    """Reflect phases by x -> length-1-x, keeping both teeth of every pass."""
    return [sorted((length-1-g-a) % q for a in choices)
            for q, g, choices in zip(base.PERIODS, base.GAPS, domains)]


def check_witness(w, row):
    if (len(row) != 26 or any(type(a) is not int or a not in d
                              for a, d in zip(row, w.domains()))
            or not base.cuda.valid_cover(row, span(w), base.PERIODS, base.GAPS, "free")):
        raise ValueError(f"invalid solution for window {w.i}")


class CpuWindow(base.PivotProblem):
    """A single --pivot input, expressed with its free endpoint at -1."""

    def __init__(self, w):
        if not cpu_eligible(w):
            raise ValueError("the CPU interface requires one free endpoint")
        self.length = span(w)
        if not 674 <= self.length <= 704:
            raise ValueError("unsupported CPU span")
        self.domains = reflect(w.domains(), self.length) if w.right else w.domains()
        pref = tuple(self.domains[k][0] for k in self.fixed)
        self.rows = {w.i: (None, pref)}
        self.line = f"{self.length} {w.i} " + " ".join(map(str, pref)) + "\n"

    def options(self, _prefix):
        return self.domains


def cpu_solve(args, roots, w):
    problem = CpuWindow(w)
    row, count = base.cpu_root(args.cpu, problem, roots, w.i)
    if row is not None and w.right:
        row = reflect_row(row, problem.length)
    return row, count


def reflect_row(row, length):
    return [(length-1-g-a) % q for a, q, g in zip(row, base.PERIODS, base.GAPS)]


def cpu_controls(executable, folder, ctrl):
    w, v = ctrl
    for right in (False, True):
        test = windows.Window(w.i, w.j, not right, right)
        problem = CpuWindow(test)
        path = folder / ("control-right.txt" if right else "control-left.txt")
        path.write_bytes(problem.line.encode("ascii"))
        row = reflect_row(v, problem.length) if right else v
        answer, _ = base.cpu_root(executable, problem, path, w.i, row)
        if answer is None:
            raise RuntimeError("CPU positive control failed")
        check_witness(test, reflect_row(answer, problem.length) if right else answer)


class Inputs:
    """The original GPU layout with all phases, including phases hitting -1."""

    def __init__(self, length):
        self.length = length
        self.small = base.PIVOT_SMALL
        self.hits = [{a: base.cuda.hits(length, q, g, a) for a in range(q)}
                     for q, g in zip(base.PERIODS, base.GAPS)]

    def root(self, w):
        # The extra cells after 'length' up to h_j are already hit by the prefix.
        pref = prefix(w.i)
        holes = (1 << self.length) - 1
        for j, a in zip(base.PIVOT, pref):
            holes &= ~self.hits[j][a]
        if (not self.length <= span(w) or holes.bit_count() != w.j-w.i-1
                or holes.bit_count() > 192):
            raise ValueError("incorrect packed window")
        return holes, pref

    def solve(self, gpu, w, batch, control=None):
        domains = w.domains()
        if control is not None:
            if self.length != 674:
                raise ValueError("control restrictions cannot be used at 675")
            for j in base.PivotProblem.control_keys:
                domains[j] = [control[j]]
        if getattr(w, "groups", ()):
            gpu.prepare(w, domains)
        elif isinstance(gpu, groups.GroupDevice):
            raise ValueError("unconditional window cannot use a previous boundary table")
        while True:
            try:
                # Endpoint restrictions are in domains, not in the solver mode.
                return base.cuda.search_partition(gpu, self.length, base.PERIODS, base.GAPS,
                    base.PIVOT, self.small, base.WIDE, [self.root(w)], domains,
                    self.hits, batch, "free")
            except base.cuda.CudaError as exc:
                if exc.status != 2 or exc.operation != "cuMemAlloc_v2" or batch == 1:
                    raise
                batch = max(1, batch//2)
            finally:
                gpu.clear()


def audit_inputs(plan, inputs):
    """Check all coordinates and CPU domains without starting either solver."""
    allowed = [{a for a in range(q) if (-1-a) % q not in (0, g)}
               for q, g in zip(base.PERIODS, base.GAPS)]
    lines = []
    for w in plan:
        holes, _ = inputs.root(w)
        target = sum(1 << (hole(k)-hole(w.i)-1) for k in range(w.i+1, w.j))
        if holes != target:
            raise ValueError("target set differs from fixed-pass mask")
        if not cpu_eligible(w):
            continue
        job = CpuWindow(w)
        for k, choices in enumerate(job.domains):
            if (not choices or not set(choices) <= allowed[k]
                    or (k not in base.PIVOT + base.EXTRA and set(choices) != allowed[k])):
                raise ValueError("CPU and window domains differ")
        # Validate the reflected target independently from the phase transform.
        actual = (1 << job.length) - 1
        for k in base.PIVOT:
            actual &= ~base.cuda.hits(job.length, base.PERIODS[k], base.GAPS[k], job.domains[k][0])
        if w.right:
            target = sum(1 << (hole(w.j)-1-hole(k)) for k in range(w.i+1, w.j))
        if actual != target:
            raise ValueError("CPU window has different holes")
        lines.append(job.line)
    return "".join(lines).encode("ascii")


def signature(original, excluded, plan):
    digest = sha256(base.signature(original).encode())
    for name in (Path(__file__), Path(windows.__file__)):
        digest.update(name.read_bytes())
    if any(getattr(w, "groups", ()) for w in plan):
        for name in (Path(priority.__file__), Path(groups.__file__), groups.HEADER):
            digest.update(name.read_bytes())
    digest.update(json.dumps(sorted(excluded)).encode())
    for w in plan:
        digest.update(f"{w.i} {w.j} {int(w.left)} {int(w.right)}\n".encode())
        if getattr(w, "groups", ()):
            digest.update(json.dumps(w.groups).encode())
    return digest.hexdigest()


def read_ledger(path, stamp, plan, cpu):
    valid = {w.i: w for w in plan}
    done = set()
    cpu_hash = None
    if path.exists():
        with path.open(encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                i = record["i"]
                if (type(i) is not int or i not in valid or i in done
                        or record["signature"] != stamp or record["j"] != valid[i].j
                        or record["backend"] not in ("cpu", "gpu")):
                    raise ValueError("invalid or incompatible window ledger")
                if record["backend"] == "cpu":
                    if cpu_hash is None:
                        cpu_hash = sha256(cpu.read_bytes()).hexdigest()
                    if not cpu_eligible(valid[i]) or record.get("binary") != cpu_hash:
                        raise ValueError("invalid CPU entry")
                if record["answer"] is not None:
                    check_witness(valid[i], record["answer"])
                    return done, record["answer"]
                if type(record["nodes"]) is not int or record["nodes"] <= 0:
                    raise ValueError("missing node count")
                done.add(i)
    return done, None

def run(args, inputs, ctrl, plan, stamp, cpu_data):
    ledger = args.folder/"completed.jsonl"
    done, found = read_ledger(ledger, stamp, plan, args.cpu)
    if found is not None:
        print("Stored cover of length at least 675:", *found)
        return
    ordered = sorted(plan, key=lambda w: (w.j-w.i, w.i))
    chosen = (base.benchmark_indices(len(plan), args.sample, args.seed) if args.sample
              else range(len(plan)))
    single, other = deque(), deque()
    for t in chosen:
        w = ordered[t]
        if w.i not in done:
            (single if cpu_eligible(w) else other).append(w)
    print(f"{len(done)}/{len(plan)} windows excluded, {len(single)+len(other)} selected.", flush=True)
    if not single and not other:
        print("M(13)=674." if len(done) == len(plan) else "Partial search.")
        return
    args.folder.mkdir(exist_ok=True, parents=True)
    pause = args.folder/"pause"
    if pause.exists():
        print("Paused.")
        return
    roots = args.folder/"cpu-windows.txt"
    binary = None
    if args.cpu_workers:
        binary = sha256(args.cpu.read_bytes()).hexdigest()
        if not roots.exists():
            roots.write_bytes(cpu_data)
        if roots.read_bytes() != cpu_data:
            raise ValueError("different CPU window file")
        cpu_controls(args.cpu, args.folder, ctrl)

    lock = threading.Lock()
    stop = threading.Event()

    def worker(backend):
        gpu = None
        grouped = None
        try:
            if backend == "gpu":
                gpu = base.device(args.nvrtc, inputs)
                w, v = ctrl
                a, _ = Inputs(674).solve(gpu, w, args.batch, v)
                if a is None:
                    raise RuntimeError("CUDA positive control failed")
                check_witness(w, a)
            while not stop.is_set() and not pause.exists():
                with lock:
                    if gpu is not None and other:
                        w = other.popleft()
                    elif single:
                        w = single.pop() if gpu is None else single.popleft()
                    else:
                        return
                start = time.monotonic()
                if gpu is None:
                    row, count = cpu_solve(args, roots, w)
                elif getattr(w, "groups", ()):
                    if grouped is None:
                        grouped = groups.GroupDevice(args.nvrtc)
                        positive, example = ctrl
                        i, j = positive.i, positive.j
                        trial = priority.GroupWindow(i, j, False, False,
                            ((hole(i), hole(i-1)), (hole(j), hole(j+1))))
                        a, _ = Inputs(674).solve(grouped, trial, args.batch, example)
                        if a is None:
                            raise RuntimeError("grouped CUDA positive control failed")
                        check_witness(trial, a)
                    row, count = inputs.solve(grouped, w, args.batch)
                else:
                    row, count = inputs.solve(gpu, w, args.batch)
                if row is not None:
                    check_witness(w, row)
                    stop.set()
                elif count <= 0:
                    raise RuntimeError("empty search")
                elapsed = time.monotonic()-start
                rec = dict(signature=stamp, backend=backend, i=w.i, j=w.j,
                           answer=row, nodes=count, seconds=elapsed)
                if gpu is None:
                    rec["binary"] = binary
                with lock:
                    with ledger.open("a", encoding="utf-8") as file:
                        file.write(json.dumps(rec)+"\n")
                        file.flush()
                        os.fsync(file.fileno())
                    if row is not None:
                        print("Cover of length at least 675:", *row, flush=True)
                        return
                    done.add(w.i)
                    print(f"{backend} window {w.i} excluded, {count:,} states, "
                          f"{elapsed:.3f}s, {len(done)}/{len(plan)}", flush=True)
        except BaseException:
            stop.set()
            raise
        finally:
            if grouped is not None:
                grouped.close()
            if gpu is not None:
                gpu.close()

    with ThreadPoolExecutor(max_workers=1+args.cpu_workers) as pool:
        tasks = [pool.submit(worker, "gpu")]
        tasks.extend(pool.submit(worker, "cpu") for _ in range(args.cpu_workers))
        try:
            for task in tasks:
                task.result()
        finally:
            stop.set()
    if len(done) == len(plan):
        print("No cover at 675. With the verified lower bound, M(13)=674.")
    elif not stop.is_set():
        print("Partial search. The global maximum is unresolved.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true", help="only check inputs (default)")
    mode.add_argument("--sample", nargs="?", const=16, type=int, metavar="N")
    mode.add_argument("--run", action="store_true", help="run or resume the full search")
    parser.add_argument("--prior", type=Path, help="read-only old pivot ledger")
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--radius", type=int, choices=range(1, 5), default=1,
                        help="maximum boundary group size, 2..4 enable experimental CUDA checks")
    parser.add_argument("--seed", type=int, default=675)
    parser.add_argument("--cpu-workers", type=int, default=0)
    parser.add_argument("--cpu", type=Path, default=windows.default_cpu())
    parser.add_argument("--nvrtc")
    parser.add_argument("--batch", type=int, default=32768)
    args = parser.parse_args()
    suffix = "" if args.radius == 1 else f"-r{args.radius}"
    args.folder = args.folder or base.ROOT/"checkpoints"/("free13-windows"+suffix)
    args.cpu = args.cpu.resolve()
    if not 0 <= args.cpu_workers <= 128 or not 1 <= args.batch <= 65536:
        parser.error("invalid worker count or batch")
    if args.prior and args.prior.resolve().parent == args.folder.resolve():
        parser.error("use separate folders for the pivot and window searches")
    original = base.PivotProblem(675)
    original.audit()
    excluded = windows.prior_exclusions(original, args.prior, args.cpu)
    if args.radius == 1:
        total, plan, _ = windows.build_plan(original, excluded)
    else:
        _, rules = priority.prepare(original, excluded, args.radius)
        plan = [priority.as_window(rule) for rule in rules]
        total = sum(rule.cost for rule in rules)
    if args.sample is not None and not 1 <= args.sample <= len(plan):
        parser.error("invalid sample size")
    inputs = Inputs(675)
    cpu_data = audit_inputs(plan, inputs)
    ctrl = windows.check_control()
    check_witness(*ctrl)
    print(f"Prior: {len(excluded)}. Windows: {len(plan)}. CPU eligible: {cpu_data.count(10)}. "
          f"Seven-pass volume: {total:,}.", flush=True)
    if args.run or args.sample:
        run(args, inputs, ctrl, plan, signature(original, excluded, plan), cpu_data)


if __name__ == "__main__":
    main()
