"""Exactly test a one-cell extension with a fixed prefix of a known cover."""

import argparse
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "cuda"))
import fork_cuda as solver
from improve import RECORDS, parameters, read_records


def partitions(holes, tail, periods, gaps, masks, choices=None):
    """Split long domains into exhaustive disjoint chunks of at most 96 slots."""
    domains = []
    for j in tail:
        domain = range(periods[j]) if choices is None else choices[j]
        options = solver.undominated(holes, domain, masks[j], periods[j], gaps[j])
        domains.append([options[b:b + 96] for b in range(0, len(options), 96)])
    for choices in product(*domains):
        yield dict(zip(tail, choices))


def decide(k, length, phases, frozen, starts, batch, nvrtc):
    # Translate [start,start+L] to [0,L]. Neither neighboring cell is
    # required to remain uncovered. The same compiled kernel serves all starts.
    periods, gaps = parameters(k)
    target = length + 1
    fixed = list(range(2 * frozen))
    tail = list(range(2 * frozen, 2 * k))
    masks = [{a: solver.hits(target, p, d, a) for a in range(p)}
             for p, d in zip(periods, gaps)]
    roots = []
    for start in starts:
        prefix = tuple((phases[j] - start) % periods[j] for j in fixed)
        holes = (1 << target) - 1
        for j, a in zip(fixed, prefix):
            holes &= ~masks[j][a]
        roots.append((holes, prefix))
    words = max(1, (max(h.bit_count() for h, _ in roots) + 63) // 64)
    if words > 18:
        raise ValueError("more than 1152 residual cells, fix more forks")
    total = 0
    small = [j for j in tail if periods[j] <= 64]
    large = [j for j in tail if periods[j] > 64]
    gpu = solver.Cuda(words, len(tail), 64 * words, nvrtc, len(large), True)
    try:
        for i, (start, (holes, prefix)) in enumerate(zip(starts, roots), 1):
            for slots in partitions(holes, tail, periods, gaps, masks):
                answer, count = solver.search_partition(
                    gpu, target, periods, gaps, fixed, small, large, [(holes, prefix)],
                    slots, masks, batch, "free")
                gpu.clear()
                total += count
                if answer is not None:
                    if tuple(answer[:len(fixed)]) != prefix:
                        raise RuntimeError("solution changed a fixed phase")
                    return answer, total, start
            if i % 500 == 0:
                print(f"{i}/{len(roots)} starts excluded, {total:,} states", flush=True)
    finally:
        gpu.close()
    return None, total, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forks", type=int, choices=range(13, 21))
    parser.add_argument("--fixed", required=True, type=int, help="keep both phases of forks 1..F")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--side", choices=["left", "right", "both"], default="both")
    mode.add_argument("--overlap", action="store_true",
                      help="test all 2L starts where the new interval intersects the old one")
    parser.add_argument("--records", type=Path, default=RECORDS)
    parser.add_argument("--nvrtc", type=Path)
    parser.add_argument("--batch", type=int)
    args = parser.parse_args()
    k = args.forks
    if not 1 <= args.fixed < k or k - args.fixed > 15:
        parser.error("keep at least one fork fixed and leave 1..15 forks free")
    if args.batch is None:
        args.batch = 2048 if args.overlap else 65536
    if not 1 <= args.batch <= 65536:
        parser.error("batch must be in 1..65536")
    records = read_records(args.records)
    if k not in records:
        parser.error("no starting cover for this number of forks")
    length, phases = records[k]
    print(f"k={k}, target={length + 1}, first {args.fixed} forks fixed, "
          f"last {k - args.fixed} forks free", flush=True)
    tests = [("right", [0]), ("left", [-1])]
    if args.overlap:
        tests = [(f"all {2 * length} overlapping starts", range(-length, length))]
    elif args.side != "both":
        tests = [test for test in tests if test[0] == args.side]
    for side, starts in tests:
        answer, nodes, start = decide(k, length, phases, args.fixed, starts,
                                      args.batch, args.nvrtc)
        if answer is None:
            print(f"{side}: no extension with this prefix ({nodes:,} states)", flush=True)
        else:
            print(f"{side}: cover found at start {start} ({nodes:,} states)", flush=True)
            print(k, length + 1, *answer, flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(str(exc))
