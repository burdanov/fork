"""Light CPU comparison of M(13) selectors on the same stratified window sample."""
import argparse
from collections import Counter
import math
from pathlib import Path
import random
from statistics import mean, stdev

import bench_window_selector_13 as bench
from bench_window_selector_13 import adaptive, right, w
from probe_window_pairs_13 import walk


def choose(windows, n, seed, holdout):
    order = sorted(range(len(windows)), key=lambda t: (windows[t][1]-windows[t][0], windows[t][0]))
    if holdout:
        pilot = set(w.base.benchmark_indices(len(windows), 48, 675))
        order = [t for k, t in enumerate(order) if k not in pilot]
    if not 2 <= n <= len(order):
        raise ValueError("invalid number of windows")
    return [order[k] for k in w.base.benchmark_indices(len(order), n, seed)]


def sample(windows, edges, indices, inputs, seed, mode, depth):
    records = []
    for t in indices:
        rng = random.Random(seed+100003*t)
        quantiles = [rng.random() for _ in range(22)]
        periods = w.EARLY if mode == "base" else right.SETS[mode]
        job = bench.Job(*windows[t], adaptive.selector(edges, t), periods, mode != "base")
        stats = Counter()
        walk(job, inputs, stats, None, False, quantiles=quantiles, stop_depth=depth)
        if stats["truncated"]:
            raise ValueError("unsupported rare-cell branch in sample")
        records.append(stats)
    return records


def compare(before, after, d):
    # The product of child counts along a uniform path to level d is the
    # reciprocal of the sampling probability. An absent level contributes 0.
    xs = [row["level", d] for row in before]
    ys = [row["level", d] for row in after]
    if not sum(xs):
        return "no reference observations"
    ratio = sum(ys)/sum(xs)
    se = stdev(y-ratio*x for x, y in zip(xs, ys))/(math.sqrt(len(xs))*mean(xs))
    return f"{mean(ys):,.0f} ({100*(ratio-1):+.2f}%, paired SE {100*se:.2f} pp)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--cpu", type=Path)
    parser.add_argument("--sets", nargs="+", choices=list(right.SETS), default=["five"])
    parser.add_argument("--windows", type=int, default=48)
    parser.add_argument("--depth", type=int, choices=range(4, 9), default=6)
    parser.add_argument("--seed", type=int, default=675)
    parser.add_argument("--holdout", action="store_true", help="exclude the 48 original pilot windows")
    parser.add_argument("--volume", action="store_true", help="only count complete vectors before dominance")
    args = parser.parse_args()
    excluded = w.prior_exclusions(w.base.PivotProblem(675), args.prior, args.cpu)
    windows = w.minimal(675, excluded)
    edges = adaptive.transitions(windows, excluded)
    modes = ["base"]+args.sets
    if args.volume:
        for mode in modes:
            early = w.EARLY if mode == "base" else right.SETS[mode]
            volume = right.Volume(early, early if mode == "base" else w.POOL)
            total = sum(volume.count(adaptive.selector(edges, t)) for t in range(len(edges)))
            print(f"{mode}: {total}/{volume.size} = {total/volume.size:.6f} equivalent windows "
                  f"({100*total/volume.size/len(edges):.4f}% of vectors retained)", flush=True)
        return
    indices = choose(windows, args.windows, args.seed, args.holdout)
    inputs = bench.runner.Inputs(675)
    print(f"{len(indices)} paired paths, depth {args.depth}, seed {args.seed}. Pair filter off.")
    for mode in modes:
        rows = sample(windows, edges, indices, inputs, args.seed, mode, args.depth)
        if mode == "base":
            baseline = rows
        print(f"{mode}: {sum(r['children'] for r in rows)} children along paths", flush=True)
        for d in range(4, args.depth+1):
            print(f"  Estimated nodes/window at depth {d}: {compare(baseline, rows, d)}", flush=True)


if __name__ == "__main__":
    main()
