"""Sample one path per window in the scalar model of free_13.cuh. No GPU or logs."""
import argparse
from collections import Counter
from functools import reduce
from operator import and_, or_
from pathlib import Path
import random

import bench_window_selector_13 as bench
from window_selector_13 import w


def observe_pair(stats, variables, fixed, domains, tags, rule, scores, gain, slack):
    """Observe the proposed cuts without modifying the original path."""
    x, y = variables
    threshold = gain[x]+gain[y]-slack
    compatible = [(a, b) for a in domains[x] for b in domains[y]
                  if not rule.reject(tags[x][a] | tags[y][b] | fixed)]
    enough = [(a, b) for a, b in compatible if scores[x][a]+scores[y][b] >= threshold]

    def product(rows):
        return len({a for a, _ in rows})*len({b for _, b in rows})

    before = len(domains[x])*len(domains[y])
    boundary, after = product(compatible), product(enough)
    key = tuple(w.base.PERIODS[bench.TAIL[p]] for p in variables)
    stats[key] += 1
    stats["before"] += before
    stats["boundary"] += boundary
    stats["after"] += after
    stats["shrunk"] += after < before
    stats["empty"] += not enough
    stats["extra"] += after < boundary


def walk(job, inputs, stats, rng, greedy, *, quantiles=None, stop_depth=None):
    """Stop before any rare-cell branch. Scores use Python bitsets of actual holes."""
    choices = job.domains()
    holes, _ = inputs.root(job)
    domains, hits, tags = [], [], {}
    early = [p for p, j in enumerate(bench.TAIL) if w.base.PERIODS[j] in job.periods]
    for p, j in enumerate(bench.TAIL):
        q = w.base.PERIODS[j]
        if job.all_right:
            domain, tags[p], _ = bench.right.phase_data(job, inputs, holes, j, choices[j])
        else:
            domain = w.base.cuda.undominated(holes, choices[j], inputs.hits[j], q, w.GAP[q])
            if p in early:
                if domain != choices[j]:
                    raise ValueError("unexpected early dominance")
                tags[p] = {a: job.rule.tag(q, w.hole(job.i)+1+a) for a in domain}
        domains.append(domain)
        hits.append({a: holes & inputs.hits[j][a] for a in domain})
    active = list(range(len(domains)))
    weights = [holes]*3 + [0]*3
    depth = 0
    size = 1
    while holes:
        stats["level", depth] += size
        if depth == stop_depth:
            return
        depth += 1
        stats["nodes"] += 1
        if len(active) <= 8:
            stats["truncated"] += 1
            return
        optimistic = {}
        for p in tags:
            codes = [tags[p][a] for a in domains[p]]
            optimistic[p] = reduce(and_, codes) | (reduce(or_, codes) & job.rule.reject_bits)
        for p in tags:
            rest = reduce(or_, (optimistic[q] for q in tags if p != q))
            domains[p] = [a for a in domains[p] if not job.rule.reject(rest | tags[p][a])]
            if not domains[p]:
                return

        weights = [plane & holes for plane in weights]

        def weight(cells):
            return sum((cells & plane).bit_count() << bit for bit, plane in enumerate(weights))

        demand = weight(holes)
        scores = {p: {a: weight(hits[p][a]) for a in domains[p]} for p in active}
        for iteration in range(25):
            if iteration:
                for p in active:
                    for a in domains[p]:
                        cells = hits[p][a]
                        delta = (cells & inc).bit_count() - (cells & dec).bit_count()
                        scores[p][a] = scores[p][a]*(2 if iteration == 24 else 1) + step*delta
            best = {p: max(domains[p], key=scores[p].__getitem__) for p in active}
            gain = {p: scores[p][best[p]] for p in active}
            slack = sum(gain.values())-demand-(previous if iteration == 24 else 0)
            if slack < 0:
                return
            forced = []
            for p in active:
                threshold = gain[p]-slack
                if threshold > 0:
                    domains[p] = [a for a in domains[p] if scores[p][a] >= threshold]
                if len(domains[p]) == 1:
                    forced.append(p)
            if iteration == 24 or forced or (iteration == 0 and slack < 2):
                break

            seen = twice = 0
            for p in active:
                hit = hits[p][best[p]]
                twice |= seen & hit
                seen |= hit
            missed = holes & ~seen
            if not missed:
                raise RuntimeError("possible cover in a diagnostic path, verify separately")
            twice &= holes
            mass = missed.bit_count()+twice.bit_count()
            shift = 2 if 3*slack >= 7*mass else 1 if slack >= mass else 0
            step = 1 << shift
            inc = missed & ~reduce(and_, weights[shift:])
            dec = twice & reduce(or_, weights[shift:])
            previous = demand
            demand += step*(inc.bit_count()-dec.bit_count())
            up, down = inc, dec
            for k in range(shift, 6):
                old = weights[k]
                weights[k] ^= up | down
                up &= old
                down &= ~old

        variables = [p for p in early if len(domains[p]) > 1]
        if len(variables) == 2:
            fixed = reduce(or_, (tags[p][domains[p][0]] for p in early if p not in variables), 0)
            for p in set(tags)-set(early):
                fixed |= reduce(and_, (tags[p][a] for a in domains[p]))
            observe_pair(stats, variables, fixed, domains, tags, job.rule, scores, gain, slack)

        if forced:
            seen = overlap = 0
            for p in forced:
                hit = hits[p][domains[p][0]]
                overlap |= hit & seen
                seen |= hit
                active.remove(p)
            if weight(overlap) > slack:
                return
            stats["children"] += 1
            holes &= ~seen
        else:
            candidates = [p for p in active if len(domains[p]) <= 2*len(domains)]
            if not candidates:
                stats["truncated"] += 1
                return
            p = min(candidates, key=lambda p: 3*len(domains[p])-gain[p])
            size *= len(domains[p])
            stats["children"] += len(domains[p])
            if greedy:
                a = best[p]
            elif quantiles is not None:
                a = domains[p][int(quantiles[depth-1]*len(domains[p]))]
            else:
                a = rng.choice(domains[p])
            domains[p] = [a]
            active.remove(p)
            holes &= ~hits[p][a]
    raise RuntimeError("possible cover in a diagnostic path, verify separately")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--cpu", type=Path)
    parser.add_argument("--windows", type=int, default=48)
    parser.add_argument("--seed", type=int, default=675)
    args = parser.parse_args()
    excluded = w.prior_exclusions(w.base.PivotProblem(675), args.prior, args.cpu)
    windows = w.minimal(675, excluded)
    if not 1 <= args.windows <= len(windows):
        parser.error("invalid sample size")
    edges = bench.adaptive.transitions(windows, excluded)
    order = sorted(range(len(windows)), key=lambda t: (windows[t][1]-windows[t][0], windows[t][0]))
    indices = w.base.benchmark_indices(len(windows), args.windows, args.seed)
    jobs = [bench.Job(*windows[t], bench.adaptive.selector(edges, t))
            for t in (order[k] for k in indices)]
    inputs = bench.runner.Inputs(675)
    rng = random.Random(args.seed)
    for greedy in (False, True):
        stats = Counter()
        for job in jobs:
            walk(job, inputs, stats, rng, greedy)
        cases = {k: v for k, v in stats.items() if isinstance(k, tuple)}
        print("Best score" if greedy else "Uniform slot", f"({len(jobs)} paths)")
        print(f"  Nodes {stats['nodes']}, truncated paths {stats['truncated']}, "
              f"pair checks {sum(cases.values())} {cases}")
        print(f"  Smaller domains {stats['shrunk']}, empty {stats['empty']}, "
              f"additional reductions from scores {stats['extra']}")
        print(f"  Products before / boundary / with scores: "
              f"{stats['before']:,} / {stats['boundary']:,} / {stats['after']:,}")


if __name__ == "__main__":
    main()
