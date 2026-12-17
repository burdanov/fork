"""Build the reduced M(13) window list, check the reduction and optionally export it.

CPU only. This does not search for a cover of length 675 or modify any solver log.
"""
import argparse
from bisect import bisect_right
from collections import Counter, deque
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from math import exp, log, prod
import os
from pathlib import Path
from statistics import correlation

import check_free_13 as base


FIXED = {5: 0, 7: 0, 25: 1, 11: 0, 13: 0}
GAP = dict(zip(base.PERIODS, base.GAPS))
PERIOD = 25 * 7 * 11 * 13
EARLY = (17, 19, 23, 35, 49, 55, 65)
LATE = (37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79)
HOLES = [x for x in range(PERIOD)
         if all((x-a) % q not in (0, GAP[q]) for q, a in FIXED.items())]
N = len(HOLES)


def hole(index):
    cycle, i = divmod(index, N)
    return cycle * PERIOD + HOLES[i]


def prefix(i):
    return tuple((a-hole(i)-1) % q for q, a in FIXED.items())


def pools():
    """Unanchored canonical phases in the coordinate system of FIXED."""
    allowed = [list(range(q)) for q in base.PERIODS]
    for q, a in FIXED.items():
        allowed[base.PERIODS.index(q)] = [a]
    masks = [{a: 0 for a in choices} for choices in allowed]
    roots = base.cuda.canonical_roots(0, base.FIXED, allowed, masks)
    pairs = {(v, w) for _, (_, _, _, v, w) in roots}
    vs, ws = {v for v, w in pairs}, {w for v, w in pairs}
    if len(pairs) != len(vs) * len(ws):
        raise ValueError("35 and 49 did not factor")
    result = {q: set(range(q)) for q in GAP if q not in FIXED}
    result.update({35: vs, 49: ws})
    for q in (55, 65, 77):
        result[q] = set(base.pair_choices(q, 0, 0))
    return result


POOL = pools()


def forbidden(q, edges):
    return {a % q for x in edges for a in (x, x-GAP[q])}


def volume(edges):
    """Count seven-pass assignments before any pruning on the interval."""
    return prod(len(POOL[q])-len(POOL[q] & forbidden(q, edges)) for q in EARLY)


@dataclass(frozen=True)
class Window:
    i: int
    j: int
    left: bool
    right: bool

    @property
    def edges(self):
        return ([hole(self.i)] if self.left else []) + ([hole(self.j)] if self.right else [])

    def domains(self):
        """Local coordinates start at h_i+1. A free right endpoint can lie beyond L."""
        offset = hole(self.i) + 1
        choices = {q: [(a-offset) % q] for q, a in FIXED.items()}
        for q, pool in POOL.items():
            choices[q] = sorted((a-offset) % q for a in pool - forbidden(q, self.edges))
        return [choices[q] for q in base.PERIODS]


def check_left_domain(i, original):
    """Translate a left-anchored window into the old canonical coordinates."""
    row = prefix(i)
    old = original.options(row)
    local = Window(i, i+1, True, False).domains()
    for k in original.small + base.WIDE:
        if set(local[k]) == set(old[k]):
            continue
        # A tie for an isolated residue of 35 is broken in different
        # coordinates. Compare complete residue sets after 5 and 7.
        if base.PERIODS[k] != 35:
            raise ValueError(f"domain mismatch at {i}, period {base.PERIODS[k]}")
        prime = base.cuda.hits(35, 5, 2, row[0]) | base.cuda.hits(35, 7, 2, row[1])
        def visible(phases):
            return {base.cuda.hits(35, 35, GAP[35], a) & ~prime for a in phases}
        if visible(local[k]) != visible(old[k]):
            raise ValueError(f"35 did not translate at {i}")


def prior_exclusions(original, path, cpu=None):
    """Read only complete NO decisions from the matching 675 pivot ledger."""
    if path is None:
        return frozenset()
    if original.length != 675 or not isinstance(original, base.PivotProblem):
        raise ValueError("the prior ledger is only valid for 675 and the pivot split")
    expected = base.signature(original)
    by_prefix = {prefix(i): i for i in range(N)}
    done = set()
    cpu_hash = None
    with path.open(encoding="utf-8") as file:
        for line in file:
            rec = json.loads(line)
            index = rec["index"]
            if (rec["signature"] != expected or type(index) is not int or not 0 <= index < N
                    or tuple(rec["prefix"]) != original.rows[index][1]
                    or rec["answer"] is not None or rec["backend"] not in ("cpu", "gpu")
                    or type(rec["nodes"]) is not int or rec["nodes"] <= 0):
                raise ValueError("not a completed negative pivot decision")
            if rec["backend"] == "cpu":
                if cpu_hash is None:
                    cpu_hash = sha256((cpu or default_cpu()).read_bytes()).hexdigest()
                if rec.get("binary") != cpu_hash:
                    raise ValueError("different CPU executable in prior ledger")
            i = by_prefix[original.rows[index][1]]
            if i in done:
                raise ValueError("duplicate pivot decision")
            check_left_domain(i, original)
            done.add(i)
    return frozenset(done)


def default_cpu():
    return base.ROOT/"build"/("fork_search_13.exe" if os.name == "nt" else "fork_search_13")


def minimal(length, excluded=frozenset()):
    if not 0 < length < PERIOD:
        raise ValueError("length outside the test range")
    doubled = HOLES + [x+PERIOD for x in HOLES]
    # Excluding an anchor does not remove a hole from anyone's target.
    starts = [i for i in range(N) if i not in excluded]
    if not starts:
        raise ValueError("the prior ledger already excludes all starts")
    end = [bisect_right(doubled, HOLES[i]+length) for i in starts]
    # Keep the last remaining left index for each common right boundary.
    following = end[1:] + [end[0]+N]
    return [(i, j) for i, j, nj in zip(starts, end, following) if j < nj]


def orient(pairs, excluded=frozenset()):
    """Minimize the sum of volumes over cyclic edge decisions.

    At edge t, 1 means that window t must leave its right endpoint free.
    2 gives the next window a free left endpoint, 0 adds no constraint.
    """
    count = len(pairs)
    allowed, costs = [], []
    for t, (i, j) in enumerate(pairs):
        ni, nj = pairs[(t+1) % count]
        if t+1 == count:
            ni, nj = ni+N, nj+N
        choices = [0]
        if nj == j+1:
            choices.append(1)
        if all(x % N in excluded for x in range(i+1, ni)):
            choices.append(2)
        allowed.append(choices)
        costs.append((volume([]), volume([hole(j)]), volume([hole(i)]),
                      volume([hole(i), hole(j)])))
    if [0] not in allowed:
        raise ValueError("need a break in the cycle to guarantee acyclicity")

    best = None
    for last in allowed[-1]:
        scores, back = {last: 0}, []
        for options, costs_here in zip(allowed, costs):
            step = {v: min((score + costs_here[2*(u == 2)+(v == 1)], u)
                           for u, score in scores.items()) for v in options}
            scores = {v: entry[0] for v, entry in step.items()}
            back.append(step)
        if best is None or scores[last] < best[0]:
            v = last
            plan = []
            for (i, j), step in zip(reversed(pairs), reversed(back)):
                u = step[v][1]
                plan.append(Window(i, j, u == 2, v == 1))
                v = u
            best = scores[last], plan[::-1]
    return best


def audit(plan, length, excluded=frozenset()):
    """Check all shifted inclusions and independently topologically sort the plan."""
    by_left = {w.i: t for t, w in enumerate(plan)}
    if (len(by_left) != len(plan) or not plan or set(by_left) & excluded
            or list(by_left) != sorted(by_left)):
        raise ValueError("incorrect left indices")
    doubled = HOLES + [x+PERIOD for x in HOLES]
    for i, x in enumerate(HOLES):
        if i in excluded:
            # Hitting the target of an excluded i forces a hit on i itself.
            # The target for i-1 then follows by inclusion, also across zero.
            j = bisect_right(doubled, x+length)
            if not (hole(i-1)+length < hole(j) and hole(j-1) <= x+length < hole(j)):
                raise ValueError("invalid shift to the previous target")
            continue
        k = i
        while k % N not in by_left:
            k += 1
        w = plan[by_left[k % N]]
        j = w.j + (k//N)*N
        if not (hole(j-1) <= x+length < hole(j)):
            raise ValueError(f"window {i} does not contain its representative")

    incoming = [0]*len(plan)
    arcs = [[] for _ in plan]
    for t, w in enumerate(plan):
        i, j = w.i, w.j
        nxt = i+1
        while nxt % N in excluded:
            nxt += 1
        if not (hole(j)-hole(i) > length and hole(j-1)-hole(i) <= length
                and hole(j)-hole(nxt) <= length):
            raise ValueError("nonminimal interval")
        if w.left:
            prev = plan[t-1]
            pi, pj = prev.i, prev.j
            if t == 0:
                pi, pj = pi-N, pj-N
            if any(k % N not in excluded for k in range(pi+1, i)) or not i < pj < j:
                raise ValueError("the left requirement has no predecessor")
            arcs[t-1].append(t)
            incoming[t] += 1
        if w.right:
            nxt = plan[(t+1) % len(plan)]
            ni, nj = nxt.i, nxt.j
            if t+1 == len(plan):
                ni, nj = ni+N, nj+N
            if nj != j+1 or not i < ni < j:
                raise ValueError("the right requirement has no predecessor")
            arcs[(t+1) % len(plan)].append(t)
            incoming[t] += 1
    queue = deque(i for i, d in enumerate(incoming) if not d)
    order = []
    while queue:
        t = queue.popleft()
        order.append(t)
        for u in arcs[t]:
            incoming[u] -= 1
            if incoming[u] == 0:
                queue.append(u)
    if len(order) != len(plan):
        raise ValueError("cyclic requirements")
    return order


def check_control():
    """Find a reduced window compatible with the length-674 example."""
    original = base.PivotProblem(674)
    _, row = original.control()
    _, plan = orient(minimal(674))
    audit(plan, 674)
    for w in plan:
        if prefix(w.i) != tuple(row[j] for j in original.fixed):
            continue
        domains = w.domains()
        # A tie in the representative of an isolated residue of 35 may
        # resolve differently after translation. Try all representatives.
        j = base.PERIODS.index(35)
        for a in domains[j]:
            v = list(row)
            v[j] = a
            if (all(x in d for x, d in zip(v, domains))
                    and base.cuda.valid_cover(v, 674, base.PERIODS, base.GAPS, "free")
                    and not any((edge-hole(w.i)-1-x) % q in (0, GAP[q])
                                for edge in w.edges for q, x in zip(base.PERIODS, v))):
                print(f"674 control: left hole {hole(w.i)}, right hole {hole(w.j)}.")
                return w, v
    raise ValueError("reduced search lost the control")


def scores(original):
    """An exploratory statistic for the old, left-anchored benchmark only."""
    holes, features, nodes = [], [], []
    with (base.ROOT/"docs/free-13-benchmark.csv").open(encoding="ascii") as file:
        for record in csv.DictReader(file):
            h, row = original.rows[int(record["index"])]
            if row != tuple(int(record[f"a{q}"]) for q in FIXED):
                raise ValueError("benchmark has a different prefix")
            domains = original.options(row)
            score = -h.bit_count()
            for q in LATE:
                j = base.PERIODS.index(q)
                score += log(sum(exp((h & original.hits[j][a]).bit_count()) for a in domains[j]))
            holes.append(h.bit_count())
            features.append(score)
            nodes.append(log(int(record["gpu_new_nodes"])))
    print(f"{len(nodes)} original roots, correlation with log(nodes): "
          f"holes {correlation(holes, nodes):.3f}, score {correlation(features, nodes):.3f}.")


def build_plan(original, excluded=frozenset()):
    total, plan = orient(minimal(675, excluded), excluded)
    order = audit(plan, 675, excluded)
    if sum(volume(w.edges) for w in plan) != total:
        raise ValueError("plan reconstruction failed")
    for w in plan:
        if not 0 < w.j-w.i-1 <= 192:
            raise ValueError("too many holes for the current format")
        for idx in original.small + base.WIDE:
            q = base.PERIODS[idx]
            count = len(POOL[q] - forbidden(q, w.edges))
            if not 1 <= count <= (96 if idx in base.WIDE else 64):
                raise ValueError("domain does not fit")
    return total, plan, order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="export in topological order")
    parser.add_argument("--prior", type=Path, help="read a completed.jsonl from the old pivot split")
    parser.add_argument("--cpu", type=Path, help="binary used for CPU entries of the prior ledger")
    args = parser.parse_args()
    original = base.PivotProblem(675)
    old = {row: i for i, (_, row) in enumerate(original.rows)}
    if N != 6435 or set(old) != {prefix(i) for i in range(N)}:
        raise ValueError("old roots differ from hole shifts")
    baseline = sum(volume([x]) for x in HOLES)
    ids = [base.PERIODS.index(q) for q in EARLY]
    direct = sum(prod(len(d[j]) for j in ids) for d in map(original.options, old))
    if baseline != direct:
        raise ValueError("incorrect original domains")
    excluded = prior_exclusions(original, args.prior, args.cpu)
    total, plan, order = build_plan(original, excluded)
    counts = Counter((w.left, w.right) for w in plan)
    if not excluded and (len(plan), baseline, total) != (4335, 2794220985780, 2137469332632):
        raise ValueError("unexpected totals")
    if args.csv and args.prior and args.csv.resolve() == args.prior.resolve():
        parser.error("the CSV target would overwrite the prior ledger")
    print(f"Period {PERIOD}, original {N}, prior {len(excluded)}, minimal {len(plan)}.")
    print("Both, left, right, neither:", counts[True, True], counts[True, False],
          counts[False, True], counts[False, False])
    print(f"Seven-pass volume: {baseline:,} -> {total:,} ({100*(1-total/baseline):.2f}% fewer).")
    check_control()
    scores(original)
    if args.csv:
        with args.csv.open("w", newline="", encoding="ascii") as file:
            csvfile = csv.writer(file, lineterminator="\n")
            csvfile.writerow(["order", "window", "prefix_index", "left", "right", "holes",
                              "require_left_free", "require_right_free", "volume"])
            for rank, t in enumerate(order):
                w = plan[t]
                csvfile.writerow([rank, t, old[prefix(w.i)], hole(w.i), hole(w.j),
                                  w.j-w.i-1, int(w.left), int(w.right), volume(w.edges)])


if __name__ == "__main__":
    main()
