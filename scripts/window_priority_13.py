"""Optimize window priorities for short boundary conditions. No CUDA execution."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from functools import lru_cache
from math import prod
from pathlib import Path

import check_free_13_windows as w


@dataclass(frozen=True)
class Rule:
    i: int
    j: int
    left: tuple
    right: tuple
    cost: int

    @property
    def window(self):
        # Only a one-cell condition is an unconditional phase restriction.
        return w.Window(self.i, self.j, len(self.left) == 1, len(self.right) == 1)

    @property
    def groups(self):
        return tuple(g for g in (self.left, self.right) if len(g) > 1)


def nonempty_subsets(block):
    """Terms of the union over cells required to remain free."""
    if not block:
        return [((), 1)]
    parts = [((), -1)]
    for x in block:
        parts += [(a+(x,), -s) for a, s in parts]
    return parts[1:]


class Volume:
    """Count assignments to the designated passes by inclusion-exclusion."""

    def __init__(self, periods=w.EARLY):
        self.periods = tuple(periods)
        self.widths = [len(w.POOL[q]) for q in periods]
        self.hits = [[sum(1 << a for a in (x, (x-w.GAP[q]) % q) if a in w.POOL[q])
                      for x in range(q)] for q in periods]

    def avoid(self, points):
        if len(points) <= 1:
            if not points:
                return prod(self.widths)
            x = points[0]
            return prod(n - b[x % q].bit_count()
                        for n, b, q in zip(self.widths, self.hits, self.periods))
        count = 1
        for n, b, q in zip(self.widths, self.hits, self.periods):
            mask = 0
            for x in points:
                mask |= b[x % q]
            count *= n - mask.bit_count()
        return count

    def count(self, left, right):
        ls, rs = nonempty_subsets(left), nonempty_subsets(right)
        return sum(a*b*self.avoid(u+v) for u, a in ls for v, b in rs)


def linearize(pairs, excluded, radius):
    """Cut the cycle where no condition of at most 'radius' cells can cross."""
    n = len(pairs)
    for t, (i, j) in enumerate(pairs):
        ni, nj = pairs[(t+1) % n]
        if t+1 == n:
            ni, nj = ni+w.N, nj+w.N
        if nj-j > radius and sum(k % w.N not in excluded for k in range(i+1, ni+1)) > radius:
            return pairs[t+1:] + [(a+w.N, b+w.N) for a, b in pairs[:t+1]]
    raise ValueError("no independent cut at this radius")


def boundary(pairs, t, u, excluded, radius):
    """Absolute positions, closest first. Missing or overly long conditions are relaxed."""
    if u is None:
        return ()
    i, j = pairs[t]
    a, b = pairs[u]
    if u < t:
        group = []
        for x in range(i, a, -1):
            if x % w.N not in excluded:
                group.append(w.hole(x))
                if len(group) > radius:
                    return ()
        return tuple(group)
    if b-j > radius:
        return ()
    return tuple(w.hole(x) for x in range(j, b))


def optimize(pairs, excluded, radius, volume=None):
    """Exact minimum within the radius, using suffix minima of priority."""
    if not 1 <= radius <= 4:
        raise ValueError("radius must be between 1 and 4")
    volume = volume or Volume()
    line = linearize(pairs, excluded, radius)
    n = len(line)

    @lru_cache(maxsize=256)
    def block(t, u):
        return boundary(line, t, u, excluded, radius)

    # Each retained stack element is (position, left condition). A removed
    # suffix gets its first earlier neighbour to the right at this step.
    @lru_cache(maxsize=2048)
    def price(t, left, right):
        return volume.count(left, right)

    scores = {(): 0}
    history = []
    for t in range(n):
        best = {}
        for state, subtotal in scores.items():
            cut = 0
            while cut < len(state) and state[cut][0] < t-radius:
                u, left = state[cut]
                subtotal += price(u, left, ())
                cut += 1
            active = state[cut:]
            for keep in range(len(active), -1, -1):
                prev = active[keep-1][0] if keep else None
                new = active[:keep]+((t, block(t, prev)),)
                if new not in best or subtotal < best[new][0]:
                    best[new] = (subtotal, state, len(active)-keep)
                if keep:
                    u, left = active[keep-1]
                    subtotal += price(u, left, block(u, t))
        history.append(best)
        scores = {s: rec[0] for s, rec in best.items()}

    minimum, state = min(((value+sum(price(u, left, ()) for u, left in s), s)
                          for s, value in scores.items()), key=lambda pair: pair[0])
    pops = []
    for step in reversed(history):
        _, state, k = step[state]
        pops.append(k)
    stack, removed = [], []
    for t, count in enumerate(reversed(pops)):
        for _ in range(count):
            removed.append(stack.pop())
        stack.append(t)
    order = stack + removed[::-1]
    result = reconstruct(line, order, excluded, radius, volume)
    if sum(r.cost for r in result) != minimum:
        raise ValueError("priority reconstruction changed the minimum")
    return result


@dataclass(frozen=True)
class GroupWindow(w.Window):
    groups: tuple


def as_window(rule):
    item = rule.window
    if not rule.groups:
        return item
    return GroupWindow(item.i, item.j, item.left, item.right, rule.groups)


def audit(rules, pairs, excluded, radius):
    """Check all implications against actual circular neighbours, without the cut."""
    n = len(pairs)
    if len(rules) != n or sorted((r.i, r.j) for r in rules) != pairs:
        raise ValueError("the new order does not cover the original windows")
    index = {i: k for k, (i, _) in enumerate(pairs)}
    seen = set()
    for r in rules:
        t = index[r.i]
        for direction, group in ((-1, r.left), (1, r.right)):
            expected = []
            for d in range(1, min(n, radius+1)):
                cycle, u = divmod(t + direction*d, n)
                if u not in seen:
                    continue
                a, b = pairs[u]
                a += cycle*w.N
                b += cycle*w.N
                if direction < 0:
                    expected = [w.hole(x) for x in range(r.i, a, -1) if x % w.N not in excluded]
                    if len(expected) <= radius and not a < r.i < b < r.j:
                        raise ValueError("left neighbour does not overlap")
                else:
                    expected = [w.hole(x) for x in range(r.j, b)]
                    if len(expected) <= radius and not r.i < a < r.j < b:
                        raise ValueError("right neighbour does not overlap")
                break
            if len(expected) > radius:
                expected = []
            if tuple(expected) != group:
                raise ValueError("unjustified boundary requirement")
        if not 0 <= r.cost <= w.volume(r.window.edges):
            raise ValueError("invalid cost")
        seen.add(t)


def prepare(original, excluded, radius):
    baseline, plan, _ = w.build_plan(original, excluded)
    pairs = [(p.i, p.j) for p in plan]
    rules = optimize(pairs, excluded, radius)
    audit(rules, pairs, excluded, radius)
    total = sum(r.cost for r in rules)
    if total > baseline or (radius == 1 and total != baseline):
        raise ValueError("did not reproduce or improve the singleton bound")
    return baseline, rules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--cpu", type=Path)
    parser.add_argument("--radius", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    original = w.base.PivotProblem(675)
    excluded = w.prior_exclusions(original, args.prior, args.cpu)
    baseline, rules = prepare(original, excluded, args.radius)
    total = sum(r.cost for r in rules)
    print(f"{len(rules)} windows, {sum(bool(r.groups) for r in rules)} with group tests.")
    print("Number of requirements per window:",
          dict(sorted(Counter(bool(r.left)+bool(r.right) for r in rules).items())))
    print(f"Seven-pass volume: {baseline:,} -> {total:,} ({100*(1-total/baseline):.3f}% fewer).")
    if args.csv:
        if args.prior and args.prior.resolve() == args.csv.resolve():
            parser.error("cannot overwrite the input ledger")
        with args.csv.open("w", newline="", encoding="ascii") as file:
            table = csv.writer(file, lineterminator="\n")
            table.writerow(["priority","i","j","left_hole","right_hole","free_in_left",
                            "free_in_right","seven_pass_volume"])
            for priority, r in enumerate(rules):
                table.writerow([priority, r.i, r.j, w.hole(r.i), w.hole(r.j),
                                " ".join(map(str, r.left)), " ".join(map(str, r.right)), r.cost])


def reconstruct(line, order, excluded, radius, volume):
    """Independently read conditions from the nearest higher priority on each side."""
    if sorted(order) != list(range(len(line))):
        raise ValueError("not a permutation")
    seen = set()
    result = []
    for t in order:
        i, j = line[t]
        shift = i // w.N
        groups = []
        for direction in (-1, 1):
            u = next((t+d*direction for d in range(1, radius+1) if t+d*direction in seen), None)
            group = boundary(line, t, u, excluded, radius)
            groups.append(tuple(x-shift*w.PERIOD for x in group))
        result.append(Rule(i-shift*w.N, j-shift*w.N, *groups, volume.count(*groups)))
        seen.add(t)
    return result


if __name__ == "__main__":
    main()
