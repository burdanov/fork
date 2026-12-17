"""Count the effect of pair support on seven-pass windows. Single CPU, no CUDA."""
import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import window_selector_13 as adaptive
from window_selector_13 import w


@dataclass
class Totals:
    single: int = 0       # Cartesian product after one optimistic sweep
    supported: int = 0    # Cartesian product of the exact projections
    compatible: int = 0   # Actual pairs passing the boundary test
    prefixes: int = 0     # Assignments to the five other passes surviving the sweep
    eliminated: int = 0   # Of those, assignments with no permissible pair

    def add(self, other):
        self.single += other.single
        self.supported += other.supported
        self.compatible += other.compatible
        self.prefixes += other.prefixes
        self.eliminated += other.eliminated


def signatures(rule, periods):
    """Discard irrelevant trailing B cells and prefilter singleton left groups."""
    n = rule.reject_bits.bit_length()
    single = len(rule.left) == 1
    cells = rule.chain[:n] + (() if single else rule.left)
    counts = {}
    for q in periods:
        domain = w.POOL[q]
        if single:
            domain = domain - w.forbidden(q, rule.left)
        tags = {}
        for bit, x in enumerate(cells):
            for a in (x % q, (x-w.GAP[q]) % q):
                if a in domain:
                    tags[a] = tags.get(a, 0) | (1 << bit)
        counts[q] = Counter(tags.values())
        if len(tags) < len(domain):
            counts[q][0] = len(domain)-len(tags)
    left = (1 << len(cells))-(1 << n)
    return counts, left, 1 << len(cells)


def partners(domain, size, left, reject):
    """For each fixed tag, compare the optimistic test with actual partners."""
    possible, forced = 0, size-1
    for tag in domain:
        possible |= tag
        forced &= tag
    best = forced | (possible & reject)

    def accepted(z):
        return (not left or z & left != left) and not ((z+1) & ~z & reject)

    optimistic = [0]*size
    exact = [0]*size
    for tag in range(size):
        if accepted(tag | best):
            optimistic[tag] = 1
            exact[tag] = sum(count for b, count in domain.items() if accepted(tag | b))
    return optimistic, exact


def tally(rule, a, b, periods=w.EARLY):
    """Enumerate boundary tags, with each assignment counted at its multiplicity."""
    if a == b or a not in periods or b not in periods:
        raise ValueError("two different designated passes required")
    counts, left, size = signatures(rule, periods)
    x, y = counts.pop(a), counts.pop(b)
    prefix = {0: 1}
    for tags in counts.values():
        new = {}
        for tag, n in tags.items():
            for fixed, m in prefix.items():
                z = fixed | tag
                if not left or z & left != left:
                    new[z] = new.get(z, 0) + m*n
        prefix = new
    ox, nx = partners(y, size, left, rule.reject_bits)
    oy, ny = partners(x, size, left, rule.reject_bits)
    result = Totals()
    for fixed, multiplicity in prefix.items():
        sx = ex = sy = ey = pairs = 0
        for tag, n in x.items():
            z = fixed | tag
            sx += n*ox[z]
            ex += n*(nx[z] > 0)
            pairs += n*nx[z]
        for tag, n in y.items():
            z = fixed | tag
            sy += n*oy[z]
            ey += n*(ny[z] > 0)
        if not 0 <= pairs <= ex*ey <= sx*sy:
            raise ValueError("inconsistent projections")
        result.single += multiplicity*sx*sy
        result.supported += multiplicity*ex*ey
        result.compatible += multiplicity*pairs
        if sx and sy:
            result.prefixes += multiplicity
            if not pairs:
                result.eliminated += multiplicity
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--cpu", type=Path)
    parser.add_argument("--pair", nargs=2, choices=w.EARLY, type=int, default=(55, 65))
    args = parser.parse_args()
    a, b = args.pair
    if a == b:
        parser.error("two different periods required")
    excluded = w.prior_exclusions(w.base.PivotProblem(675), args.prior, args.cpu)
    windows = w.minimal(675, excluded)
    w.audit([w.Window(i, j, False, False) for i, j in windows], 675, excluded)
    edges = adaptive.transitions(windows, excluded)
    total = Totals()
    for t in range(len(edges)):
        total.add(tally(adaptive.selector(edges, t), a, b))
    print(f"{len(windows)} windows, unknown periods {a} and {b}. Boundary test only.")
    print(f"Product of domain sizes: {total.single:,} -> {total.supported:,} "
          f"({100*(1-total.supported/total.single):.3f}% fewer).")
    print(f"Compatible pairs: {total.compatible:,}.")
    print(f"Extra five-pass prefixes eliminated: {total.eliminated:,} of {total.prefixes:,} "
          f"({100*total.eliminated/total.prefixes:.3f}%).")


if __name__ == "__main__":
    main()
