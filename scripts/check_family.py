"""Count covers of the same interval with the first few forks fixed."""

import argparse
from itertools import product
from math import prod
from pathlib import Path
import sys

from check_extension import RECORDS, parameters, partitions, read_records, solver


def single_changes(holes, tail, masks, phases):
    """Keep phases that cover the cells currently private to a given pass."""
    allowed = {}
    for j in tail:
        private = holes
        for i in tail:
            if i != j:
                private &= ~masks[i][phases[i]]
        allowed[j] = [a for a, hit in masks[j].items() if not private & ~hit]
    return allowed


def constraints(holes, periods, masks, allowed):
    # Cells covered for every choice of a particular pass impose no constraint.
    for j, options in allowed.items():
        common = holes
        for a in options:
            common &= masks[j][a]
        holes &= ~common
    clauses = []
    while holes:
        bit = holes & -holes
        clauses.append([(j, hits) for j, options in allowed.items()
                        if (hits := sum(1 << i for i, a in enumerate(options)
                                        if masks[j][a] & bit))])
        terms = [f"a[{periods[j]}]={a}" for j, options in allowed.items()
                 for a in options if masks[j][a] & bit]
        print(f"cell {bit.bit_length() - 1}: " + " or ".join(terms))
        holes ^= bit
    return clauses


def solution_boxes(domains, clauses, allowance=0):
    """Yield disjoint products of choices, optionally allowing uncovered cells."""
    remaining = []
    for clause in clauses:
        possible = []
        for j, hits in clause:
            support = domains[j] & hits
            if support == domains[j]:
                break  # This cell is already guaranteed.
            if support:
                possible.append((j, support))
        else:
            if possible:
                remaining.append(possible)
            elif allowance:
                allowance -= 1
            else:
                return
    if not remaining:
        yield domains
        return

    # Split by the first pass covering a least-supported cell. The last
    # branch excludes all its hits, so the cell consumes one unit of slack.
    chosen = min(remaining, key=len)
    remaining.remove(chosen)
    parent = domains.copy()
    for j, support in chosen:
        child = parent.copy()
        child[j] = support
        yield from solution_boxes(child, remaining, allowance)
        parent[j] &= ~support
    if allowance:
        yield from solution_boxes(parent, remaining, allowance - 1)


def check(k, length, phases, nvrtc, frozen=None):
    periods, gaps = parameters(k)
    if frozen is None:
        frozen = k - 10
    split = 2 * frozen
    fixed = list(range(split))
    tail = list(range(split, 2 * k))
    prefix = phases[:split]
    masks = [{a: solver.hits(length, p, d, a) for a in range(p)}
             for p, d in zip(periods, gaps)]
    holes = (1 << length) - 1
    for j, a in enumerate(prefix):
        holes &= ~masks[j][a]
    allowed = single_changes(holes, tail, masks, phases)
    print(f"k={k}, L={length}, first {frozen} forks fixed", flush=True)
    small = [j for j in tail if periods[j] <= 64]
    large = [j for j in tail if periods[j] > 64]
    words = max(1, (holes.bit_count() + 63) // 64)
    if words > 18:
        raise ValueError("too many uncovered cells for the CUDA kernel")
    gpu = solver.Cuda(words, len(tail), 64 * words, nvrtc, len(large), True)
    total = 0
    try:
        # Once the complement at one pass is exhausted, its domain is final.
        # Later passes were unrestricted during that search, so finding new
        # phases there never requires rechecking an earlier pass.
        choices = {j: range(periods[j]) for j in tail}
        for pivot in tail:
            while True:
                choices[pivot] = [a for a in range(periods[pivot]) if a not in allowed[pivot]]
                if not choices[pivot]:
                    break
                answer = None
                for slots in partitions(holes, tail, periods, gaps, masks, choices):
                    answer, nodes = solver.search_partition(
                        gpu, length, periods, gaps, fixed, small, large, [(holes, prefix)],
                        slots, masks, 32768, "free")
                    gpu.clear()
                    total += nodes
                    if answer is not None:
                        if tuple(answer[:split]) != prefix or any(answer[j] not in slots[j] for j in tail):
                            raise RuntimeError("solution violates the search restrictions")
                        break
                if answer is None:
                    break
                more = single_changes(holes, tail, masks, answer)
                for j in tail:
                    allowed[j] = sorted(set(allowed[j]).union(more[j]))
            choices[pivot] = allowed[pivot]
    finally:
        gpu.close()
    size = prod(map(len, allowed.values()))
    for j in tail:
        if len(allowed[j]) > 1:
            print(f"period {periods[j]}: {allowed[j]}, gap {gaps[j]}")

    clauses = constraints(holes, periods, masks, allowed)
    domains = {j: (1 << len(options)) - 1 for j, options in allowed.items()}
    count = sum(prod(bits.bit_count() for bits in box.values())
                for box in solution_boxes(domains, clauses))
    if size <= 1000:
        direct = sum(solver.valid_cover(prefix + row, length, periods, gaps, "free")
                     for row in product(*(allowed[j] for j in tail)))
        if direct != count:
            raise RuntimeError("combination count disagrees with direct enumeration")
    print(f"{count}/{size} combinations cover the interval", flush=True)

    print(f"Exactly {count} covers with this prefix ({total:,} states)", flush=True)
    return count, allowed, domains, clauses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forks", type=int, choices=range(13, 21))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--records", type=Path, default=RECORDS)
    source.add_argument("--three", action="store_true", help="use a whole-fork three-center seed")
    parser.add_argument("--fixed", type=int, help="number of fixed forks (default: k-10)")
    parser.add_argument("--nvrtc", type=Path)
    args = parser.parse_args()
    if args.three:
        from centers import three_centers
        records = {k: (n, tuple(a)) for k, (n, _, _, a) in three_centers().items()}
    else:
        records = read_records(args.records)
    if args.forks not in records:
        parser.error("no starting cover for this number of forks")
    if args.fixed is not None and not max(1, args.forks - 15) <= args.fixed < args.forks:
        parser.error("keep at least one fork fixed and leave 1..15 forks free")
    check(args.forks, *records[args.forks], args.nvrtc, args.fixed)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(str(exc))
