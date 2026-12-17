"""Enumerate one-hole paths starting at a known covering (CPU only)."""

import argparse
from collections import Counter, deque
from itertools import combinations, product
from pathlib import Path
import sys

from check_extension import RECORDS, parameters, read_records, solver


def graph(covers, start):
    """Join all covers differing in at most d passes, for successive d."""
    rows = sorted(covers)
    edges = [[] for _ in range(len(start) + 1)]
    for i, j in combinations(range(len(rows)), 2):
        distance = sum(x != y for x, y in zip(rows[i], rows[j]))
        edges[distance].append((i, j))

    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    source = rows.index(start)
    for distance in range(1, len(edges)):
        for i, j in edges[distance]:
            parent[root(i)] = root(j)
        sizes = Counter(root(i) for i in range(len(rows)))
        print(f"Move limit {distance}, components {len(sizes)}, "
              f"sizes {sorted(sizes.values(), reverse=True)}, initial {sizes[root(source)]}")
        if distance == 1:
            initial = {a for i, a in enumerate(rows) if root(i) == root(source)}
        if len(sizes) == 1:
            return initial


def walk(start, periods, gaps, length, frozen):
    """Enumerate the connected component allowing one miss and one phase per move."""
    full = (1 << length) - 1
    masks = [[solver.hits(length, p, d, a) for a in range(p)]
             for p, d in zip(periods, gaps)]
    distance = {start: 0}
    parent = {start: None}
    missing = {}
    queue = deque([start])
    while queue:
        row = queue.popleft()
        prefix = [full]
        for j, a in enumerate(row):
            prefix.append(prefix[-1] & ~masks[j][a])
        if prefix[-1].bit_count() > 1:
            raise RuntimeError("invalid intermediate placement")
        missing[row] = prefix[-1].bit_length() - 1 if prefix[-1] else None
        suffix = full
        for j in range(len(row) - 1, 2 * frozen - 1, -1):
            # Remove just pass j. At least one of any two missing cells
            # must be hit by its new phase. Each cell has just two options.
            need = prefix[j] & suffix
            suffix &= ~masks[j][row[j]]
            q, d = periods[j], gaps[j]
            if need.bit_count() < 2:
                options = range(q)
            else:
                first = need & -need
                rest = need ^ first
                x = first.bit_length() - 1
                y = (rest & -rest).bit_length() - 1
                options = sorted({x % q, (x - d) % q, y % q, (y - d) % q})
            for a in options:
                if a == row[j] or (need & ~masks[j][a]).bit_count() > 1:
                    continue
                other = row[:j] + bytes([a]) + row[j + 1:]
                if other not in parent:
                    distance[other] = distance[row] + 1
                    parent[other] = row
                    queue.append(other)
    return distance, parent, missing


def check_overlap(nodes, length, periods, gaps):
    """Every intersecting interval of length L+1 lies in [-L, 2L-1]."""
    full = (1 << length) - 1
    masks = [[solver.hits(3 * length, p, d, (a + length) % p) for a in range(p)]
             for p, d in zip(periods, gaps)]
    for row, hole in nodes.items():
        missing = (1 << (3 * length)) - 1
        for j, a in enumerate(row):
            missing &= ~masks[j][a]
        if (missing >> length) & full != (0 if hole is None else 1 << hole):
            raise RuntimeError("independent hole check failed")
        left = length - (missing & full).bit_length()
        right_bits = (missing >> (2 * length)) | (1 << length)
        right = (right_bits & -right_bits).bit_length() - 1
        if hole is None and (left or right):
            return row, -left
        if hole is not None:
            if hole + left > length:
                return row, -left
            if length - 1 - hole + right > length:
                return row, hole + 1
    return None


def direct_cost(first, second, full):
    """Minimize the peak hole count while changing each differing phase once."""
    old, new = [], []
    for a, b in zip(first, second):
        if a == b:
            full &= ~a
        else:
            old.append(a)
            new.append(b)
    if not full:
        return 0
    n = len(old)
    if n > 20:
        raise ValueError("direct comparison requires a subset table for too many changes")
    # before[s] and after[s] are unions of the old and new masks in subset s.
    # At s the old phases outside s and the new phases inside s are active.
    end = (1 << n) - 1
    before = [0] * (end + 1)
    after = [0] * (end + 1)
    cost = [0] * (end + 1)
    for s in range(1, end + 1):
        bit = s & -s
        j = bit.bit_length() - 1
        before[s] = before[s ^ bit] | old[j]
        after[s] = after[s ^ bit] | new[j]
    for s in range(1, end + 1):
        missing = (full & ~(before[end ^ s] | after[s])).bit_count()
        # Choose the last changed phase. No predecessor can beat 'missing'.
        best = cost[s & (s - 1)]
        rest = s & (s - 1)
        while rest and best > missing:
            best = min(best, cost[s ^ (rest & -rest)])
            rest &= rest - 1
        cost[s] = max(best, missing)
    return cost[end]


def one_hole_distances(covers, nodes):
    """Run simultaneous BFSs from the full covers, using one bit per source."""
    rows = covers + [row for row, hole in nodes.items() if hole is not None]
    groups = []
    for j in range(len(rows[0])):
        if all(row[j] == rows[0][j] for row in rows):
            continue
        # Rows equal outside j form a clique. Use one union per clique
        # instead of traversing every edge of a potentially large clique.
        by_rest = {}
        for i, row in enumerate(rows):
            key = row[:j] + row[j + 1:]
            by_rest.setdefault(key, []).append(i)
        groups.extend(group for group in by_rest.values() if len(group) > 1)

    n = len(covers)
    distances = [[0] * n for _ in range(n)]
    reach = [1 << i for i in range(n)] + [0] * (len(rows) - n)
    all_sources = (1 << n) - 1
    depth = 0
    while any(bits != all_sources for bits in reach[:n]):
        depth += 1
        # Read only the old layer, even if a vertex is in multiple cliques.
        following = reach.copy()
        for group in groups:
            union = 0
            for i in group:
                union |= reach[i]
            for i in group:
                following[i] |= union
        if following == reach:
            raise RuntimeError("disconnected one-hole graph")
        for i in range(n):
            added = following[i] ^ reach[i]
            while added:
                bit = added & -added
                distances[i][bit.bit_length() - 1] = depth
                added ^= bit
        reach = following
    return distances


def check_separator(rows, periods, hits, left, right, length):
    """Prove a three-hole barrier even for repeated endpoint switches."""
    core = {47, 53, 79, 91, 97, 107, 109}
    index = {p: j for j, p in enumerate(periods)}
    domains = [{p: {rows[i][j] for i in group} for j, p in enumerate(periods)}
               for group in (left, right, left + right)]
    if any(domains[0][p] & domains[1][p] for p in core):
        raise RuntimeError("the seven required phases must differ")
    # A phase of 81 on 97 forces 97 to be at its final value. Then neither
    # endpoint can use 21 or 51 on 89. This is the only correlation we need.
    if (81 in domains[0][97] or domains[0][89] & {21, 51}
            or any(rows[i][index[97]] == 81 and rows[i][index[89]] in (21, 51)
                   for i in right)):
        raise RuntimeError("unexpected phases on periods 89 and 97")
    hist = Counter()
    singles = (97, 89, 95, 103)
    for triple in combinations(sorted(core), 3):
        allowed = {p: domains[int(p in triple) if p in core else 2][p] for p in periods}
        # Relax all but four passes by giving them every permitted phase
        # simultaneously. This can only decrease the number of holes.
        available = (1 << length) - 1
        for p in periods:
            if p not in singles:
                for a in allowed[p]:
                    available &= ~hits[index[p]][a]
        minimum = length
        for values in product(*(allowed[p] for p in singles)):
            if values[0] == 81 and values[1] in (21, 51):
                continue
            missing = available
            for p, a in zip(singles, values):
                missing &= ~hits[index[p]][a]
            minimum = min(minimum, missing.bit_count())
        hist[minimum] += 1
    if min(hist) < 3 or sum(hist.values()) != 35:
        raise RuntimeError("failed to certify the separating triples")
    print(f"Lower bounds on holes at the 35 separating triples: {dict(sorted(hist.items()))}")


def check_bridge(rows, periods, gaps, length, hard_pairs):
    """Check a single two-hole route template for the 598 covers at k=18."""
    index = {q: j for j, q in enumerate(periods)}
    left = [i for i, a in enumerate(rows) if a[index[97]] == 84]
    right = [i for i, a in enumerate(rows) if a[index[47]] in (11, 42)
             and not (a[index[97]] == 81 and a[index[89]] in (21, 51))]
    if (length, len(rows), len(left), len(right)) != (1417, 598, 48, 432):
        raise ValueError("the bridge certificate applies to the reference family at k=18")
    if hard_pairs != {(min(i, j), max(i, j)) for i in left for j in right}:
        raise RuntimeError("the predicted pairs do not match the direct search")

    hits = [[solver.hits(length, p, d, a) for a in range(p)]
            for p, d in zip(periods, gaps)]
    check_separator(rows, periods, hits, left, right, length)
    order = [89, 47, 79, 109, 97, 53, 91, 89, 43, 83, 101, 107, 95, 103]
    common = [(857,), (379, 645), (379, 889), (379, 889),
              (379, 407), (379, 407), (64, 407)]
    expected = [sum(1 << x for x in holes) for holes in common]
    lengths = Counter()
    for i in left:
        for j in right:
            row, target = bytearray(rows[i]), rows[j]
            moves = 0
            for step, q in enumerate(order):
                t = index[q]
                phase = 15 if step == 0 else target[t]
                moves += row[t] != phase
                row[t] = phase
                missing = (1 << length) - 1
                for table, a in zip(hits, row):
                    missing &= ~table[a]
                if missing.bit_count() > 2 or (step < len(expected) and missing != expected[step]):
                    raise RuntimeError(f"bridge failed for pair {i}, {j} at step {step + 1}")
            changes = sum(a != b for a, b in zip(rows[i], target))
            if row != target or moves != changes + 1:
                raise RuntimeError("invalid bridge endpoint or length")
            lengths[moves] += 1
    print(f"Two-hole paths with one extra move: {len(left)} x {len(right)} pairs, "
          f"lengths {dict(sorted(lengths.items()))}")


def direct_histogram(covers, start, periods, gaps, length, nodes, distance, bridge):
    rows = [start] + sorted(covers - {start})
    shortest = one_hole_distances(rows, nodes)
    if shortest[0] != [distance[row] for row in rows]:
        raise RuntimeError("distance check against the initial BFS failed")
    # Cells hit by a common tooth stay covered on every direct path.
    relevant = (1 << length) - 1
    masks = []
    for q, d, column in zip(periods, gaps, zip(*rows)):
        table = {a: solver.hits(length, q, d, a) for a in set(column)}
        guaranteed = relevant
        for mask in table.values():
            guaranteed &= mask
        relevant &= ~guaranteed
        masks.append(table)
    cells = [x for x in range(length) if relevant >> x & 1]
    compact = [{a: sum(1 << i for i, x in enumerate(cells) if value >> x & 1)
                for a, value in table.items()} for table in masks]
    packed = [tuple(table[a] for table, a in zip(compact, row) if len(table) > 1)
              for row in rows]
    pairs, initial, extra = Counter(), Counter(), Counter()
    hard_pairs = set()
    full = (1 << len(cells)) - 1
    for i, j in combinations(range(len(packed)), 2):
        h = direct_cost(packed[i], packed[j], full)
        pairs[h] += 1
        if bridge and h > 2:
            hard_pairs.add((i, j))
        changes = sum(a != b for a, b in zip(rows[i], rows[j]))
        detour = shortest[i][j] - changes
        if (shortest[i][j] != shortest[j][i] or detour < 0
                or (detour == 0) != (h <= 1)):
            raise RuntimeError("inconsistent path length and direct cost")
        extra[h, detour] += 1
        if i == 0:
            initial[h] += 1
    print(f"Minimum peak holes on direct paths from initial cover: {dict(sorted(initial.items()))}")
    print(f"Minimum peak holes over unordered pairs: {dict(sorted(pairs.items()))}")
    print(f"Maximum one-hole distance between full covers: {max(map(max, shortest))}")
    print(f"Pairs by (direct peak holes, extra moves with one hole): {dict(sorted(extra.items()))}")
    if bridge:
        check_bridge(rows, periods, gaps, length, hard_pairs)


def examine(k, length, phases, frozen, direct=False, bridge=False):
    periods, gaps = parameters(k)
    start = bytes(phases)
    distance, parent, nodes = walk(start, periods, gaps, length, frozen)
    covers = {row for row, hole in nodes.items() if hole is None}
    print(f"k={k}, L={length}, first {frozen} forks fixed")
    print(f"With at most one hole: {len(nodes)} reachable placements, "
          f"{len(covers)} full covers, maximum distance to a full cover "
          f"{max(distance[a] for a in covers)}")
    variables = [q for j, q in enumerate(periods) if any(a[j] != start[j] for a in covers)]
    print(f"Variable periods in reachable full covers: {variables}")
    result = check_overlap(nodes, length, periods, gaps)
    if result is None:
        print("No reachable placement covers a longer overlapping interval.")
    else:
        row, offset = result
        print("Longer overlapping cover found:")
        print(k, length + 1, *((a - offset) % p for a, p in zip(row, periods)))
    if len(covers) == 1:
        return
    if len(covers) > 2000:
        print("Skipping pairwise comparisons for more than 2000 covers.")
        return
    print("Connections between the reachable full covers, with no gaps allowed:")
    initial = graph(covers, start)
    if direct or bridge:
        direct_histogram(covers, start, periods, gaps, length, nodes, distance, bridge)
    outside = covers - initial
    if not outside:
        return
    end = min(outside, key=lambda a: (distance[a], a))
    path = [end]
    while path[-1] != start:
        path.append(parent[path[-1]])
    path.reverse()
    print("Shortest exit from the initial component allowing one hole")
    for step, (before, after) in enumerate(zip(path, path[1:]), 1):
        i, = [j for j, (x, y) in enumerate(zip(before, after)) if x != y]
        print(f"{step}. period {periods[i]}, "
              f"{before[i]} -> {after[i]}, hole {nodes[after]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forks", type=int, choices=range(13, 21))
    parser.add_argument("--fixed", type=int, default=0, help="number of fixed forks (default: none)")
    parser.add_argument("--records", type=Path, default=RECORDS)
    parser.add_argument("--direct", action="store_true",
                        help="also compare direct paths and shortest one-hole paths between covers")
    parser.add_argument("--bridge", action="store_true",
                        help="include --direct and verify the two-hole template for k=18")
    args = parser.parse_args()
    if args.bridge and (args.forks != 18 or args.fixed or args.records != RECORDS):
        parser.error("--bridge requires k=18 with the default records and no fixed forks")
    if not 0 <= args.fixed < args.forks:
        parser.error("fixed must be between 0 and k-1")
    records = read_records(args.records)
    if args.forks not in records:
        parser.error("no starting cover for this number of forks")
    examine(args.forks, *records[args.forks], args.fixed, args.direct, args.bridge)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(str(exc))
