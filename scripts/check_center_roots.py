"""Audit two-center prefixes and three-center coordinates without using a GPU."""
from itertools import product
from math import gcd

from centers import ROOT, centers, check_run, nearby_pair, passes, three_centers
from check_two import hits, partitions


def audit(k, length, island, expected_count):
    specs = passes(k)
    periods = [p for p, _ in specs]
    fixed = [periods.index(q) for q in (5, 7, 25, 35, 49)]
    edges = (-1, length) if island else (-1,)
    allowed = [[a for a in range(p) if all((x-a) % p not in (0, 2*i) for x in edges)]
               for p, i in specs]
    masks = [{a: hits(length, p, 2*i, a) for a in choices}
             for (p, i), choices in zip(specs, allowed)]

    # Enumerate centers directly, independently of the phase table generator.
    def valid(t, q):
        return all((6*(x-t)) % q not in (1, q-1) for x in edges)

    options = [[t for t in range(q) if valid(t, q)] for q in (5, 7, 25, 35, 49)]
    expected = set()
    for a, b, u, v, w in product(*options):
        if (u-a) % 5 in (1, 2) and (u-v) % 5 == 0 and (v-b) % 7 and (v-w) % 7 == 0:
            expected.add(((a-1) % 5, (b-1) % 7, (u-4) % 25, (v-6) % 35, (w-8) % 49))

    full = (1 << length) - 1
    clear = [{(t-i) % q: sum(1 << x for x in range(length)
                              if (6*(x-t)) % q not in (1, q-1))
              for t in range(q)} for q, i in (specs[j] for j in fixed)]
    actual = set()
    for residue, domains, roots in partitions(length, periods, allowed, masks, fixed):
        for j, (q, i) in enumerate(specs):
            if j in fixed:
                continue
            free = {(t-i) % q for t in range(q)
                    if valid(t, q) and (q not in (55, 65) or t % 5 == residue)}
            if set(domains[j]) != free:
                raise ValueError(f"incorrect domain for {q}")
        for missing, row in roots:
            if row in actual or (row[3]+6) % 5 != residue:
                raise ValueError("duplicate or misclassified root")
            actual.add(row)
            remaining = full
            for choices, a in zip(clear, row):
                remaining &= choices[a]
            if missing != remaining:
                raise ValueError("invalid root mask")
    if len(expected) != expected_count or actual != expected:
        raise ValueError(f"root mismatch at k={k}, length={length}")
    print(f"k={k}, length={length}, island={island}: {len(actual)} roots verified")


def audit_optima(k):
    if k == 12:
        expected_length, q_change, alternatives, distance = 504, 71, (29, 53), 2426
        second = [4, 6, 8, 9, 11]
        last = {71: [124], 73: [208, 378, 451]}
    elif k == 14:
        expected_length, q_change, alternatives, distance = 668, 73, (20, 69), 37346
        second = [4, 6, 8, 9, 11, 13, 14]
        last = {83: [24, 218, 633], 85: [241, 298]}
    elif k == 15:
        expected_length, q_change, alternatives, distance = 759, 79, (33, 59), -27864
        second = [4, 6, 8, 9, 11, 13, 14, 15]
        last = {89: [26, 174, 204, 708], 91: [54, 539]}
    else:
        raise ValueError(f"no test for k={k}")
    rows = (ROOT / 'data' / 'two_centers.txt').read_text().splitlines()
    length, *phases = next(list(map(int, row.split()))[1:] for row in rows
                            if row.split()[0] == str(k))
    specs = passes(k)
    j = next(j for j, (q, _) in enumerate(specs) if q == q_change)
    if length != expected_length or phases[j] != alternatives[0]:
        raise ValueError("unexpected two-center example")
    for phase in alternatives:
        phases[j] = phase
        check_run(k, length, phases)
        groups = centers(phases)
        start, d = nearby_pair(groups)
        if d != distance or groups[1][2] != second:
            raise ValueError("unexpected center assignment")
        if k in (14, 15) and gcd(groups[0][1], groups[1][1]) != 85085:
            raise ValueError("unexpected modulus for the difference of the centers")
        for (q, i), a in zip(specs, phases):
            if ((d if i in second else 0)-start-i) % q != a:
                raise ValueError("incorrect translated phase")
        private = {q: [] for q, _ in specs}
        holes = []
        for x in range(-1, length+1):
            hit = []
            for q, i in specs:
                t = d if i in groups[1][2] else 0
                if 6*(start+x-t) % q in (1, q-1):
                    hit.append(q)
            if bool(hit) != (0 <= x < length):
                raise ValueError("incorrect translated interval")
            if len(hit) == 1:
                private[hit[0]].append(x)
            if hit and min(hit) >= 6*k-1:
                holes.append(x)
        if not all(private.values()) or holes != sorted(x for xs in last.values() for x in xs):
            raise ValueError("redundant pass or unexpected holes")
        if any(private[q] != xs for q, xs in last.items()):
            raise ValueError("unexpected contribution of the last fork")
        if k == 14 and private[73] != [604]:
            raise ValueError("unexpected contribution of period 73")
        if k == 15 and private[79] != [454, 533]:
            raise ValueError("unexpected contribution of period 79")
        print(f"a{q_change}={phase}, start={start}, all {2*k} passes indispensable")


if __name__ == "__main__":
    for split in (False, True):
        for k, (length, start, ts, _) in three_centers(split).items():
            assignment = ts if split else [ts[i-1] for _, i in passes(k)]
            for x in range(start-1, start+length+1):
                covered = any(6*(x-t) % q in (1, q-1) for (q, _), t in zip(passes(k), assignment))
                if covered != (start <= x < start+length):
                    raise ValueError(f"incorrect three-center example at k={k}, x={x}")
    print("Three-center coordinates verified for k=7..15 (both models)")
    audit(11, 417, False, 5040)
    audit(11, 463, True, 1040)
    audit(12, 551, True, 1572)
    audit(12, 505, False, 5040)
    audit(12, 504, True, 2412)
    audit_optima(12)
    audit_optima(14)
    audit_optima(15)
