"""Generate sufficient distributions of whole forks for W2 (k<=41) and W3 (k<=18)."""
import argparse
from itertools import product
from math import gcd

from centers import passes, prime


def patterns(k, r):
    """Yield the color of each fork, indexing centers and forks from zero."""
    if r not in (2, 3) or k < 1 or k > (41 if r == 2 else 18):
        raise ValueError("supported ranges are W2(1..41), W3(1..18)")
    mixed = {i: q for q, i in passes(k) if not prime(q)}
    colors = [int(i in mixed) for i in range(1, k+1)]
    if r == 2:
        # The first external multiples of 23, 37 and 47 are 115, 185 and 235.
        movable = [i-1 for i, first in ((4, 19), (6, 31), (8, 39)) if first <= k]
        for bits in product(range(2), repeat=len(movable)):
            for j, b in zip(movable, bits):
                colors[j] = b
            yield tuple(colors)
    elif k < 6:
        yield tuple(colors)
    else:
        # Use B for 35. Each nonempty side must also use C at least once.
        sides = [[i-1 for i, q in mixed.items() if q != 35 and q % p == 0] for p in (5, 7)]
        for left, right in product(*(range(1 if side else 0, 1 << len(side)) for side in sides)):
            for side, mask in zip(sides, (left, right)):
                for j, index in enumerate(side):
                    colors[index] = 1 + ((mask >> j) & 1)
            yield tuple(colors)


def groups(colors):
    return [[q for q, i in passes(len(colors)) if colors[i-1] == c] for c in sorted(set(colors))]


def audit_two():
    # For each of the 8 choices in the unreduced family, compute every
    # period that can contribute independently. Replacing a period by a
    # divisor with the same common CRT coordinate preserves its hits.
    for k in range(1, 42):
        specs = passes(k)
        divs = {q: {i for d, i in specs if d < q and q % d == 0} for q, _ in specs}
        movable = {4, 6, 8}
        external = {115, 125, 161, 175, 185, 235, 245}
        assert {q for q in divs if divs[q] & movable} == {q for q in external if q <= 6*k+1}
        for q, i in specs:
            if divs[q] & movable:
                assert 1 in divs[q]
            for j in divs[q]:
                assert j in movable or (prime(6*j-1) and prime(6*j+1))

        def enabled(colors):
            return {q for q, i in specs if divs[q] and
                    all(colors[i-1] != colors[j-1] for j in divs[q])}
        base = [1] * k
        for i in range(1, k+1):
            if prime(6*i-1) and prime(6*i+1):
                base[i-1] = 0
        out = list(patterns(k, 2))
        assert len(set(out)) == len(out) == 1 << sum(k >= b for b in (19, 31, 39))
        sets = [enabled(row) for row in out]
        for bits in product(range(2), repeat=3):
            for i, b in zip((4, 6, 8), bits):
                if i <= k:
                    base[i-1] = b
            old = enabled(base)
            assert any(all(any(q % d == 0 for d in new) for q in old) for new in sets)
        # Disjoint binary certificates for the lower bound.
        for row in out:
            for i, q, j, t in ((4, 25, 19, 115), (6, 35, 31, 185), (8, 49, 39, 235)):
                if j <= k:
                    assert (q if row[i-1] else t) in enabled(row)
    print("W2: k=1..18, 19..30, 31..38, 39..41 -> 1, 2, 4, 8 patterns")


def audit_three():
    for k in range(1, 19):
        mixed = [(q, i) for q, i in passes(k) if not prime(q)]
        assert all(gcd(q, 35) > 1 and prime(12*i-q) and 5*(12*i-q) > 6*k+1 for q, i in mixed)
        out = set(patterns(k, 3))
        # Every B/C assignment, up to swapping B and C, is represented by
        # a pattern requiring the same or fewer pairwise CRT equalities.
        for bits in product((1, 2), repeat=len(mixed)):
            raw = [0]*k
            for (q, i), bit in zip(mixed, bits):
                raw[i-1] = bit
            fixed = raw[:]
            if mixed and raw[5 if k >= 6 else 3] == 2:
                fixed = [3-c if c else 0 for c in fixed]
            if k >= 6:
                for p, index in ((5, 3), (7, 7)):
                    if k > index and not any(q % p == 0 and fixed[i-1] == 2 for q, i in mixed):
                        fixed[index] = 2
            assert tuple(fixed) in out
            assert all(fixed[i-1] != fixed[j-1] or gcd(q, d) == 1 or raw[i-1] == raw[j-1]
                       for q, i in mixed for d, j in mixed)
        # With centers 0,+1,-1 every composite tooth is visible. Its
        # residue modulo 5 or 7 recovers the pattern from the forced phases.
        for row in out:
            for q, i in mixed:
                t = (0, 1, -1)[row[i-1]]
                assert all(6*t % p not in (0, 2, p-2) for p, _ in passes(k) if p < q and q % p == 0)
    assert [len(list(patterns(k, 3))) for k in range(13, 19)] == [21, 45, 105, 217, 217, 217]
    print("W3: k=13, 14, 15, 16..18 -> 21, 45, 105, 217 patterns")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("k", nargs="?", type=int)
    parser.add_argument("r", nargs="?", type=int, choices=(2, 3))
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.audit:
        if not __debug__:
            raise SystemExit("Run without -O to enable all checks.")
        audit_two()
        audit_three()
    if args.k is not None and args.r is not None:
        for i, row in enumerate(patterns(args.k, args.r), 1):
            print(i, " | ".join(" ".join(map(str, g)) for g in groups(row)))
    elif not args.audit or args.k is not None or args.r is not None:
        parser.error("specify k and r together, or use --audit")


if __name__ == "__main__":
    main()
