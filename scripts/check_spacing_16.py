"""Audit or reproduce the 16-fork fixed-distance calculations in docs/two-centers-16.md."""
import argparse
from itertools import product
from math import gcd, lcm
from pathlib import Path

from centers import ROOT, balanced, check_run, combine, passes, prime
from check_center_spacing import SpacingSearch


K, D, LENGTH = 16, 444126, 855
SPECS = passes(K)
PERIOD = lcm(*(q for q, _ in SPECS))
MODULUS = 5*7*11*13*17*19
PREVIOUS = MODULUS//19


def read_examples():
    rows = []
    for name in ("two_center_bounds.txt", "two_center_variants.txt"):
        for line in (ROOT/"data"/name).read_text().splitlines():
            k, length, *phases = map(int, line.split())
            if (k, length) == (K, LENGTH):
                check_run(k, length, phases)
                rows.append(phases)
    if len(rows) != 2 or [j for j in range(32) if rows[0][j] != rows[1][j]] != [29]:
        raise ValueError("expected the two 855-cell examples differing at period 91")
    return rows


def split_cases():
    # A and B have different assignments for 5 and 7. The useful multiples
    # of 11 must come from 55 or 77 exclusively, and likewise for 13.
    for u, v in product((1, -1), repeat=2):
        residue = (0, 1)
        for p, sign in zip((5, 7, 11, 13, 17, 19), (1, -1, u, v, 1, 1)):
            residue = combine(residue, (D*sign % p, p))
        yield balanced(*residue)


def extensions(distance):
    for j in range(19):
        yield balanced(distance + PREVIOUS*j, MODULUS)


def audit():
    if not __debug__:
        raise SystemExit("Run without -O to enable all checks.")
    original, alternate = read_examples()
    start = SpacingSearch(K, D).start(original)
    assert [original[29], alternate[29]] == [72, 26]
    assert start == -6712495965959252528888625074174677367
    private = {q: [] for q, _ in SPECS}
    for x in range(LENGTH):
        hit = [q for (q, i), a in zip(SPECS, original) if (x-a) % q in (0, 2*i)]
        if len(hit) == 1:
            private[hit[0]].append(x)
    assert [q for q, xs in private.items() if not xs] == [91]
    assert private[95] == [132, 227] and private[97] == [15, 209, 274, 500, 694, 759]
    # Enumerate both vectors in the orientation with fork 1 at 0. For a
    # proposed allocation the common start exists iff all CRT edges agree.
    seen = set()
    for row in (original, alternate):
        opts = [((a+i) % q, q, i-1) for (q, i), a in zip(SPECS, row)]
        edges = [(i, j, a-b, gcd(p, q)) for a, p, i in opts for b, q, j in opts
                 if i < j and gcd(p, q) > 1]
        valid = []
        for tail in product((0, D), repeat=K-1):
            t = (0, *tail)
            if any((t[i]-t[j]-diff) % g for i, j, diff, g in edges):
                continue
            s = (0, 1)
            for a, p, i in opts:
                s = combine(s, ((t[i]-a) % p, p))
            assert s[1] == PERIOD
            valid.append(t)
            assert all(t[i-1] == 0 for i in (1, 2, 3))
            assert all(t[i-1] == D for i in (4, 6, 8, 9, 11, 13, 14, 16))
            assert t[14] == (D if row == original else 0)
            for x in range(-1, LENGTH+1):
                hit = any(6*(s[0]+x-t[i-1]) % q in (1, q-1) for q, i in SPECS)
                assert hit == (0 <= x < LENGTH)
            seen.add(s[0])
            seen.add((D-s[0]+1-LENGTH) % PERIOD)
        assert len(valid) == 16
    assert len(seen) == 64
    independent = [p for p, _ in SPECS if prime(p) and p > 19]
    assert len(independent) == 17 and all(D % p for p in independent)
    assert len(set(extensions(D))) == len(set(extensions(-27864))) == 19
    assert list(split_cases()) == [213181, -284239, 801041, 303621]
    print(f"Two phase vectors, 64 directed starts for whole forks, period {PERIOD}.")
    print("Opposite assignments for 5 and 7 reduce to distances", *split_cases())


def verify(distance, folder, split=False, nvrtc=None):
    """Check all longer intervals first, then enumerate exact 855 runs."""
    solver = SpacingSearch(K, distance)
    limit = LENGTH if split else LENGTH+1
    def search(n, results=None):
        suffix = 'enumerate' if results is not None else 'upper'
        target = folder/f'{distance}-{n}-{suffix}.json'
        return solver.search(n, 16384, 5, nvrtc, target, results)

    print(f"Testing distance {distance}, upper test {limit}", flush=True)
    row = search(limit)
    if row is not None:
        raise RuntimeError(f"cover of length >= {limit}: {row}")
    if not split:
        solutions = []
        search(LENGTH, solutions)
        expected = [read_examples()[0]] if distance == D else []
        if solutions != expected:
            raise RuntimeError(f"unexpected covers at {distance}: {solutions}")
    print(f"Verified distance {distance}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", choices=["record", "split", "extensions", "all"])
    parser.add_argument("--folder", type=Path, default=ROOT/"checkpoints"/"spacing16")
    parser.add_argument("--nvrtc")
    args = parser.parse_args()
    audit()
    if not args.gpu:
        return
    args.folder.mkdir(exist_ok=True, parents=True)
    if args.gpu in ("record", "all"):
        verify(D, args.folder, nvrtc=args.nvrtc)
    if args.gpu in ("split", "all"):
        for d in split_cases():
            verify(d, args.folder, split=True, nvrtc=args.nvrtc)
    if args.gpu in ("extensions", "all"):
        for base in (D, -27864):
            for d in extensions(base):
                if d != D:
                    verify(d, args.folder, nvrtc=args.nvrtc)


if __name__ == "__main__":
    main()
