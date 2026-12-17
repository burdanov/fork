"""Exact two-center densities. No CUDA or external packages required."""
import argparse
from fractions import Fraction
from itertools import product
from math import gcd, isqrt, prod

from centers import ROOT, passes, prime, two_centers


def split_free(k):
    """Minimum density of uncovered cells with separate assignments."""
    n = 6*k+1
    ps = [q for q, _ in passes(k) if prime(q)]
    small = [p for p in ps if p <= isqrt(n)]
    large = [p for p in ps if p > isqrt(n)]
    den = prod(p*p for p in small) * prod(large)
    # None stands for an absent sign among the small primes.
    num = 0
    for u, v in product([None]+small, repeat=2):
        if u == v and u is not None:
            continue
        term = prod((p-1 if p in (u,v) else p*(p-4)) for p in small)
        for r in large:
            term *= r-2-sum(p is not None and r*p <= n for p in (u,v))
        num += term
    return Fraction(num, den)


def direct_free(k, phases):
    """Independent CRT count for arbitrary phases up to 20 forks."""
    if not 1 <= k <= 20 or len(phases) != 2*k:
        raise ValueError("the direct count is for k=1..20")
    # Condition on x modulo 25*49, even when some factors are absent.
    # Up through 121 the remaining factors of each period are prime powers.
    base = 25*49
    lifts = {}
    factors = []
    for (q, i), a in zip(passes(k), phases):
        if not 0 <= a < q:
            raise ValueError("invalid phase")
        m = gcd(q, base)
        t = q//m
        p = None if t==1 else next(j for j in range(2,t+1) if t%j==0)
        if p is not None:
            if t not in (p, p*p):
                raise ValueError("unsupported period")
            lifts[p] = max(lifts.get(p,1),t)
        factors.append((m, p, t, (a, (a+2*i)%q)))
    count = 0
    for x in range(base):
        forbidden = {p:set() for p in lifts}
        hit = False
        for m,p,t,residues in factors:
            for b in residues:
                if x%m != b%m:
                    continue
                if p is None:
                    hit = True
                    break
                forbidden[p].update(range(b%t, lifts[p], t))
            if hit:
                break
        if not hit:
            count += prod(mod-len(forbidden[p]) for p,mod in lifts.items())
    return Fraction(count, base*prod(lifts.values()))


def canonical(k, omit=None):
    """Prime center 0 and composite center 1. An omitted period is redundant."""
    return [(int(not prime(q) and q!=omit)-i)%q for q,i in passes(k)]


def examples():
    whole, _, separate = two_centers()
    for k in range(1,21):
        f = split_free(k)
        assert f == direct_free(k,canonical(k))
        if k <= 18:
            w = f
        else:
            lost = {q: direct_free(k,canonical(k,q)) for q in (25,115)}
            w = min(lost.values())
            assert f < w == lost[115] < lost[25]
            assert direct_free(k,separate[k][1]) >= f
        actual = direct_free(k,whole[k][1])
        assert actual >= w
        if k <= 18:
            assert actual == w
        print(f"{k:2}  {float(1-f):.9%}  {float(1-w):.9%}  {float(1-actual):.9%}")
    for line in (ROOT/"data/two_center_variants.txt").read_text().splitlines():
        k, length, *phases = map(int,line.split())
        v = direct_free(k,phases)
        if k==16:
            assert length == 855 and phases[29] == 26 and v > split_free(k)
            assert v/split_free(k) == Fraction(7760325,7562661)
            print(f"k=16 a91=26: {float(1-v):.9%} covered")
        else:
            assert v == split_free(k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("k", type=int, nargs="?")
    args = parser.parse_args()
    if args.k is not None:
        if args.k < 1:
            parser.error("k must be positive")
        f = split_free(args.k)
        print(f"Maximum covered fraction, split: {1-f} = {float(1-f):.12%}")
        return
    if not __debug__:
        raise SystemExit("run without -O for verification")
    print(" k  split maximum  whole maximum  whole example")
    examples()


if __name__ == "__main__":
    main()
