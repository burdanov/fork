"""Exact removal test for whole forks, keeping the same two centers."""
import argparse
from array import array
from functools import lru_cache
from itertools import product
from math import gcd, isqrt


def partner(q):
    return q - 2 if q % 6 == 1 else q + 2


class Removal:
    def __init__(self, k=None):
        if k is None:
            self.factor = None
            return
        # Only odd numbers occur. Zero means prime for all queried q >= 5.
        limit = 6 * k + 1
        self.factor = f = array("I", [0]) * (limit // 2 + 1)
        for p in range(5, isqrt(limit) + 1, 2):
            if p % 3 and not f[p // 2]:
                for j in range(p*p // 2, len(f), p):
                    f[j] = p

    def divisor(self, q):
        if self.factor is None:
            # A single large step does not need a sieve of all smaller ones.
            return next((p for p in range(5, isqrt(q)+1, 2) if q % p == 0), 0)
        return self.factor[q // 2]

    @lru_cache(maxsize=16384)
    def divisors(self, n):
        """All divisors except 1 and n, with no duplication for powers."""
        m = n
        result = [1]
        while m > 1:
            p = self.divisor(m) or m
            size = len(result)
            power = 1
            while m % p == 0:
                m //= p
                power *= p
                for j in range(size):
                    result.append(result[j] * power)
        return tuple(sorted(result[1:-1]))

    def conflict(self, n):
        """Two paths forcing opposite colors on a fork, or None."""
        p = self.divisor(n)
        if not p or not self.divisor(n // p):
            return None  # Only primes can be proper nontrivial divisors.
        forced = {}
        queue = [(n, ())]
        seen = {n}
        for q, path in queue:
            for d in self.divisors(q):
                fork = (d + 1) // 6
                next_path = path + (d,)
                prev = forced.setdefault(fork, next_path)
                if (len(prev) ^ len(next_path)) & 1:
                    return prev, next_path
                # A composite d has an earlier divisor of its forced color.
                # Its partner must therefore be irreplaceable in that color.
                other = partner(d)
                if other not in seen and self.divisor(d) and self.divisor(other):
                    seen.add(other)
                    queue.append((other, next_path))
        return None

    def step(self, i):
        return bool(self.conflict(6*i-1) and self.conflict(6*i+1))


def check_path(n, paths):
    a, b = paths
    assert (len(a) + len(b)) % 2 and (a[-1]+1)//6 == (b[-1]+1)//6
    for path in paths:
        q = n
        for j, d in enumerate(path):
            assert 1 < d < q and q % d == 0
            if j < len(path)-1:
                assert any(d % p == 0 for p in range(2, isqrt(d)+1))
            q = partner(d)


def brute(n):
    """Enumerate both old and replacement colorings on the dependency closure."""
    def direct(q):
        return tuple(d for d in range(5, q) if q % d == 0)

    periods = [n]
    forks = set()
    for q in periods:
        for d in direct(q):
            i = (d+1)//6
            if i not in forks:
                forks.add(i)
                periods.extend((6*i-1, 6*i+1))

    labels = sorted(forks)
    positions = {i: j for j, i in enumerate(labels)}
    # One bit per (period, color). A divisor of that color supplies this bit.
    tests = [(positions[(q+1)//6], [positions[(d+1)//6] for d in direct(q)])
             for q in periods[1:]]
    target = [positions[(d+1)//6] for d in direct(n)]
    old_masks = set()
    replacements = set()
    for colors in product((0, 1), repeat=len(labels)):
        old = new = 0
        for j, (i, divs) in enumerate(tests):
            old |= 1 << (2*j + colors[i])
            for t in [i] + divs:
                new |= 1 << (2*j + colors[t])
        old_masks.add(old)
        if any(colors[t] == 0 for t in target):
            replacements.add(new)
    return all(any(old & new == old for new in replacements) for old in old_masks)


def audit():
    test = Removal(2200)
    for n in range(5, 1200, 2):
        if gcd(n, 6) == 1:
            assert bool(test.conflict(n)) == brute(n), n
    for n in [5885, 5887, 7973, 7975]:
        check_path(n, test.conflict(n))
        assert brute(n)
    assert next(i for i in range(2, 2201) if test.step(i)) == 981
    print("Both colorings checked on all periods below 1200 and four positive cases.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="compare with direct enumeration")
    parser.add_argument("--through", type=int, help="scan steps 2 through this index")
    parser.add_argument("--step", type=int, help="show certificates for one step")
    args = parser.parse_args()
    if not any((args.audit, args.through is not None, args.step is not None)):
        parser.error("select --through, --step or --audit")
    if any(v is not None and v < 2 for v in (args.through, args.step)):
        parser.error("step indices must be at least 2")
    if args.audit and not __debug__:
        parser.error("audit requires assertions (run Python without -O)")
    if args.audit:
        audit()
    if args.through:
        test = Removal(args.through)
        count = run = record = 0
        for i in range(2, args.through+1):
            if not test.step(i):
                run = 0
                continue
            count += 1
            run += 1
            if run > record:
                record = run
                print(f"Length {run}: {i-run+1}..{i}", flush=True)
        print(f"Removable steps through {args.through}: {count}")
    if args.step:
        test = Removal()
        for n in (6*args.step-1, 6*args.step+1):
            paths = test.conflict(n)
            if paths:
                check_path(n, paths)
            print(n, paths or "obstruction")


if __name__ == "__main__":
    main()
