"""Rational check of the exponent for M(k) - C(k) in docs/center-gain.md."""
from fractions import Fraction
from itertools import product
from math import gcd, prod, isqrt

BLOCKS = (1225, 11, 13, 17, 19, 23, 29, 31)
Q = prod(BLOCKS)
SMALL = (5, 7) + BLOCKS[1:]
BASE = {5: 0, 7: 0, 25: 2, 35: 2, 49: 2, 175: 12, 245: 12, 1225: 17}
BASE.update({p: 0 for p in BLOCKS[1:]})


def live(d, x, starts):
    return all((x-a) % s not in (0, 1) for s, a in starts.items() if d % s == 0)


def options(b):
    for d in range(1, b+1):
        if b % d:
            continue
        weight = sum(gcd(j, b//d) == 1 for j in range(b//d))
        counts = []
        if d > 1:
            cells = {x for x in range(d) if live(d, x, BASE)}
            assert 0 < len(cells) < d
            while cells:
                counts.append(len(cells))
                cells = {x for x in cells if (x+1) % d in cells}
        yield d, weight, counts


def base_bound():
    w, edges = {}, {}
    total_weight = 0
    beta = Fraction()
    for row in product(*(options(b) for b in BLOCKS)):
        d = prod(t[0] for t in row)
        count = prod(t[1] for t in row)
        total_weight += count
        w[d] = Fraction(count*d, 3*Q)
        if d == 1:
            beta += 2*w[d]
        else:
            columns = zip(*(ns for m, _, ns in row if m > 1))
            edges[d] = sum((-1)**i * prod(col) for i, col in enumerate(columns))
            assert edges[d] > 0
            beta += w[d] / edges[d]
    assert total_weight == Q and len(w) == 1152
    return beta, w, edges


def improved_bound():
    beta, w, edges = base_bound()
    starts = BASE.copy()
    # Additional fixed pq pairs are used only for the term d=pq.
    for p, q in product(SMALL, repeat=2):
        if p >= q or p*q == 35:
            continue
        d = p*q
        starts[d] = 2
        cells = {x for x in range(d) if live(d, x, starts)}
        new = 0
        while cells:
            a = min(cells)
            cells.difference_update((a, a+1))
            new += 1
        assert new == edges[d]-1 and new > 0
        beta += w[d] * (Fraction(1, new) - Fraction(1, edges[d]))
        edges[d] = new

    # For 5 and the primes >=11 duplicate a uniformly chosen odd cell.
    slack = {}
    for p in (5,) + BLOCKS[1:]:
        e = edges[p]
        assert e == (p-1)//2
        slack[p] = w[p] / (e*(e-1))

    # Couple the bounds at 7 and 35. At x=3 mod 5 we may charge w[5]/3.
    assert w[5] == w[7] == w[35]
    pairs = [Fraction(i, 10) for i in [0, 0, 2, 3, 1, 4, 0]]
    assert sum(pairs) == 1
    cover = [pairs[i] + pairs[i-1] for i in range(7)]
    goal = Fraction(8, 15)
    weights = [goal-cover[x % 7] if live(35, x, starts) and x % 5 in (2, 4)
               else 0 for x in range(35)]
    assert min(weights) >= 0 and sum(weights) == 1
    for x in range(35):
        if live(35, x, starts):
            extra = Fraction(1, 3) if x % 5 == 3 else 0
            assert cover[x % 7] + weights[x] + weights[x-1] + extra >= goal
    slack[5] -= w[5]/3
    beta += w[5] * (goal - Fraction(1, edges[7]) - Fraction(1, edges[35]))

    # Redirect a fraction of the probability at 5p to even-even cells.
    for p in BLOCKS[1:]:
        d = 5*p
        h = sum(live(d, x, starts) and x % 5 in (2, 4) and (x % p) % 2 == 0
                for x in range(d))
        assert h == p-2 and h < edges[d]
        r = slack[p]
        assert 0 < r*h/w[d] <= 1
        slack[5] -= r
        beta += r * (1 - Fraction(h, edges[d]))
    assert slack[5] >= 0

    # Exclude the redundant start 0 modulo each additional prime.
    # For single-prime d also remove lifts already covered by d*p.
    mean_lift = mean_restricted = Fraction(1)
    for p in range(37, 998):
        if all(p % j for j in range(2, isqrt(p)+1)):
            mean_lift *= 1 + Fraction(1, p*(p-1))
            mean_restricted *= 1 - Fraction(1, p*(p-1)**2)
    bonus = sum(w[d] / edges[d]**2 for d in SMALL if d != 7)
    bonus += w[7] * Fraction(2, 25)
    return beta*mean_lift + bonus*(mean_lift - mean_restricted)


def several_centers_bound():
    """Only prime teeth are prescribed in docs/several-centers-gain.md."""
    q = prod(SMALL)
    weights = {}
    beta = Fraction()
    for bits in product((False, True), repeat=len(SMALL)):
        factors = [p for p, bit in zip(SMALL, bits) if bit]
        d = prod(factors)
        weight = prod(p-1 for p in SMALL if p not in factors)
        weights[d] = Fraction(d * weight, 3*q)
        if not factors:
            beta += 2 * weights[d]
            continue
        # A run of j unblocked cells has p-j-1 possible starts modulo p.
        edges = sum((-1)**(j-1) * prod(p-j-1 for p in factors)
                    for j in range(1, min(factors)-1))
        assert edges > 0
        if len(factors) == 1:
            assert edges == (d-1)//2
        if len(factors) == 2 and 5 in factors:
            assert edges == 2*(d//5)-4
        beta += weights[d] / edges
    assert sum(w/d for d, w in weights.items()) == Fraction(1, 3)
    slack = weights[5] / 2
    for p in SMALL[1:]:
        h, edges, e = p-1, 2*p-4, (p-1)//2
        transfer = min(weights[p] / (e*(e-1)), weights[5*p] / h)
        slack -= transfer
        beta += transfer * (1 - Fraction(h, edges))
    assert slack >= 0
    for p in range(37, 998):
        if all(p % j for j in range(2, isqrt(p)+1)):
            beta *= 1 + Fraction(1, p*(p-1))
    return beta


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable all consistency checks.")
    exponent = 1 + improved_bound()
    assert exponent > Fraction(17_922_142, 10_000_000)
    print("floor(10^13 * (1 + beta)) =", exponent * 10**13 // 1)
    multiple = 1 + several_centers_bound()
    assert multiple * 10**15 // 1 == 1777957941007066
    print("Several centers: floor(10^15 * (1 + beta)) =", multiple * 10**15 // 1)
