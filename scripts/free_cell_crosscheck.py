"""Independently bound the loss in docs/free-cell.md using A = B - 1.

All probabilities use integer interval lengths. Interpolation is exact before
each grid update, and both moments of A are rounded upwards.
"""
from bisect import bisect_right
from math import isqrt, lcm

SCALE = 1 << 76
HEAD = 150_000
STOP = 1 << 23


def ceil_ratio(x, y):
    return -((-x) // y)


def primes():
    # Index i represents the odd number 2*i+1. STOP is even.
    composite = bytearray(STOP // 2)
    for p in range(3, isqrt(STOP) + 1, 2):
        if not composite[p // 2]:
            start = p*p // 2
            composite[start::p] = b"\x01" * len(composite[start::p])
    for i in range(3, len(composite)):
        if not composite[i]:
            yield 2*i + 1


def cap100(p):
    # The first prime in each new range from section 4.
    index = bisect_right((11, 17, 31, 61, 151, 503, 2003), p)
    return (161, 150, 149, 151, 155, 170, 181, 150)[index]


def grid():
    # G(s) = E[(A-s)+]. Shift the original grid by -1, so G(-1) = E[B].
    xs = [-1]
    while xs[-1] + 1 < HEAD:
        xs.append(xs[-1] + max(1, (xs[-1] + 1) // 25))
    return xs


def initial(s):
    # A = 1 + R5. Cap the exponent to increase the upper bound.
    if s <= 1:
        return ceil_ratio((5 - 3*s)*SCALE, 3)
    return ceil_ratio(25*SCALE, 6 * 5**min(s, 50))


def panel(xs, common, u, v):
    """Return j, k, w for v*common*G(u/v) <= v*common*G[j] + w*(G[k]-G[j])."""
    j = bisect_right(xs, u // v) - 1
    if j < 0 or u > v*xs[-1]:
        raise ArithmeticError("grid too short")
    if u == xs[j]*v:
        return j, j, 0
    w = (u - xs[j]*v) * (common // (xs[j+1] - xs[j]))
    return j, j+1, w


def intervals(p, c):
    """Partition U by both families of thresholds, in units of 1/den."""
    h = 2
    den = 100*p*p
    while den < 100 * 10**12:
        h += 1
        den *= p
    r_cuts = [c * p**j for j in range(h)]
    l_cuts = [2*x for x in r_cuts]
    cuts = sorted(r_cuts + l_cuts + [den])
    bins = []
    # U <= c/den is the omitted tail R >= h. Above it, the two
    # threshold counts are constant on each half-open interval (lo, hi].
    for lo, hi in zip(cuts, cuts[1:]):
        r = sum(x >= hi for x in r_cuts)
        b = sum(x >= hi for x in l_cuts) - r
        if b not in (0, 1) or r >= h or hi <= lo:
            raise ArithmeticError("inconsistent thresholds")
        bins.append((r, b, hi-lo))
    return h, den, bins


def advance(p, c, xs, common, panels, values):
    m = p-1
    h, den, bins = intervals(p, c)
    # On R >= h, G'(s) for s >= 0 uses A' <= (1+R) A + 1.
    # Given that event, E[R] = h + 1/m. values[1] bounds E[A].
    tail = c * (((h+1)*m + 1)*values[1] + SCALE*m)
    totals = [tail*common] * (len(xs)-1)
    for r, b, width in bins:
        # A' = (1+r) A + b. Interpolate G((s-b)/(1+r)).
        if (r, b) not in panels:
            panels[r, b] = [panel(xs, common, s-b, 1+r) for s in xs[1:]]
        scale = (1+r)*common
        weight = width*m
        for i, (j, k, w) in enumerate(panels[r, b]):
            totals[i] += weight * (scale*values[j] + w*(values[k] - values[j]))
    # At s = -1 the first moment gives a tighter bound than truncation.
    mean_b = ceil_ratio((100*m+c)*values[0], 100*m)
    divisor = den*m*common
    return [mean_b] + [ceil_ratio(x, divisor) for x in totals]


def main():
    xs = grid()
    common = lcm(*(b-a for a, b in zip(xs, xs[1:])))
    panels = {}
    values = [initial(s) for s in xs]
    mean = ceil_ratio(5*SCALE, 3)
    square = ceil_ratio(41*SCALE, 12)
    head = middle = count = 0

    for p in primes():
        count += 1
        c = cap100(p)
        m = p-1
        if p <= HEAD:
            if mean + SCALE != values[0]:
                raise ArithmeticError("mean and grid disagree")
            # Delta = c/(100*m) * G(m*(1-100/c) - 1).
            j, k, w = panel(xs, common, m*(c-100)-c, c)
            head += ceil_ratio(c*common*values[j] + w*(values[k]-values[j]),
                               100*m*common)
            values = advance(p, c, xs, common, panels, values)
        else:
            second_b = square + 2*mean + SCALE
            middle += ceil_ratio(9*second_b, 8*m*m)
        # Both moments refer to A. All three terms in the update are positive.
        square = ceil_ratio((100*m*m + c*(3*p-1))*square + 2*c*p*mean + c*m*SCALE,
                            100*m*m)
        mean = ceil_ratio((100*m+c)*mean + c*SCALE, 100*m)

    second_b = square + 2*mean + SCALE
    tail = ceil_ratio(45*second_b, 46*STOP)
    total = head + middle + tail
    print("Primes", count, "grid points", len(xs))
    print("Upper bounds in units of 1e-17")
    for name, value in (("Second moment of B", second_b), ("Head", head),
                        ("Middle", middle), ("Tail", tail), ("Loss", total)):
        print(name, ceil_ratio(value*10**17, SCALE))
    print("Loss <=", total, "/", SCALE)
    if total >= SCALE:
        raise SystemExit("Inconclusive")


if __name__ == "__main__":
    main()
