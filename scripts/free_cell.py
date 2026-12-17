"""Check the infinite-series bound in docs/free-cell.md using only integers."""
from bisect import bisect_left
from math import isqrt

S = 10**17
HEAD = 150_000
STOP = 2**23


def cap(p):
    """100 times c_p. Only used for primes >= 7."""
    for end, c in ((7, 161), (13, 150), (29, 149), (59, 151),
                   (149, 155), (499, 170), (1999, 181)):
        if p <= end:
            return c
    return 150


def primes(limit):
    sieve = bytearray(b'\x01') * (limit + 1)
    for p in range(2, isqrt(limit) + 1):
        if sieve[p]:
            sieve[p*p::p] = bytes((limit - p*p) // p + 1)
    return (p for p in range(7, limit + 1, 2) if sieve[p])


def up(x, d):
    return (x + d - 1) // d


def grid(limit):
    xs = [0]
    while xs[-1] < limit:
        xs.append(xs[-1] + max(1, xs[-1] // 25))
    return xs


def chord(xs, x, d):
    """Coefficients bounding d * D(x/d) by interpolation at grid points."""
    if d <= 0 or not 0 <= x <= d * xs[-1]:
        raise ArithmeticError("Interpolation outside the grid")
    i = max(1, bisect_left(xs, up(x, d)))
    a, b = xs[i-1], xs[i]
    return i, x - d*a, d*b - x, b - a


def initial(t):
    # For p=5, B=2+R with P(R>=1)=1/2, P(R>=r)=10/(3*5**r) for r>=2.
    if t <= 2:
        return up((8 - 3*t)*S, 3)
    # At exponent 32 and beyond the bound rounds up to one unit.
    return up(25*S, 6 * 5**min(t-1, 32))


def depth(p):
    r = 2
    while p**r < 10**12:
        r += 1
    return r


def head_bound(ps):
    """Upper bounds on D(t)=E[max(B-t,0)] at integer grid points."""
    xs = grid(HEAD)
    vals = [initial(t) for t in xs]
    # At t=0 we use the exact mean recurrence, rounded upwards.
    pure = [None]
    full = [None]
    for r in range(1, depth(7) + 1):
        pure.append([chord(xs, t + r - 2, r) for t in xs[1:]])
        full.append([chord(xs, t + r, r + 1) for t in xs[1:]])

    loss = 0
    for p in ps:
        if p > HEAD:
            break
        c = cap(p)
        # c * D((p-1)(c-100)/c) / (100(p-1)).
        i, a, b, d = chord(xs, (p-1)*(c-100), c)
        loss += up(a*vals[i] + b*vals[i-1], 100*(p-1)*d)
        # The next step uses the full distribution of exponents below R.
        # All outcomes passing R mixed thresholds are bounded by their mean.
        R = depth(p)
        den = 100 * p**R
        base = (100*p - 2*c) * p**(R-1)
        tail = up(c*((R+1)*(p-1) + 1)*vals[0], p-1)
        # Numerators share the denominator den. The first entry is t=1.
        new = [base*v + tail for v in vals[1:]]
        power = p**(R-1)
        for r in range(1, R + 1):
            weight = c*power
            for j, (i, a, b, d) in enumerate(pure[r]):
                new[j] += weight * ((a*vals[i] + b*vals[i-1] + d-1)//d)
            if r == R:
                break
            power //= p
            weight = c*(p-2)*power
            for j, (i, a, b, d) in enumerate(full[r]):
                new[j] += weight * ((a*vals[i] + b*vals[i-1] + d-1)//d)
        avg = vals[0] + up(c*vals[0], 100*(p-1))
        vals = [avg] + [up(x, den) for x in new]
    return loss


def moment_bound(ps):
    # E[B] from below and E[B^2] from above.
    first, second = 8*S//3, up(31*S, 4)
    loss = 0
    for p in ps:
        c = cap(p)
        m = p-1
        if p > HEAD:
            loss += up(c*c*second, 400*(c-100)*m*m)
        inc = (3*p-1)*second - 2*p*first + 2*m*S
        second += up(c*inc, 100*m*m)
        first += c*first // (100*m)
    # Beyond 2^23, use the dyadic bound from the proof.
    tail = up(9*second*5*2*6, 8*3*23*STOP)
    return loss, tail, second


def main():
    ps = list(primes(STOP))
    h = head_bound(ps)
    print("Head", h, flush=True)
    mid, last, second = moment_bound(ps)
    print("Second moment", second, "primes", len(ps))
    print("Middle", mid, "tail", last)
    print("loss <=", h + mid + last, "/", S)
    if h + mid + last >= S:
        raise SystemExit("Inconclusive")
    print("For every finite k and all phases, an integer remains uncovered.")


if __name__ == "__main__":
    main()
