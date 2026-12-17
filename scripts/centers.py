"""Recover the fewest centers realizing the given fork phases, using exact graph coloring."""
import argparse
import ast
import json
from itertools import permutations, product
from math import gcd, isqrt, lcm
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def passes(k):
    return [(6*i + sign, i) for i in range(1, k+1) for sign in (-1, 1)]


def prime(q):
    return all(q % p for p in range(2, isqrt(q)+1))


def combine(first, second):
    """General CRT for a pair of congruences (residue, modulus)."""
    a, n = first
    b, m = second
    g = gcd(n, m)
    if (b-a) % g:
        raise ValueError(f"incompatible centers {a} mod {n}, {b} mod {m}")
    t = ((b-a)//g * pow(n//g, -1, m//g)) % (m//g)
    return (a + t*n) % (n*(m//g)), n*(m//g)


def minimum_partition(congruences):
    """Return a minimum partition into CRT-compatible sets."""
    neighbors = [set() for _ in congruences]
    for j, (a, n) in enumerate(congruences):
        for i in range(j):
            b, m = congruences[i]
            if (a-b) % gcd(n, m):
                neighbors[i].add(j)
                neighbors[j].add(i)

    colors = [-1]*len(neighbors)

    def visit(limit, used):
        best = None
        for v, adj in enumerate(neighbors):
            if colors[v] >= 0:
                continue
            banned = {colors[w] for w in adj if colors[w] >= 0}
            if len(banned) == limit:
                return False
            rank = (len(banned), len(adj), -v)
            if best is None or rank > best[0]:
                best = (rank, v, banned)
        if best is None:
            return True
        _, v, banned = best
        # Unused colors are interchangeable, so try only the first of them.
        for color in range(min(limit, used+1)):
            if color not in banned:
                colors[v] = color
                if visit(limit, max(used, color+1)):
                    return True
                colors[v] = -1
        return False

    for r in range(1, len(neighbors)+1):
        if visit(r, 0):
            return [[i for i, c in enumerate(colors) if c == j] for j in range(r)]
    raise RuntimeError("no coloring")


def centers(phases, split=False):
    if not phases or len(phases) % 2:
        raise ValueError("two phases per fork required")
    specs = passes(len(phases)//2)
    if any(not 0 <= a < q for a, (q, _) in zip(phases, specs)):
        raise ValueError("phase out of range")
    parts = [((a+i) % q, q) for a, (q, i) in zip(phases, specs)]
    if not split:
        parts = [combine(parts[j], parts[j+1]) for j in range(0, len(parts), 2)]
    result = []
    for group in minimum_partition(parts):
        joint = (0, 1)
        for j in group:
            joint = combine(joint, parts[j])
        t, period = joint
        if t > period//2:
            t -= period
        indices = group if split else [j for i in group for j in (2*i, 2*i+1)]
        for j in indices:
            q, i = specs[j]
            if (t-i) % q != phases[j]:
                raise RuntimeError("reconstruction failed")
        result.append((t, period, [specs[j][0] for j in group] if split else [j+1 for j in group]))
    return result


def examples():
    # Read the literal witness table without executing any notebook cells.
    book = json.loads((ROOT/'notebooks/fork_exploration.ipynb').read_text(encoding='utf-8'))
    cell = next(c for c in book['cells'] if c['id'] == 'check-cells')
    tree = ast.parse(''.join(cell['source']))
    node = next(n for n in tree.body if isinstance(n, ast.Assign)
                and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'examples')
    rows = ast.literal_eval(node.value)
    for line in (ROOT/'data/lower_bounds.txt').read_text().splitlines():
        k, length, *phases = map(int, line.split())
        rows[k] = length, phases
    return rows


def check_run(k, length, phases):
    if len(phases) != 2*k:
        raise ValueError("wrong number of phases")
    specs = passes(k)
    def hit(x):
        return any((x-a) % q in (0, 2*i) for (q, i), a in zip(specs, phases))
    if length <= 0 or hit(-1) or hit(length) or not all(hit(x) for x in range(length)):
        raise ValueError(f"invalid run for k={k}")


def compact(length, phases, split=False):
    """Minimize centers among changes retaining every pass's private cells."""
    specs = passes(len(phases)//2)

    def hits(q, i, a):
        return sum(1 << x for r in (a, (a+2*i) % q) for x in range(r, length, q))

    full = (1 << length) - 1
    original = [hits(q, i, a) for (q, i), a in zip(specs, phases)]
    options = []
    for j, (q, i) in enumerate(specs):
        private = full
        for h, mask in enumerate(original):
            if h != j:
                private &= ~mask
        # A single private cell already leaves at most two choices.
        if private:
            x = (private & -private).bit_length() - 1
            choices = (x % q, (x-2*i) % q)
        else:
            choices = range(q)
        valid = []
        for a in choices:
            if any((y-a) % q in (0, 2*i) for y in (-1, length)):
                continue
            mask = hits(q, i, a)
            if not (private & ~mask):
                valid.append((a, mask))
        options.append(valid)

    best = phases
    score = (len(centers(best, split)), 0)
    for combination in product(*options):
        missing = full
        for _, mask in combination:
            missing &= ~mask
        if missing:
            continue
        row = [a for a, _ in combination]
        candidate = (len(centers(row, split)), sum(a != b for a, b in zip(row, phases)))
        if candidate < score:
            best, score = row, candidate
    check_run(len(phases)//2, length, best)
    return best


def two_centers():
    """Validate both tables and keep lower bounds distinct from exact maxima."""
    pairs, bounds = {}, set()
    for filename in ('two_centers.txt', 'two_center_bounds.txt'):
        for line in (ROOT / 'data' / filename).read_text().splitlines():
            k, length, *phases = map(int, line.split())
            if k in pairs or len(centers(phases)) > 2:
                raise ValueError(f"invalid two-center entry for k={k}")
            check_run(k, length, phases)
            pairs[k] = length, phases
            if filename == 'two_center_bounds.txt':
                bounds.add(k)
    if set(pairs) != set(range(1, 21)):
        raise ValueError("expected two-center examples for k=1..20")
    separate = {}
    for line in (ROOT / 'data' / 'two_center_split_bounds.txt').read_text().splitlines():
        k, length, *phases = map(int, line.split())
        check_run(k, length, phases)
        if k in separate or k not in bounds or length < pairs[k][0] or len(centers(phases, True)) > 2:
            raise ValueError(f"invalid split two-center entry for k={k}")
        separate[k] = length, phases
    if set(separate) != {19, 20}:
        raise ValueError("expected separate bounds for k=19,20")
    return pairs, bounds, separate


def three_exact(k, length, split):
    """A three-center witness is optimal when it reaches the proven free maximum."""
    return k <= 12 or (split and k == 13 and length == 674)


def three_centers(split=False):
    """Check small absolute centers and translate each run to start at zero."""
    records = examples()
    rows = {}
    for line in (ROOT / 'data' / 'three_centers.txt').read_text().splitlines():
        k, length, start, *ts = map(int, line.split())
        if k in rows or (k <= 12 and length != records[k][0]) or len(ts) != k or len(set(ts)) != 3:
            raise ValueError(f"invalid three-center record for k={k}")
        phases = [(ts[i-1] - start - i) % q for q, i in passes(k)]
        check_run(k, length, phases)
        if len(centers(phases, True)) != 3:
            raise ValueError(f"unexpected number of centers for k={k}")
        rows[k] = length, start, [ts[i-1] for q, i in passes(k)] if split else ts, phases
    if split:
        separate = set()
        for line in (ROOT / 'data' / 'three_center_split_bounds.txt').read_text().splitlines():
            k, length, start, *ts = map(int, line.split())
            if (k in separate or k not in rows or k <= 12 or length < rows[k][0]
                    or len(ts) != 2*k or len(set(ts)) != 3):
                raise ValueError(f"invalid split three-center record for k={k}")
            separate.add(k)
            phases = [(t - start - i) % q for t, (q, i) in zip(ts, passes(k))]
            check_run(k, length, phases)
            if len(centers(phases, True)) != 3 or len(centers(phases)) != 4:
                raise ValueError(f"unexpected center counts for k={k}")
            rows[k] = length, start, ts, phases
    if set(rows) != set(range(7, 16)):
        raise ValueError("expected three-center examples for k=7..15")
    return rows


def common(k, prime_phases):
    specs = [(p, i) for p, i in passes(k) if prime(p)]
    if len(prime_phases) != len(specs):
        raise ValueError("one phase per prime required")
    joint = (0, 1)
    for (p, i), a in zip(specs, prime_phases):
        if not 0 <= a < p:
            raise ValueError("invalid prime phase")
        joint = combine(joint, ((a+i) % p, p))
    t, period = joint
    if t > period//2:
        t -= period
    return t, period, [(t-i) % p for p, i in passes(k)]


def nearby_pair(groups):
    """Translate a pair to 0 and the smallest absolute separation."""
    (u, n, _), (v, m, _) = groups
    g = gcd(n, m)
    d = (v-u) % g
    if d > g//2:
        d -= g
    start, period = combine((-u, n), (d-v, m))
    if start > period//2:
        start -= period
    return start, d


def balanced(x, modulus):
    x %= modulus
    return x - modulus if x > modulus//2 else x


def translate(groups):
    """Choose small representatives without changing any normalized phase.

    Given start = s mod N, the next center must be u+s mod gcd(N,n).
    Try each order of the groups and keep the narrowest span found.
    """
    if len(groups) == 1:
        return -groups[0][0], [0]
    if len(groups) == 2:
        s, d = nearby_pair(groups)
        return s, [0, d]
    best = None
    indices = range(len(groups))
    # All catalogue entries have at most seven groups. For arbitrary CLI
    # input, avoid factorial work when picking coordinate representatives.
    for order in (permutations(indices) if len(groups) <= 7 else (indices,)):
        s, modulus = 0, 1
        lo = hi = 0
        ts = [0]*len(groups)
        for j in order:
            u, n, _ = groups[j]
            mid = (lo + hi)//2
            t = mid + balanced(s + u - mid, gcd(n, modulus))
            s, modulus = combine((s, modulus), (t-u, n))
            lo, hi = min(lo, t), max(hi, t)
            ts[j] = t
        s = balanced(s, modulus)
        score = (hi-lo, max(hi, -lo), sum(map(abs, ts)), abs(s))
        if best is None or score < best[0]:
            best = score, s, ts
    return best[1:]


def assign(phases, split=False):
    groups = centers(phases, split)
    start, ts = translate(groups)
    result = {}
    for t, (_, _, keys) in zip(ts, groups):
        periods = keys if split else [6*i + sign for i in keys for sign in (-1, 1)]
        for q in periods:
            result[q] = t
    return normalize(start, result)


def normalize(start, by_period):
    """Anchor the least period at zero and center the start modulo the lcm."""
    origin = by_period[min(by_period)]
    return (balanced(start - origin, lcm(*by_period)),
            {q: by_period[q] - origin for q in sorted(by_period)})


def orient(start, by_period, length):
    """Choose the nearer start under period shifts and reflection through 0."""
    start, by_period = normalize(start, by_period)
    if length is not None:
        other = balanced(1 - length - start, lcm(*by_period))
        if abs(other) < abs(start):
            return other, {q: -t for q, t in by_period.items()}, True
    return start, by_period, False


def phase_list(start, by_period):
    return [(by_period[q] - start - (q+1)//6) % q for q in sorted(by_period)]


def group_periods(by_period):
    """List centers by least period, including the 5-before-7 split tie."""
    groups = {}
    for q in sorted(by_period):
        groups.setdefault(by_period[q], []).append(q)
    return groups


def display(start, by_period, length=None):
    start, by_period, _ = orient(start, by_period, length)
    if length is None:
        print(f"start={start}")
    else:
        print(f"interval=[{start}, {start+length-1}]")
    for t, periods in group_periods(by_period).items():
        print(f"center={t}, periods:", *periods)
    print("Phases:", phase_list(start, by_period))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phases", nargs="*", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--example", type=int, help="an existing record, 1..32")
    mode.add_argument("--table", action="store_true", help="check the records and count centers")
    mode.add_argument("--common", type=int, help="recover a common center for a stored prime-only record")
    mode.add_argument("--two", type=int, choices=range(1, 21),
                      help="recover a two-center example and show its status")
    mode.add_argument("--three", type=int, choices=range(7, 16), help="show a three-center example")
    parser.add_argument("--split", action="store_true", help="group passes independently of their partners")
    parser.add_argument("--compact", action="store_true",
                        help="try other phases retaining each pass's private cells in a stored example")
    args = parser.parse_args()
    if args.compact and not (args.table or args.example is not None):
        parser.error("--compact needs --table or --example")
    if args.phases and (args.table or any(x is not None for x in (args.example, args.common, args.two, args.three))):
        parser.error("specify phases or a record, not both")
    if args.three is not None or args.table:
        triples = three_centers(args.split if args.three is not None else False)
        if args.three is not None:
            length, start, ts, phases = triples[args.three]
            status = "exact maximum" if three_exact(args.three, length, args.split) else "lower bound"
            print(f"k={args.three}, length={length} ({status})")
            assigned = {q: ts[j if args.split else i-1]
                        for j, (q, i) in enumerate(passes(args.three))}
            display(start, assigned, length)
            return
    if args.two is not None or args.table:
        pairs, bounds, separate = two_centers()
    if args.common is not None or args.table:
        rows = {}
        for line in (ROOT/'data/common_center.txt').read_text().splitlines():
            k, length, *phases = map(int, line.split())
            t, p, full = common(k, phases)
            check_run(k, length, full)
            rows[k] = length
            if args.common == k:
                print(f"k={k}, length={length}, prime period={p}")
                display(-t, {q: 0 for q, _ in passes(k)}, length)
                return
        if args.common is not None:
            parser.error("no such common-center record")
        separate_triples = three_centers(True)
        print("k C(k) W2(k) C2(k) record whole-forks split-passes W3(k) C3(k)"
              + (" compact-whole compact-split" if args.compact else ""))
        for k, (length, phases) in examples().items():
            check_run(k, length, phases)
            extra = ([len(centers(compact(length, phases, s), s)) for s in (False, True)]
                     if args.compact else [])
            two = pairs[k][0] if k in pairs else "-"
            if k in bounds:
                two = f">={two}"
            split = f">={separate[k][0]}" if k in separate else two
            three = []
            for is_split, source in ((False, triples), (True, separate_triples)):
                if k not in source:
                    three.append("-")
                    continue
                size = source[k][0]
                three.append(size if three_exact(k, size, is_split) else f">={size}")
            print(k, rows.get(k, "-"), two, split, length,
                  len(centers(phases)), len(centers(phases, True)),
                  *three, *extra)
        return
    length = None
    if args.two is not None:
        source = separate if args.split and args.two in separate else pairs
        length, phases = source[args.two]
        status = "lower bound" if args.two in bounds else "exact maximum"
        print(f"k={args.two}, length={length} ({status})")
    elif args.example is not None:
        if not 1 <= args.example <= 32:
            parser.error("choose an example from 1 to 32")
        length, phases = examples()[args.example]
        if args.compact:
            phases = compact(length, phases, args.split)
        print(f"k={args.example}, length={length}")
    elif args.phases:
        phases = args.phases
    else:
        parser.error("give a list of phases or choose --table, --example, --two, --three or --common")
    start, assigned = assign(phases, args.split)
    display(start, assigned, length)


if __name__ == "__main__":
    main()
