"""Audit the structural reductions and counterexamples in docs/prime-group.md."""
from collections import Counter
from itertools import combinations
import json
from math import gcd, prod

from centers import ROOT, centers, check_run, combine, minimum_partition, passes, prime
from whole_patterns import patterns


def pure(i):
    return prime(6*i-1) and prime(6*i+1)


def merged_count(k, phases, split):
    """Minimum center count with one group prescribed for all pure forks."""
    fixed, others = (0, 1), {}
    for (q, i), a in zip(passes(k), phases):
        term = ((a+i) % q, q)
        if pure(i):
            fixed = combine(fixed, term)
        else:
            key = q if split else i
            others[key] = combine(others.get(key, (0, 1)), term)
    return len(minimum_partition([fixed, *others.values()]))


def verify_structure():
    assert [q for q, _ in passes(30) if not prime(q) and q % 5 and q % 7] == [121, 143, 169]
    assert [i for i in range(1, 35) if not pure(i) and
            gcd((6*i-1)*(6*i+1), 35) == 1] == [28]
    assert [q for q, _ in passes(34) if q % 167 == 0] == [167]
    # The only non-prime-power with a repeated factor up to 6*35+1.
    mixed = []
    for q, _ in passes(35):
        factors = [p for p, _ in passes(35) if prime(p) and q % p == 0]
        if len(factors) > 1 and prod(factors) != q:
            mixed.append(q)
        assert len(factors) <= 2
    assert mixed == [175]
    simple = [i for i in range(1, 16) if pure(i)]
    assert simple == [1, 2, 3, 5, 7, 10, 12]
    for i in set(range(1, 16))-set(simple):
        q, p = sorted([6*i-1, 6*i+1], key=prime)
        assert gcd(q, 35) > 1 and prime(p) and 5*p > 91
    assert len(set(patterns(15, 3))) == 105
    print("15 forks, three centers: 3^14 -> 3^8 -> 2^7 -> 105 assignments.")


def count_private(k, length, phases):
    required = set()
    for x in range(length):
        hits = [q for a, (q, i) in zip(phases, passes(k)) if (x-a) % q in (0, 2*i)]
        assert hits
        if len(hits) == 1:
            required.add(hits[0])
    return len(required)


def witness(k, ts, split, triple=None):
    specs = passes(k)
    phases = [(ts[q]-i) % q for q, i in specs]
    n = len(centers(phases, split))
    assert n == (3 if triple else 2) and merged_count(k, phases, split) == n+1
    if triple:
        # Both teeth of all three semiprimes survive the prime passes.
        for q in triple:
            divisors = [p for p, i in specs if prime(p) and q % p == 0]
            assert len(divisors) == 2 and prod(divisors) == q
            for p in divisors:
                assert pure((p+1)//6)
                assert 6*(ts[q]-ts[p]) % p not in (0, 2, p-2)
        for q, p in combinations(triple, 2):
            assert (ts[q]-ts[p]) % gcd(q, p)
    print(f"k={k}, split={split}, centers before/after merging: {n} / {n+1}")


def private_counterexample():
    k, length, *phases = map(int, (ROOT / "data/prime_group_35.txt").read_text().split())
    assert (k, length) == (35, 1504)
    check_run(k, length, phases)
    assert count_private(k, length, phases) == 70
    assert len(centers(phases)) == 4 and merged_count(k, phases, False) == 5
    t = {q: (a+i) % q for (q, i), a in zip(passes(k), phases)}
    for q in (55, 95, 185, 187, 209):
        for p in t:
            if p < q and q % p == 0:
                assert prime(p) and 6*(t[q]-t[p]) % p not in (0, 2, p-2)
    assert [t[q] % 11 for q in (11, 55, 187, 209)] == [9, 6, 10, 1]
    assert [t[q] % 5 for q in (5, 55, 185, 95)] == [4, 0, 0, 3]
    assert [t[q] % 19 for q in (95, 209)] == [9, 10]
    print("k=35: 1504 cells, all 70 passes indispensable, centers before/after merging: 4 / 5")


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable all checks.")
    verify_structure()
    rows = json.loads((ROOT / "data/center_records.json").read_text(encoding="utf-8"))
    grouped_examples = {(row["model"], row["k"], row["variant"]): row["grouped"]
                        for row in json.loads((ROOT / "data/center_spans.json").read_text())
                        if "grouped" in row}
    counts = Counter()
    for r in rows:
        k, a = r["k"], r["phases"]
        ts = {q: int(c["t"]) for c in r["centers"] for q in c["periods"]}
        whole = all(ts.get(6*i-1) == ts.get(6*i+1) for i in range(1, k+1))
        grouped = all(ts[q] == 0 for q, i in passes(k) if pure(i))
        counts[whole, grouped] += 1
        if whole and not grouped:
            group = grouped_examples[r["models"][0], k, r["variant"]]
            packed = {q: int(c["t"]) for c in group["centers"] for q in c["periods"]}
            assert all(packed[q] == 0 for q, i in passes(k) if pure(i))
            assert all(packed[6*i-1] == packed[6*i+1] for i in range(1, k+1))
            assert len(set(packed.values())) == len(set(ts.values()))
            phases = [(packed[q] - int(group["start"]) - i) % q for q, i in passes(k)]
            mirror = [(r["length"] - 1 - x - 2*i) % q for x, (q, i) in zip(a, passes(k))]
            assert phases in (a, mirror)
        if r["models"] == ["M"]:
            assert count_private(k, r["length"], a) == 2*k
            assert merged_count(k, a, False) == len(centers(a))
        if k == 13 and "C3" in r["models"]:
            witness(13, ts, True, (35, 55, 77))
    witness(9, {q: int(i in (2, 4)) for q, i in passes(9)}, False)
    witness(31, {q: {2: -1, 14: -1, 3: 1, 9: 1}.get(i, 0)
                 for q, i in passes(31)}, False, (55, 85, 187))
    ts = {q: int(i in (2, 4)) for q, i in passes(42)}
    witness(42, ts, False)
    for q in (25, 253):
        assert all(6*(ts[q]-ts[p]) % p not in (0, 2, p-2)
                   for p in ts if p < q and q % p == 0)
    private_counterexample()
    print("Catalogue (whole assignment, all prime pairs together):", dict(counts))


if __name__ == "__main__":
    main()
