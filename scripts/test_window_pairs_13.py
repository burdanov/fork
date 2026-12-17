"""Cross-check the CPU counts and the experimental pair check without CUDA."""
from itertools import combinations, product
from operator import and_, or_
from functools import reduce
import random
import unittest

import bench_window_selector_13 as bench
import window_pairs_13 as pairs
from window_pairs_13 import adaptive, w


def reference(rule, a, b, q):
    """Enumerate phase triples directly, including multiplicity of equal tags."""
    left = rule.left if len(rule.left) == 1 else ()
    x, y, prefixes = [[rule.tag(p, v) for v in w.POOL[p]-w.forbidden(p, left)]
                      for p in (a, b, q)]

    def kept(z, domain, partner):
        lo, hi = reduce(and_, partner), reduce(or_, partner)
        return sum(not rule.reject(z | phase | lo, z | phase | hi) for phase in domain)

    total = pairs.Totals()
    for z in prefixes:
        actual = [(u, v) for (u, tx), (v, ty) in product(enumerate(x), enumerate(y))
                  if not rule.reject(z | tx | ty)]
        one = kept(z, x, y)*kept(z, y, x)
        total.single += one
        total.prefixes += bool(one)
        total.eliminated += bool(one and not actual)
        total.compatible += len(actual)
        total.supported += len({u for u, _ in actual})*len({v for _, v in actual})
    return total


def warp_rows(table, x, y, slots, sx, sy, target):
    """Scalar emulation of the bit-parallel rectangular table in the header."""
    fixed = 0
    for bit in range(8):
        for lane, k in slots.items():
            if lane not in (x, y) and table[bit*len(bench.TAIL)+lane] & k:
                fixed |= 1 << bit
    left, reject = table[-2:]
    planes = [sum(1 << j for j, score in enumerate(sy) if score & (1 << k)) for k in range(16)]
    rows = []
    for i, score in enumerate(sx):
        full, bad = -1, 0
        for bit in reversed(range(8)):
            one = 1 << bit
            covered = fixed & one or table[bit*len(bench.TAIL)+x] & (1 << i)
            hits = -1 if covered else table[bit*len(bench.TAIL)+y]
            if left & one:
                full &= hits
            elif reject & one:
                bad |= ~hits
            else:
                bad &= hits
        need = max(0, target-score)
        enough = -1
        for k, plane in enumerate(planes):
            enough = (enough & plane) if need & (1 << k) else (enough | plane)
        rows.append(slots[y] & ~(full | bad) & enough if slots[x] & (1 << i) else 0)
    return rows


class PairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.windows = w.minimal(675)
        cls.edges = adaptive.transitions(cls.windows, set())

    def test_counts(self):
        for t in (0, 1, 2, 4, 67, 175, len(self.windows)-1):
            for reverse in (False, True):
                rule = adaptive.selector(self.edges, t, reverse=reverse)
                for periods in ((17, 35, 55), (49, 65, 35)):
                    a, b, q = periods
                    result = pairs.tally(rule, a, b, periods)
                    self.assertEqual(result, reference(rule, a, b, q))
                    self.assertEqual(result, pairs.tally(rule, b, a, periods))
                    self.assertEqual(result.compatible, adaptive.count(rule, adaptive.Volume(periods))[0])

    def test_counterexample(self):
        t = next(t for t, (i, _) in enumerate(self.windows) if w.hole(i) == 8)
        rule = adaptive.selector(self.edges, t)
        self.assertEqual(rule.chain[:4], (691, 18, 694, 19))
        fixed = 0
        for q, a in ((19, 10), (23, 2), (49, 4), (55, 3), (65, 1)):
            self.assertIn(a, w.POOL[q])
            fixed |= rule.tag(q, a)
        x, y = [[rule.tag(q, a) for a in choices] for q, choices in ((35, (1, 26)), (17, (1, 13)))]
        for one, other in ((x, y), (y, x)):
            for tag in one:
                self.assertFalse(rule.reject(fixed | tag | reduce(and_, other),
                                             fixed | tag | reduce(or_, other)))
        self.assertEqual([[not rule.reject(fixed | a | b) for b in y] for a in x],
                         [[True, True], [False, False]])

    def test_pair_kernel(self):
        src = bench.Kernel(pairs="weighted").read_bytes()
        self.assertIn(b"#define PairScores 1", src)
        self.assertIn(b"#define PairScores 0", bench.Kernel(pairs="boundary").read_bytes())
        self.assertLess(src.index(b"lastSlack = slack;"), src.index(b"if (filter_pair("))
        self.assertLess(src.index(b"if (filter_pair("), src.index(b"if (branch == 1)"))
        self.assertNotIn(b"filter_pair(", bench.Kernel().read_bytes())
        rng = random.Random(675)
        inputs = bench.runner.Inputs(675)
        for t in (0, 1, 2, 3, 5, 76, len(self.windows)-1):
            rule = adaptive.selector(self.edges, t)
            job = bench.Job(*self.windows[t], rule)
            domains = job.domains()
            table = bench.support_table(job, domains, inputs)
            tags = {lane: [rule.tag(w.base.PERIODS[j], a+w.hole(job.i)+1) for a in domains[j]]
                    for lane, j in bench.EARLY}
            for x, y in combinations(tags, 2):
                fixed = 0
                slots = {}
                for p, codes in tags.items():
                    if p in (x, y):
                        choices = rng.sample(range(len(codes)), rng.randint(2, len(codes)))
                        slots[p] = sum(1 << i for i in choices)
                    else:
                        index = rng.randrange(len(codes))
                        slots[p] = 1 << index
                        fixed |= codes[index]
                sx, sy = [[rng.randrange(24193) for _ in tags[p]] for p in (x, y)]
                for target in (-1, 0, rng.randrange(48385), sx[-1]+sy[-1], 48384):
                    rows = warp_rows(table, x, y, slots, sx, sy, target)
                    expected = [sum(1 << j for j, b in enumerate(tags[y])
                                    if slots[x] & (1 << i) and slots[y] & (1 << j)
                                    and sx[i]+sy[j] >= target and not rule.reject(fixed | a | b))
                                for i, a in enumerate(tags[x])]
                    self.assertEqual(rows, expected)


if __name__ == "__main__":
    unittest.main()
