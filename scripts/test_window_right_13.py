"""Scalar tests for mixed boundary masks, dominance and CUDA table layout."""
from functools import reduce
from itertools import product
from operator import and_, or_
import random
import unittest

import bench_window_selector_13 as bench
from bench_window_selector_13 import adaptive, right, w


def device_filter(rule, table, domains, early):
    """Emulate both the 32-bit early path and the three-word late path."""
    width = len(bench.TAIL)
    support = [[sum(table[(8*word+bit)*width+lane+2*bool(word)] << (32*word)
                    for word in range(3)) for bit in range(8)] for lane in domains]
    local = [0]*width
    forced = 0
    for p, slots in domains.items():
        for bit, m in enumerate(support[p]):
            one = 1 << bit
            if one & rule.reject_bits:
                if p in early and slots & m:
                    local[p] |= 1 << (4*bit)
            elif slots.bit_count() <= 2 and not slots & ~m:
                forced |= one
    if forced & rule.left_bits == rule.left_bits:
        return None
    total = sum(local)
    assert total < 1 << 32
    result = {}
    for p, slots in domains.items():
        if p in early:
            full, bad = -1, 0
            others = total-local[p]
            for bit in reversed(range(8)):
                one = 1 << bit
                hit = forced & one or (others >> (4*bit)) & 15
                mask = -1 if hit else support[p][bit]
                if rule.left_bits & one:
                    full &= mask
                elif rule.reject_bits & one:
                    bad |= ~mask
                else:
                    bad &= mask
            result[p] = slots & ~(full | bad)
        else:
            absent = rule.reject_bits & sum(1 << bit for bit in range(8) if not (total >> (4*bit)) & 15)
            bad = 0
            if absent:
                need = ((absent & -absent)-1) & ~(forced | rule.reject_bits)
                bad = slots
                for bit in range(8):
                    if need & (1 << bit):
                        bad &= support[p][bit]
            result[p] = slots & ~bad
    return result if all(result.values()) else None


class RightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = w.minimal(675)
        cls.edges = adaptive.transitions(cls.pairs, set())
        cls.inputs = bench.runner.Inputs(675)

    def test_volume(self):
        periods = (17, 35, 55)
        for t in (0, 1, 3, 10, len(self.edges)-1):
            rule = adaptive.selector(self.edges, t)
            for early in (periods[:1], periods[:2], periods):
                tags = [[rule.tag(q, a) & (255 if q in early else right.b_bits(rule))
                         for a in w.POOL[q]] for q in periods]
                count = sum(not rule.reject(a | b | c) for a, b, c in product(*tags))
                self.assertEqual(right.Volume(early, periods).count(rule), count)

    def test_controls(self):
        for mode in right.SETS:
            kernel = bench.Kernel("weighted", mode)
            self.assertIn(b"#define AllRight 1", kernel.read_bytes())
            job, row = bench.control(kernel)
            inputs = bench.runner.Inputs(674)
            domains = job.domains()
            table = bench.support_table(job, domains, inputs)
            slots = {}
            early = set()
            for p, j in enumerate(bench.TAIL):
                if w.base.PERIODS[j] in job.periods:
                    early.add(p)
                _, _, image = right.phase_data(job, inputs, inputs.root(job)[0], j, domains[j])
                a = image[row[j]] if image else row[j]
                slots[p] = 1 << domains[j].index(a)
            self.assertEqual(device_filter(job.rule, table, slots, early), slots)

    def test_table_and_projection(self):
        rng = random.Random(675)
        high = changed = dominated = passed = failed = 0
        # Include the 31-domain corner case and both sides of the period cut.
        corner = next(t for t, (i, _) in enumerate(self.pairs) if i == 2953)
        for t in (0, 1, 2, 4, 76, corner, len(self.pairs)-1):
            for mode in right.SETS:
                job = bench.Kernel(all_right=mode).job(*self.pairs[t], adaptive.selector(self.edges, t))
                table = bench.support_table(job, job.domains(), self.inputs)
                self.assertEqual(len(table), bench.RIGHT_WORDS)
                rule = job.rule
                origin = w.hole(job.i)+1
                holes, _ = self.inputs.root(job)
                choices = job.domains()
                tags = {}
                early = set()
                for p, j in enumerate(bench.TAIL):
                    q, domain = w.base.PERIODS[j], choices[j]
                    if q in job.periods:
                        early.add(p)
                    kept, codes, image = right.phase_data(job, self.inputs, holes, j, domain)
                    masks = self.inputs.hits[j]
                    tags[p] = {}
                    for a in domain:
                        b = image[a] if image else a
                        dominated += q == 31 and a != b
                        self.assertIn(b, kept)
                        self.assertFalse(holes & masks[a] & ~masks[b])
                        raw = rule.tag(q, a+origin) & (255 if p in early else right.b_bits(rule))
                        # Negative hits may disappear, positive hits may appear.
                        self.assertFalse((codes[b] & ~raw) & ~rule.reject_bits)
                        self.assertFalse((raw & ~codes[b]) & rule.reject_bits)
                        if a == b:
                            changed += raw != codes[b]
                            k = domain.index(a)
                            high += k >= 64 and bool(codes[b])
                            tags[p][k] = codes[b]
                            plane, pos = divmod(k, 32)
                            actual = sum(1 << bit for bit in range(8)
                                         if table[(8*plane+bit)*len(bench.TAIL)+p+2*bool(plane)] & (1 << pos))
                            self.assertEqual(actual, codes[b])
                for _ in range(16):
                    sample = {p: rng.sample(list(c), min(len(c), rng.choice((1, 1, 2, 4, 8))))
                              for p, c in tags.items()}
                    slots = {p: sum(1 << k for k in ks) for p, ks in sample.items()}
                    best = {}
                    for p, ks in sample.items():
                        cells = [tags[p][k] for k in ks]
                        best[p] = reduce(and_, cells) | (reduce(or_, cells) & rule.reject_bits)
                    expected = {}
                    for p, ks in sample.items():
                        rest = reduce(or_, (code for lane, code in best.items() if lane != p))
                        expected[p] = sum(1 << k for k in ks if not rule.reject(rest | tags[p][k]))
                    passed += all(expected.values())
                    failed += not all(expected.values())
                    self.assertEqual(device_filter(rule, table, slots, early),
                                     expected if all(expected.values()) else None)
        self.assertTrue(high and changed and dominated and passed and failed,
                        (high, changed, dominated, passed, failed))


if __name__ == "__main__":
    unittest.main()
