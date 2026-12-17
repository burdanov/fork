"""Small exhaustive and positive controls for the adaptive window selector."""
from itertools import product
import random
import unittest
from unittest.mock import patch

import bench_window_selector_13 as bench
import window_selector_13 as s
from window_selector_13 import w


class SelectorTests(unittest.TestCase):
    def test_control_674(self):
        window, row = w.check_control()
        pairs = w.minimal(674)
        edges = s.transitions(pairs, set())
        t = pairs.index((window.i, window.j))
        for reverse in (False, True):
            rule = s.selector(edges, t, reverse=reverse)
            tag = 0
            for q in w.EARLY:
                phase = w.hole(window.i)+1+row[w.base.PERIODS.index(q)]
                tag |= rule.tag(q, phase)
            self.assertFalse(rule.reject(tag))

    def test_count(self):
        periods = (17, 35, 55)
        volume = s.Volume(periods)
        excluded = {0, 3, 100, w.N-1}
        pairs = w.minimal(675, excluded)
        edges = s.transitions(pairs, excluded)
        for t in (0, 1, 21, 100, len(pairs)-1):
            for reverse in (False, True):
                rule = s.selector(edges, t, 8, reverse)
                tags = [[rule.tag(q, a) for a in w.POOL[q]] for q in periods]
                keep = unresolved = 0
                for a, b, c in product(*tags):
                    hits = a | b | c
                    if not rule.reject(hits):
                        keep += 1
                        unresolved += (hits+1) & ((1 << len(rule.chain))-1) == 0
                self.assertEqual((keep, unresolved), s.count(rule, volume))

    def test_before_last(self):
        edges = s.transitions(w.minimal(675), set())
        volume = s.Volume((17, 35))
        for t in (0, 1, 21, 100, len(edges)-1):
            rule = s.selector(edges, t)
            left = rule.left if len(rule.left) == 1 else ()
            tags = [[rule.tag(q, a) for a in w.POOL[q]-w.forbidden(q, left)]
                    for q in (17, 35, 65)]
            lower, upper = 255, 0
            for code in tags[-1]:
                lower &= code
                upper |= code
            keep = sum(not rule.reject(a | b | lower, a | b | upper)
                       for a, b in product(*tags[:2]))
            self.assertEqual(len(tags[-1])*keep, s.before_last(rule, volume, 65))

    def test_partial(self):
        # Exhaust every assignment of eight cells to definitely hit, unknown
        # and definitely free. For an unknown A cell use the optimistic hit.
        pairs = w.minimal(675)
        rule = s.selector(s.transitions(pairs, set()), 0)
        self.assertTrue(rule.reject_bits)
        self.assertTrue(rule.chain)
        for status in product(range(3), repeat=8):
            lower = sum(1 << i for i, x in enumerate(status) if x == 2)
            unknown = sum(1 << i for i, x in enumerate(status) if x == 1)
            sub, all_fail = unknown, True
            while True:
                all_fail &= rule.reject(lower | sub)
                if sub == 0:
                    break
                sub = (sub-1) & unknown
            self.assertEqual(rule.reject(lower, lower | unknown), all_fail)

    def test_device_domains(self):
        inputs = bench.runner.Inputs(675)
        pairs = w.minimal(675)
        edges = s.transitions(pairs, set())
        rng = random.Random(675)
        self.assertIn(b"if (skip_window(lane, own))", bench.Kernel().read_bytes())
        changed = empty = exact = 0
        for t in (0, 1, 21, 100, 1450, len(pairs)-1):
            rule = s.selector(edges, t)
            job = bench.Job(*pairs[t], rule)
            domains = job.domains()
            table = bench.support_table(job, domains, inputs)
            left, reject = table[-2:]
            origin = w.hole(job.i)+1
            by_lane = {}
            for lane, j in enumerate(bench.TAIL):
                q = w.base.PERIODS[j]
                codes = []
                for k, phase in enumerate(domains[j]):
                    code = sum(1 << bit for bit in range(8)
                               if table[bit*len(bench.TAIL)+lane] & (1 << k))
                    expected = rule.tag(q, phase+origin) if q in w.EARLY else 0
                    self.assertEqual(code, expected)
                    codes.append(expected)
                if q in w.EARLY:
                    by_lane[lane] = codes
                else:
                    self.assertEqual(len(codes), len(w.POOL[q]))
            for trial in range(100):
                slots, packed = {}, {}
                variable = rng.choice(list(by_lane))
                for lane, codes in by_lane.items():
                    n = rng.choice((1, 1, 2, 3)) if trial >= 20 else (len(codes) if lane == variable else 1)
                    slots[lane] = rng.sample(range(len(codes)), n)
                    choices = sum(1 << k for k in slots[lane])
                    packed[lane] = 0
                    for bit in range(8):
                        column = table[bit*len(bench.TAIL)+lane]
                        hit = (choices & column) if reject & (1 << bit) else not (choices & ~column)
                        if hit:
                            packed[lane] |= 1 << (3*bit)
                kept = {}
                for lane in slots:
                    others = sum(packed.values())-packed[lane]
                    full_left, bad_chain = -1, 0
                    for bit in reversed(range(8)):
                        column = table[bit*len(bench.TAIL)+lane]
                        hit = -1 if (others >> (3*bit)) & 7 else column
                        if left & (1 << bit):
                            full_left &= hit
                        elif reject & (1 << bit):
                            bad_chain |= ~hit
                        else:
                            bad_chain &= hit
                    kept[lane] = {k for k in slots[lane] if not (full_left | bad_chain) & (1 << k)}
                    changed += len(kept[lane]) < len(slots[lane])
                    empty += not kept[lane]
                valid = {lane: set() for lane in slots}
                for phases in product(*slots.values()):
                    tag = 0
                    for lane, k in zip(slots, phases):
                        tag |= by_lane[lane][k]
                    if not rule.reject(tag):
                        for lane, k in zip(slots, phases):
                            valid[lane].add(k)
                for lane in slots:
                    self.assertLessEqual(valid[lane], kept[lane])
                if trial < 20:
                    self.assertEqual(valid[variable], kept[variable])
                    exact += 1
        self.assertTrue(changed and empty and exact)

    def test_tiny_rings(self):
        # 0 = free, 1 = hit by a later pass only, 2 = hit by an early pass.
        # Check both early-only tags and the mixed rule using late hits on B.
        holes = [0, 2, 4, 5, 7, 9, 10, 11]
        length, period, n = 8, 14, len(holes)
        with patch.multiple(w, HOLES=holes, N=n, PERIOD=period):
            targets = [{k for k, y in enumerate(holes) if 0 < (y-x) % period <= length}
                       for x in holes]
            index = {x: i for i, x in enumerate(holes)}
            for excluded in (set(), {0}, {2, 3}, {0, 7}):
                pairs = w.minimal(length, excluded)
                edges = s.transitions(pairs, excluded)
                plans = []
                for reverse in (False, True):
                    for bits in (5, 2*n+4):
                        plan = []
                        for t, (i, _) in enumerate(pairs):
                            rule = s.selector(edges, t, bits, reverse)
                            indices = [index[x % period] for x in rule.chain+rule.left]
                            plan.append((i, rule, indices))
                        plans.append(plan)
                checked = 0
                for pattern in product(range(3), repeat=n):
                    free = {k for k in range(n) if pattern[k] == 0}
                    if not free:
                        continue
                    good = {k for k, target in enumerate(targets) if free.isdisjoint(target)}
                    if not good or free & good & excluded:
                        continue
                    checked += 1
                    full_counts = []
                    for num, plan in enumerate(plans):
                        kept, mixed = set(), set()
                        for i, rule, indices in plan:
                            code = sum(1 << b for b, k in enumerate(indices) if pattern[k] == 2)
                            if not rule.reject(code):
                                kept.add(i)
                            late = sum(1 << b for b, k in enumerate(indices) if pattern[k] == 1)
                            if not rule.reject(code | (late & bench.right.b_bits(rule))):
                                mixed.add(i)
                        self.assertTrue(good & kept)
                        self.assertTrue(good & mixed)
                        self.assertLessEqual(mixed, kept)
                        if num % 2:
                            full_counts.append(len(kept))
                            self.assertTrue(kept <= short)
                        else:
                            short = kept
                    self.assertEqual(*full_counts)
                self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main()
