"""Light scalar checks of the window optimizer and phase tags. No GPU."""
from functools import lru_cache
import itertools
import random
import unittest

import check_free_13_windows as w
import window_groups_13 as gpu
import window_priority_13 as priority


def brute(pairs, excluded, radius):
    """Exhaustive objective on a small ring, without selecting a cut."""
    n = len(pairs)
    volume = priority.Volume()

    @lru_cache(None)
    def cost(t, prior):
        i, j = pairs[t]
        sides = []
        for direction in (-1, 1):
            points = ()
            for d in range(1, n):
                offset, k = divmod(t+direction*d, n)
                if k not in prior:
                    continue
                a, b = pairs[k]
                a += offset*w.N
                b += offset*w.N
                if direction < 0 and i-a <= radius+len(excluded):
                    points = tuple(w.hole(x) for x in range(i, a, -1) if x % w.N not in excluded)
                if direction > 0 and b-j <= radius:
                    points = tuple(w.hole(x) for x in range(j, b))
                break
            sides.append(points if len(points) <= radius else ())
        return volume.count(*sides)
    return min(sum(cost(t, frozenset(order[:k])) for k, t in enumerate(order))
               for order in itertools.permutations(range(n)))


class PriorityTests(unittest.TestCase):
    def test_orders(self):
        excluded = {2, 7, 192, 432, w.N-3}
        pairs = w.minimal(675, excluded)
        for radius in range(1, 5):
            for case in (pairs[:7], pairs[100:107], pairs[300:307], pairs[:4]+pairs[-3:]):
                rules = priority.optimize(case, excluded, radius)
                priority.audit(rules, case, excluded, radius)
                self.assertEqual(sum(r.cost for r in rules), brute(case, excluded, radius))

    def test_inclusion_exclusion(self):
        periods = (17, 35, 55)
        volume = priority.Volume(periods)
        for a, b in ((0, 0), (1, 0), (2, 1), (0, 3), (2, 2), (3, 4), (4, 4)):
            left = tuple(w.hole(-k) for k in range(a))
            right = tuple(w.hole(175+k) for k in range(b))
            count = 0
            for row in itertools.product(*(w.POOL[q] for q in periods)):
                def free(x):
                    return all((x-v) % q not in (0, w.GAP[q]) for v, q in zip(row, periods))
                count += (not left or any(map(free, left))) and (not right or any(map(free, right)))
            self.assertEqual(count, volume.count(left, right))

    def test_tags(self):
        rng = random.Random(675)
        tested = [0, 0]
        for a, b in ((2, 0), (0, 3), (4, 0), (2, 2), (3, 4), (4, 4), (1, 2), (4, 1)):
            for i, j in (w.minimal(675)[0], w.minimal(675)[-1]):
                rule = priority.Rule(i, j, tuple(w.hole(i-k) for k in range(a)),
                                     tuple(w.hole(j+k) for k in range(b)), 0)
                window = priority.as_window(rule)
                domains = window.domains()
                table = gpu.phase_table(window, domains)
                self.assertEqual(len(table), 2016)
                for lane, k in enumerate(gpu.TAIL):
                    q = w.base.PERIODS[k]
                    for slot, phase in enumerate(domains[k]):
                        code = table[lane*gpu.SLOTS+slot]
                        for g, points in enumerate(window.groups):
                            for bit, x in enumerate(points):
                                hit = (x-w.hole(i)-1-phase) % q in (0, w.GAP[q])
                                self.assertEqual(hit, bool(code & (1 << (4*g+bit))))
                for _ in range(48):
                    code, assigned = 0, []
                    for lane, k in enumerate(gpu.TAIL):
                        if rng.randrange(3):
                            slot = rng.randrange(len(domains[k]))
                            code |= table[lane*gpu.SLOTS+slot]
                            assigned.append((w.base.PERIODS[k], w.hole(i)+1+domains[k][slot]))
                    def hit(x):
                        return any((x-v) % q in (0, w.GAP[q]) for q, v in assigned)
                    actual = any(all(map(hit, points)) for points in window.groups)
                    self.assertEqual(actual, (code & 15) == 15 or (code & 240) == 240)
                    tested[int(actual)] += 1
        self.assertTrue(all(tested))

    def test_kernel_layout(self):
        src = gpu.GroupKernel().read_bytes()
        self.assertEqual(src.count(b"if (earlier_window(mask, lane, own))"), 1)
        self.assertIn(b"!(mask & (1u << lane)) && own.size() == 1", src)
        self.assertEqual(gpu.TAIL, w.base.PIVOT_SMALL + w.base.WIDE)


if __name__ == "__main__":
    unittest.main()
