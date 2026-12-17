"""Verify the maximum over translations of a fixed two-center pattern (13..16 forks).

Center A=0 holds forks whose two periods are prime. Center B=d holds the
other forks. The relative position d is fixed. This is a more restricted
question than finding W2(k). Pass --audit to check the reduction without CUDA.
"""
import argparse
import hashlib
from math import gcd, lcm
from pathlib import Path

from centers import check_run, combine, passes, prime
from check_two_joint import JointSearch, FIXED, Q49, allowed, fork_cuda, hits


class SpacingSearch(JointSearch):
    def __init__(self, k, distance):
        super().__init__(k)
        self.distance = distance
        self.offset = {q: 0 if prime(6*i-1) and prime(6*i+1) else distance
                       for q, i in self.specs}
        self.satellites = {q: q // gcd(q, 35) for q in self.full_periods
                           if q > 49 and not prime(q)}
        self.periods, self.gaps = zip(*[(q, 2*i) for q, i in self.specs
                                         if q not in self.satellites])
        self.period = lcm(*self.full_periods)

    def signature(self, length, enumerate_all):
        sig = super().signature(length, enumerate_all)
        sig["distance"] = self.distance
        sig["spacing_solver"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        return sig

    def start(self, phases):
        if len(phases) != len(self.specs):
            raise ValueError("two phases per fork required")
        s, modulus = 0, 1
        for (q, i), a in zip(self.specs, phases):
            s, modulus = combine((s, modulus), ((self.offset[q]-i-a) % q, q))
        if modulus != self.period:
            raise ValueError("incorrect period")
        return s if 2*s <= modulus else s-modulus

    def expand_row(self, row):
        by_q = dict(zip(self.periods, row))
        for q, p in self.satellites.items():
            by_q[q] = self.pairs[p][by_q[p]][q]
        return [by_q[q] for q in self.full_periods]

    def append_table(self, gpu, q, gap, slots, cells, columns, supports):
        if q not in self.satellites.values():
            return fork_cuda.append_table(gpu, q, gap, slots, cells, columns, supports)
        # One column is now a union of a prime pass and its satellites.
        # The prime pass has <=2 supporting phases per cell. All satellites
        # combined have <=2 more, since they share the same center modulo q.
        # While a merged pass is active its size <=19 bounds pass branching.
        masks = [0]*96
        for bit, x in enumerate(cells):
            support = 0
            for a, slot in slots.items():
                if any((x-b) % m in (0, 2*((m+1)//6))
                       for m, b in self.pairs[q][a].items()):
                    support |= 1 << slot
                    masks[slot] |= 1 << bit
            if support.bit_count() > 4:
                raise ValueError("bad joint support")
            supports.extend((support, 0))
        supports.extend([0]*(2*(gpu.length-len(cells))))
        for word in range(gpu.words):
            columns.extend((mask >> (64*word)) & fork_cuda.LOW64 for mask in masks)

    def cases(self, length, edges):
        P = self.periods
        phases = {q: allowed(q, 2*i, edges) for q, i in self.specs}
        masks = {q: {a: hits(length, q, 2*i, a) for a in phases[q]} for q, i in self.specs}
        for v in phases[35]:
            b = v+6
            x, y = ((b-self.distance-1) % p for p in (5, 7))
            if x not in phases[5] or y not in phases[7]:
                continue
            domains = [phases[q] for q in P]
            table = [masks[q] for q in P]
            for p in (25, 49):
                domains[P.index(p)] = [a for a in phases[p] if (a+(p+1)//6-b) % gcd(p, 35) == 0]
            merged = {}
            for p in sorted(set(self.satellites.values())):
                j = P.index(p)
                mapped = {}
                table[j] = {}
                for a in phases[p]:
                    t = a+(p+1)//6+self.distance
                    common, _ = combine((b % 35, 35), (t % p, p))
                    row = {q: (common-(q+1)//6) % q for q, r in self.satellites.items() if r == p}
                    if any(z not in phases[q] for q, z in row.items()):
                        continue
                    row[p] = a
                    mapped[a] = row
                    mask = 0
                    for q, z in row.items():
                        mask |= masks[q][z]
                    table[j][a] = mask
                merged[p] = mapped
                domains[j] = list(mapped)
            if not all(domains):
                continue
            full = (1 << length)-1
            roots = [(full & ~(masks[5][x] | masks[7][y] | masks[25][u] | masks[35][v]),
                      (x, y, u, v)) for u in domains[P.index(25)]]
            yield merged, domains, table, roots

    def audit(self, length, edges):
        # Direct enumeration of the starting coordinate modulo 25*49.
        base = [(q, i) for q, i in self.specs if q in (5, 7, 25, 35, 49)]
        def direct(s, specs):
            return tuple((self.offset[q]-s-i) % q for q, i in specs)

        def admissible(s, specs):
            return all(6*(s+x-self.offset[q]) % q not in (1, q-1) for q, _ in specs for x in edges)

        expected = {direct(s, base): s for s in range(25*49) if admissible(s, base)}
        seen = set()
        for merged, domains, table, roots in self.cases(length, edges):
            self.pairs = merged
            v = roots[0][1][3]
            for p, mapped in merged.items():
                relevant = [(q, i) for q, i in self.specs if q == p or self.satellites.get(q) == p]
                expect = {direct(s, relevant) for s in range(self.distance-v-6, self.distance-v-6+35*p, 35)
                          if admissible(s, relevant)}
                if expect != {tuple(row[q] for q, _ in relevant) for row in mapped.values()}:
                    raise ValueError(f"wrong lifts for {p}")
                for a, row in mapped.items():
                    mask = table[self.periods.index(p)][a]
                    for cell in range(length):
                        hit = any(6*(cell-row[q]-i) % q in (1, q-1) for q, i in relevant)
                        if hit != bool((mask >> cell) & 1):
                            raise ValueError(f"bad column for {p}")
            for holes, prefix in roots:
                for w in domains[Q49]:
                    key = prefix+(w,)
                    if key not in expected or key in seen:
                        raise ValueError("unexpected or repeated root")
                    seen.add(key)
                    test = [choices[0] for choices in domains]
                    for j, a in zip(FIXED+[Q49], key):
                        test[j] = a
                    s = self.start(self.expand_row(test))
                    if s % 1225 != expected[key]:
                        raise ValueError("incorrect coordinate")
        if seen != set(expected):
            raise ValueError("missing roots")
        print(f"Verified {len(seen)} roots and all compound columns, period {self.period}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("k", type=int, choices=range(13, 17))
    parser.add_argument("distance", type=int, help="center B minus center A")
    parser.add_argument("length", type=int)
    parser.add_argument("--enumerate", action="store_true", help="all runs of exactly this length")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--nvrtc")
    args = parser.parse_args()
    if not 1 <= args.length <= 1024:
        parser.error("length must be in 1..1024")
    solver = SpacingSearch(args.k, args.distance)
    if args.audit:
        solver.audit(args.length, (-1, args.length) if args.enumerate else (-1,))
        return
    solutions = [] if args.enumerate else None
    if args.checkpoint:
        args.checkpoint.parent.mkdir(exist_ok=True, parents=True)
    row = solver.search(args.length, 16384, 5, args.nvrtc, args.checkpoint, solutions)
    if solutions is None:
        solutions = [] if row is None else [row]
    if len(set(map(tuple, solutions))) != len(solutions):
        raise ValueError("duplicate solution")
    for row in solutions:
        s = solver.start(row)
        length = args.length
        while any(6*(s+length-solver.offset[q]) % q in (1, q-1) for q, _ in solver.specs):
            length += 1
        check_run(args.k, length, row)
        print(f"start {s}, length {length}, phases", *row)
    print("Exact run count:" if args.enumerate else "Found:", len(solutions))


if __name__ == "__main__":
    main()
