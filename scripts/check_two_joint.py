"""Two-center search for 13 to 16 forks. CUDA and NVRTC are optional for --audit."""
import argparse
from collections import Counter
import hashlib
import importlib.util
from itertools import product
import json
from math import gcd
from pathlib import Path
import time

from centers import ROOT, passes, centers, check_run, nearby_pair
from check_two import Cuda, TwoCenterKernel, alternatives, hits
import fork_cuda


# One column for each pair sharing a prime other than 5 or 7.
# Keys are the periods kept in the search, values the omitted partners.
PARTNER = {55: 77, 65: 91}
PERIODS = [q for q, i in passes(13)]
DROP = PERIODS.index(77)
JOIN = PERIODS.index(55)
FIXED = [PERIODS.index(q) for q in (5, 7, 25, 35)]
Q49 = PERIODS.index(49)
Q65 = PERIODS.index(65)
Q91_FULL = 2*15-1


def allowed(q, gap, edges):
    return [a for a in range(q) if all((x-a) % q not in (0, gap) for x in edges)]


def joined_choices(v, edges, q=55):
    """Lift the center of 35 modulo 35p for q=5p, partner=7p."""
    other = PARTNER[q]
    i, j = (q+1)//6, (other+1)//6
    rows = {}
    for t in range(v+6, v+6+35*(q//5), 35):
        a, b = (t-i) % q, (t-j) % other
        if all((x-a) % q not in (0, 2*i) and (x-b) % other not in (0, 2*j) for x in edges):
            rows[a] = b
    return rows


def expand(row, pairs):
    full = row[:DROP] + [pairs[55][row[JOIN]]] + row[DROP:]
    if 65 in pairs:
        full.insert(Q91_FULL, pairs[65][row[Q65]])
    return full


def audit_witness_13():
    specs = passes(13)
    lines = (ROOT / "data" / "two_centers.txt").read_text().splitlines()
    length, *phases = next(list(map(int, row.split()[1:])) for row in lines if row.startswith("13 "))
    check_run(13, length, phases)
    groups = centers(phases)
    start, d = nearby_pair(groups)
    if length != 569 or d != 1851 or gcd(groups[0][1], groups[1][1]) != 5005:
        raise ValueError("unexpected two-center coordinates")
    points = {i: t for t, (_, _, forks) in zip((0, d), groups) for i in forks}
    if any((points[i]-start-i) % q != a for (q, i), a in zip(specs, phases)):
        raise ValueError("phases do not match the two centers")
    private = {q: [] for q in PERIODS}
    holes = []
    for x in range(-1, length+1):
        hits_here = [q for q, i in specs if 6*(start+x-points[i]) % q in (1, q-1)]
        if bool(hits_here) != (0 <= x < length):
            raise ValueError(f"coverage mismatch at {x}")
        if len(hits_here) == 1:
            private[hits_here[0]].append(x)
        if hits_here and min(hits_here) >= 77:
            holes.append(x)
    if (not all(private.values()) or private[77] != [360] or private[79] != [345, 450]
            or holes != [345, 360, 450]):
        raise ValueError("unexpected private cells")
    print("Verified 569 cells, both free boundaries and private cells for all 26 passes.")
    return length, phases


def checkpoint_signature(k, length, enumerate_all=False):
    digest = hashlib.sha256()
    for path in (Path(__file__), Path(__file__).with_name('check_two.py'),
                 Path(__file__).with_name('centers.py'), Path(fork_cuda.__file__),
                 Path(fork_cuda.__file__).with_suffix('.cu')):
        digest.update(path.read_bytes())
    if k >= 15:
        digest.update((ROOT / "src/cuda/forced.cuh").read_bytes())
    return {"forks": k, "length": length, "solver": digest.hexdigest(), "enumerate": enumerate_all}


class Fork14Kernel(TwoCenterKernel):
    """Prefer a whole pass early in the tree. Retain the device frontier bound."""

    def read_bytes(self):
        source = super().read_bytes()
        pattern = b"if (branch > 1) {"
        if source.count(pattern) != 1:
            raise RuntimeError("CUDA source changed, check the rare-cell branch")
        # Both rules cover every assignment. When branching on a pass would
        # exceed the scratch capacity, a cell has at most two choices per pass.
        return source.replace(pattern,
            b"if (branch > 1 && (__popc(mask) <= 8 || branch > 2*PassCount)) {")


class Fork15Kernel(Fork14Kernel):
    """Skip empty score blocks and take all singleton choices together."""

    def read_bytes(self):
        source = super().read_bytes().decode()
        forced = (ROOT / "src/cuda/forced.cuh").read_text(encoding="utf-8")
        # A domain can only shrink. An empty 32-slot block never needs
        # scores again, including during incremental score updates.
        changes = [
            ("bool wide = p >= PassCount - DynamicPasses;",
             """Domain active = domains[warp][p];
                bool wide = p >= PassCount - DynamicPasses && active.high;
                bool mid = (active.low >> 32) != 0;"""),
            ("c1 = col[32 + lane]", "c1 = mid ? col[32 + lane] : 0"),
            ("b += __popcll(plane & c1) << bit;", "if (mid) b += __popcll(plane & c1) << bit;"),
            ("b += step * (__popcll(u & c1) - __popcll(d & c1));",
             "if (mid) b += step * (__popcll(u & c1) - __popcll(d & c1));"),
            ("p >= PassCount - DynamicPasses);", "p >= PassCount - DynamicPasses && dom.high);"),
            # Finish reading the old shared domain in every lane before
            # lane zero publishes the new one. Skip unchanged writes.
            ("if (lane == 0)\n                    domains[warp][p] = dom;",
             "if (threshold > 0) {\n"
             "                    __syncwarp();\n"
             "                    if (lane == 0) domains[warp][p] = dom;\n"
             "                }"),
            ("PassCount >= 17 ? 32 : 12;", "__popc(mask) >= 17 ? 36 : 22;"),
            ("int step = 1;", "int step = 1, lastSlack = 0;"),
            ("int slack = sum - demand;", "int slack = sum - demand; lastSlack = slack;"),
            ("    int rare =", forced + "\n    int rare ="),
        ]
        for old, new in changes:
            if source.count(old) != 1:
                raise RuntimeError(f"CUDA source changed at {old}")
            source = source.replace(old, new)
        return source.encode()


class JointSearch:
    """Merge 55/77 and, at k>=15, 65/91. Verify answers with all 2k phases."""

    def __init__(self, k):
        if k not in (13, 14, 15, 16):
            raise ValueError("expected 13 to 16 forks")
        self.k = k
        self.specs = passes(k)
        self.full_periods, self.full_gaps = zip(*[(q, 2*i) for q, i in self.specs])
        self.merged = {q: p for q, p in PARTNER.items() if p in self.full_periods}
        self.periods, self.gaps = zip(*[(q, 2*i) for q, i in self.specs
                                       if q not in self.merged.values()])
        # Do not change the generic driver's globals or the source signatures
        # of existing checkpoints for the unrestricted problem.
        spec = importlib.util.spec_from_file_location("joint_driver", fork_cuda.__file__)
        self.driver = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.driver)
        self.driver.append_table = self.append_table
        self.driver.valid_cover = self.valid_cover

    def cases(self, length, edges):
        P, G = self.periods, self.gaps
        domains = [allowed(q, g, edges) for q, g in zip(P, G)]
        masks = [{a: hits(length, q, g, a) for a in domain}
                 for q, g, domain in zip(P, G, domains)]
        for v in domains[FIXED[3]]:
            t = v + 6
            pairs = {q: joined_choices(v, edges, q) for q in self.merged}
            choices = domains.copy()
            choices[Q49] = [a for a in domains[Q49] if (a+8-t) % 7 == 0]
            choices[Q65] = [a for a in domains[Q65] if (a+11-t) % 5 == 0]
            for q in (85, 95):
                if q in P:
                    j = P.index(q)
                    choices[j] = [a for a in domains[j] if (a+(q+1)//6-t) % 5 == 0]
            table = masks.copy()
            for q, other in self.merged.items():
                j = P.index(q)
                choices[j] = list(pairs[q])
                table[j] = {a: masks[j][a] | hits(length, other, 2*((other+1)//6), b)
                            for a, b in pairs[q].items()}
            roots = []
            for x, y, u in product(*(domains[j] for j in FIXED[:3])):
                if (t-x-1) % 5 not in (1, 2) or (t-y-1) % 7 == 0 or (t-u-4) % 5:
                    continue
                row = (x, y, u, v)
                holes = (1 << length) - 1
                for j, a in zip(FIXED, row):
                    holes &= ~masks[j][a]
                roots.append((holes, row))
            if roots:
                roots.sort(key=lambda root: root[0].bit_count())
                yield pairs, choices, table, roots


    def audit(self, length, edges):
        """Independent CRT and per-cell tests of the domains, without CUDA."""
        P, G = self.periods, self.gaps
        rows = set()
        sizes = Counter()
        for pairs, choices, table, roots in self.cases(length, edges):
            v = roots[0][1][3]
            for q, other in self.merged.items():
                i, j = dict(self.specs)[q], dict(self.specs)[other]
                brute = {(a, b) for a in allowed(q, 2*i, edges) for b in allowed(other, 2*j, edges)
                         if (a+i-v-6) % 5 == (b+j-v-6) % 7 == (a+i-b-j) % gcd(q, other) == 0}
                if brute != set(pairs[q].items()) or set(choices[P.index(q)]) != set(pairs[q]):
                    raise ValueError(f"bad CRT lifts for {q}, {other} at phase {v}")
                for x in range(length):
                    count = 0
                    for a, b in brute:
                        match = ((6*(x-a-i)) % q in (1, q-1) or
                                 (6*(x-b-j)) % other in (1, other-1))
                        if match != bool((table[P.index(q)][a] >> x) & 1):
                            raise ValueError("incorrect joint hit mask")
                        count += match
                    if count > 2:
                        raise ValueError("too many supporting columns")
            if 65 not in pairs and set(choices[Q65]) != {a for a in allowed(65, 22, edges) if (a+11-v-6) % 5 == 0}:
                raise ValueError("bad phase list for 65")
            for q in (85, 95):
                if q in P:
                    i = dict(self.specs)[q]
                    correct = {(t-i) % q for t in range(q) if (t-v-6) % 5 == 0
                               and all(6*(x-t) % q not in (1, q-1) for x in edges)}
                    if set(choices[P.index(q)]) != correct:
                        raise ValueError(f"bad phase list for {q}")
            if self.k == 16 and (len(choices[-1]) > 96 or P[-1] != 97 or
                                 set(choices[-1]) != set(allowed(97, 32, edges))):
                raise ValueError("bad phase list for 97")
            for holes, prefix in roots:
                sizes[(v+6) % 5] += len(choices[Q49])
                for w in choices[Q49]:
                    key = (*prefix, w)
                    if key in rows:
                        raise ValueError("duplicate prefix")
                    rows.add(key)
        options = [allowed(P[j], G[j], edges) for j in FIXED + [Q49]]
        all_rows = {(x, y, u, v, w) for x, y, u, v, w in product(*options)
                    if (u+4-x-1) % 5 in (1, 2) and (v+6-y-1) % 7 != 0
                    and (v+6-u-4) % 5 == (v+6-w-8) % 7 == 0}
        if all_rows != rows:
            raise ValueError("prefix mismatch")
        print(f"Verified {len(rows)} five-pass prefixes and all joint columns:", dict(sizes))

    def append_table(self, gpu, q, gap, slots, cells, columns, supports):
        if q not in self.merged:
            return fork_cuda.append_table(gpu, q, gap, slots, cells, columns, supports)
        other = self.merged[q]
        gap2 = 2*((other+1)//6)
        masks = [0]*96
        for bit, x in enumerate(cells):
            support = 0
            for a, slot in slots.items():
                if (x-a) % q in (0, gap) or (x-self.pairs[q][a]) % other in (0, gap2):
                    masks[slot] |= 1 << bit
                    support |= 1 << slot
            if support.bit_count() > 2:
                raise ValueError("joint table violates the branch bound")
            supports.extend((support, 0))
        supports.extend([0] * (2*(gpu.length-len(cells))))
        for word in range(gpu.words):
            columns.extend((mask >> (64*word)) & fork_cuda.LOW64 for mask in masks)

    def expand_row(self, row):
        return expand(row, self.pairs)

    def valid_cover(self, row, length, periods, gaps, mode):
        return fork_cuda.valid_cover(self.expand_row(row), length, self.full_periods, self.full_gaps, mode)

    def solve_group(self, gpu, length, batch, small, wide, group, domains, masks, collect):
        nodes = 0
        pending = [(group, domains)]
        while pending:
            sub, choices = pending.pop()
            answer, count = self.driver.search_partition(
                gpu, length, self.periods, self.gaps, FIXED, small, wide, sub, choices, masks, batch,
                "left" if collect is None else "both")
            gpu.clear()
            nodes += count
            if answer is None:
                continue
            phases = self.expand_row(answer)
            if len(centers(phases)) > 2:
                raise ValueError("incompatible centers")
            if collect is None:
                return phases, nodes
            check_run(self.k, length, phases)
            collect.append(phases)
            print("Solution:", *phases, flush=True)
            pending.extend(alternatives(sub, choices, FIXED, small+wide, answer))
        return None, nodes

    def signature(self, length, enumerate_all):
        return checkpoint_signature(self.k, length, enumerate_all)

    def search(self, length, batch, group_size, nvrtc, checkpoint=None, collect=None):
        gpu = None
        started = time.monotonic()
        nodes = prefixes = 0
        signature = self.signature(length, collect is not None)
        edges = (-1,) if collect is None else (-1, length)
        total = sum(len(roots)*len(d[Q49]) for _, d, _, roots in self.cases(length, edges))
        if type(self) is JointSearch and collect is None and total != 5040:
            raise RuntimeError("expected 5040 prefixes")
        done = skip = 0
        if checkpoint and checkpoint.exists():
            saved = json.loads(checkpoint.read_text(encoding="utf-8"))
            if saved["search"] != signature:
                raise ValueError("the checkpoint is for another length or solver")
            skip = saved["roots"]
            if type(skip) is not int or skip < 0:
                raise ValueError("invalid root count")
            if collect is not None:
                for row in saved["solutions"]:
                    check_run(self.k, length, row)
                    if len(centers(row)) > 2:
                        raise ValueError("invalid stored solution")
                    collect.append(row)
            print(f"Resuming after {skip} four-pass prefixes.", flush=True)
        try:
            for pairs, domains, masks, roots in self.cases(length, edges):
                self.pairs = pairs
                tail = [j for j in range(len(self.periods)) if j not in FIXED and j != Q49] + [Q49]
                small = [j for j in tail if len(domains[j]) <= 64]
                wide = [j for j in tail if len(domains[j]) > 64]
                skipped = min(skip, len(roots))
                skip -= skipped
                done += skipped
                prefixes += skipped * len(domains[Q49])
                for i in range(skipped, len(roots), group_size):
                    group = roots[i:i+group_size]
                    words = max(1, (max(h.bit_count() for h, _ in group)+63)//64)
                    if gpu is None or gpu.words != words:
                        if gpu is not None:
                            gpu.close()
                            gpu = None
                        kernel_type = {13: TwoCenterKernel, 14: Fork14Kernel,
                                       15: Fork15Kernel, 16: Fork15Kernel}[self.k]
                        penalties = {49: 22, 65: 0 if self.k >= 15 else 30, 85: 38, 95: 38}
                        kernel = kernel_type(small+wide, self.periods, penalties)
                        gpu = Cuda(words, len(tail), words*64, nvrtc, len(wide),
                                   packed=True, kernel_path=kernel)
                    answer, count = self.solve_group(
                        gpu, length, batch, small, wide, group, domains, masks, collect)
                    nodes += count
                    if answer is not None:
                        return answer
                    prefixes += len(group)*len(domains[Q49])
                    done += len(group)
                    if checkpoint:
                        temp = checkpoint.with_name(checkpoint.name + ".tmp")
                        saved = {"search": signature, "roots": done, "solutions": collect}
                        temp.write_text(json.dumps(saved), encoding="utf-8")
                        temp.replace(checkpoint)
                    print(f"{prefixes}/{total} prefixes checked, {nodes:,} states this run, "
                          f"{time.monotonic()-started:.1f} s", flush=True)
            if skip or prefixes != total:
                raise RuntimeError("incomplete search")
            return None
        finally:
            if gpu is not None:
                gpu.close()


def main(k):
    solver = JointSearch(k)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("length", type=int)
    parser.add_argument("--audit", action="store_true", help="check the search setup without running CUDA")
    parser.add_argument("--list-optima", action="store_true",
                        help="list normalized solutions with both endpoints free at a known maximum")
    parser.add_argument("--batch", type=int, default=16384 if k >= 14 else 32768)
    parser.add_argument("--group", type=int, default=2)
    parser.add_argument("--checkpoint", type=Path, help="save or resume completed groups")
    parser.add_argument("--nvrtc")
    args = parser.parse_args()
    if not 1 <= args.length <= 1024 or not 1 <= args.batch <= 65536 or not 1 <= args.group <= 128:
        parser.error("length must be 1..1024, batch 1..65536, group 1..128")
    if args.audit or args.list_optima:
        if k == 13:
            length, expected = audit_witness_13()
        else:
            from centers import two_centers
            pairs, bounds, _ = two_centers()
            if args.list_optima and k in bounds:
                parser.error("--list-optima requires a proven maximum")
            length, expected = pairs[k]
            start, d = nearby_pair(centers(expected))
            print(f"Verified the stored example of length {length}, start {start}, centers 0 and {d}.")
        if args.list_optima and args.length != length:
            parser.error(f"--list-optima requires the proven maximum of {length}")
    if args.audit:
        solver.audit(args.length, (-1, args.length) if args.list_optima else (-1,))
        return
    if args.checkpoint:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    collect = [] if args.list_optima else None
    row = solver.search(args.length, args.batch, args.group, args.nvrtc, args.checkpoint, collect)
    if collect is not None:
        if expected not in collect or len(set(map(tuple, collect))) != len(collect):
            raise RuntimeError("missing stored solution or duplicate solution")
        print(f"Normalized solutions with both boundaries free: {len(collect)}")
        for phases in collect:
            print(*phases)
    elif row is None:
        print(f"C_2({k}) < {args.length}")
    else:
        length = args.length
        while any((length-a) % q in (0, 2*i) for a, (q, i) in zip(row, solver.specs)):
            length += 1
        check_run(k, length, row)
        print(f"C_2({k}) >= {length}, phases:", *row)
