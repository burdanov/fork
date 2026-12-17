"""Exact two-center search for 8..12 forks on an NVIDIA GPU (CUDA and NVRTC)."""
import argparse
import sys
import time
from itertools import product

from centers import ROOT, centers, check_run, examples, passes

sys.path.insert(0, str(ROOT / 'src' / 'cuda'))
from fork_cuda import Cuda, base_configurations, hits, search_partition


class TwoCenterKernel:
    """NVRTC source using the same bounds, with a different branching order.

    The general solver fingerprints both its Python and CUDA source in long
    running checkpoints. Keep those files intact and specialize only the
    two-center build in memory. Cuda reads the name and bytes of this source.
    """
    name = "two_centers.cu"

    def __init__(self, tail, periods, penalties=None):
        if penalties is None:
            penalties = {55: 30, 65: 30}
        self.penalty = {i: penalties[periods[j]] for i, j in enumerate(tail)
                        if periods[j] in penalties}

    def read_bytes(self):
        source = (ROOT / 'src' / 'cuda' / 'fork_cuda.cu').read_text(encoding="utf-8")
        # A forced phase still wins. The true child count stays in branch.
        delay = " ".join(f"if (p == {i}) val += {cost};" for i, cost in self.penalty.items())
        changes = [
            ("int branch = 97, chosenPass = -1;",
             "int branch = 97, chosenPass = -1, merit = 9999;"),
            ("if (size < branch) {",
             f"""int val = size;
                if (size > 1) {{ {delay} }}
                if (val < merit) {{
                    merit = val;"""),
        ]
        for before, after in changes:
            if source.count(before) != 1:
                raise RuntimeError("CUDA source changed, rerun with --standard-order")
            source = source.replace(before, after)
        return source.encode("utf-8")


def partitions(length, periods, allowed, masks, fixed, exhaustive=False):
    """Fix the composite center mod 5 and enumerate its lifts mod 35.

    The two-center normal form is proved in docs/centers.md. Only the
    composite passes have shared factors within their group. Through k=12
    they share 5 with 35 (25,55,65), or 7 with 35 (49).
    """
    p5, p7, _, p35, p49 = fixed
    for b in (2, 3, 0, 1, 4):
        domains = allowed.copy()
        for j, q in enumerate(periods):
            if q > 5 and q % 5 == 0:
                domains[j] = [a for a in allowed[j] if (a + j//2 + 1) % 5 == b]
        # Before anchoring, separate the centers modulo 5 and 7 and use
        # reflection to take the difference modulo 5 in {1,2}.
        domains[p5] = [x for x in allowed[p5] if (b-x-1) % 5 in (1, 2)]
        if not domains[p5]:
            continue
        roots = []
        for a in domains[p35]:
            current = domains.copy()
            current[p35] = [a]
            current[p7] = [x for x in allowed[p7] if (a+6-x-1) % 7 != 0]
            current[p49] = [v for v in allowed[p49] if (v+8-a-6) % 7 == 0]
            # With a35 fixed these five domains are independent. In
            # particular dominance pruning cannot change the tail domains.
            if exhaustive:
                for row in product(*(current[j] for j in fixed)):
                    holes = (1 << length) - 1
                    for j, phase in zip(fixed, row):
                        holes &= ~masks[j][phase]
                    roots.append((holes, row))
            else:
                roots.extend(base_configurations(length, fixed, current, masks))
        if roots:
            roots.sort(key=lambda root: root[0].bit_count())
            yield b, domains, roots


def alternatives(group, domains, fixed, tail, answer):
    """Disjoint Cartesian boxes containing every choice except answer."""
    prefix = tuple(answer[j] for j in fixed)
    other_roots = [r for r in group if r[1] != prefix]
    if other_roots:
        yield other_roots, domains
    root = [r for r in group if r[1] == prefix]
    if len(root) != 1:
        raise RuntimeError("expected a unique matching prefix")
    # Start from the original domains, not those pruned by the decision
    # solver. An alternative may have been dominated by the solution.
    prior = domains.copy()
    for j in tail:
        if answer[j] not in prior[j]:
            raise RuntimeError("phase outside the current search box")
        if len(prior[j]) > 1:
            child = prior.copy()
            child[j] = [a for a in prior[j] if a != answer[j]]
            yield root, child
        prior[j] = [answer[j]]


def search(k, length, island=False, batch=32768, nvrtc=None, group_size=32,
           standard_order=False, collect=None):
    if not 8 <= k <= 12 or not 1 <= length <= 576:
        raise ValueError("supported range: k=8..12, length=1..576")
    periods, gaps = zip(*[(p, 2*i) for p, i in passes(k)])
    edges = (-1, length) if island else (-1,)
    allowed = [[a for a in range(p) if all((x-a) % p not in (0, g) for x in edges)]
               for p, g in zip(periods, gaps)]
    masks = [{a: hits(length, p, g, a) for a in choices}
             for p, g, choices in zip(periods, gaps, allowed)]
    fixed = [periods.index(q) for q in (5, 7, 25, 35, 49)]
    tail = [j for j in range(len(periods)) if j not in fixed]
    gpu = None
    start = time.monotonic()
    nodes = nroots = 0
    try:
        for b, domains, roots in partitions(length, periods, allowed, masks, fixed, collect is not None):
            small = [j for j in tail if len(domains[j]) <= 64]
            wide = [j for j in tail if len(domains[j]) > 64]
            for i in range(0, len(roots), group_size):
                group = roots[i:i+group_size]
                words = max(1, (max(h.bit_count() for h, _ in group) + 63) // 64)
                if gpu is None or gpu.words != words:
                    if gpu is not None:
                        gpu.close()
                        gpu = None
                    kernel = None if standard_order or k < 9 else TwoCenterKernel(small + wide, periods)
                    gpu = Cuda(words, len(tail), 64*words, nvrtc, len(wide),
                               packed=True, kernel_path=kernel)
                pending = [(group, domains)]
                while pending:
                    subset, choices = pending.pop()
                    answer, count = search_partition(
                        gpu, length, periods, gaps, fixed, small, wide, subset,
                        choices, masks, batch, "both" if island else "left")
                    nodes += count
                    gpu.clear()
                    if answer is None:
                        continue
                    if len(centers(answer)) > 2:
                        raise RuntimeError("two-center reconstruction failed")
                    if collect is None:
                        return answer
                    collect.append(answer)
                    print("Solution:", *answer, flush=True)
                    pending.extend(alternatives(subset, choices, fixed, tail, answer))
                nroots += len(group)
                print(f"b={b} roots excluded or enumerated={nroots} states={nodes:,} "
                      f"{time.monotonic()-start:.2f}s", flush=True)
        return None
    finally:
        if gpu is not None:
            gpu.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("k", type=int, choices=range(8, 13))
    parser.add_argument("length", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list-optima", action="store_true",
                      help="list normalized solutions at the known two-center maximum")
    mode.add_argument("--island", action="store_true",
                        help="only at the known unrestricted maximum, require both edges free")
    parser.add_argument("--batch", type=int, default=32768)
    parser.add_argument("--group", type=int, default=32)
    parser.add_argument("--standard-order", action="store_true",
                        help="use the original CUDA branching order for comparison")
    parser.add_argument("--nvrtc")
    args = parser.parse_args()
    if not 1 <= args.batch <= 65536 or not 1 <= args.group <= 1024:
        parser.error("--batch must be in 1..65536 and --group in 1..1024")
    if not 1 <= args.length <= 576:
        parser.error("length must be in 1..576")
    if args.island:
        length, phases = examples()[args.k]
        check_run(args.k, length, phases)
        if args.length != length:
            parser.error("--island requires length equal to the proven M(k)")
        print(f"Using the earlier upper bound M({args.k}) <= {length}.", flush=True)
    if args.list_optima:
        rows = [list(map(int, row.split())) for row in
                (ROOT / 'data' / 'two_centers.txt').read_text().splitlines()]
        length, *phases = next(row[1:] for row in rows if row[0] == args.k)
        check_run(args.k, length, phases)
        if args.length != length:
            parser.error("--list-optima requires the proven two-center maximum")
        answers = []
        search(args.k, length, True, args.batch, args.nvrtc, args.group,
               args.standard_order, answers)
        if not answers or len(set(map(tuple, answers))) != len(answers):
            raise RuntimeError("empty or duplicated solution list")
        for a in answers:
            check_run(args.k, length, a)
        print(f"{len(answers)} normalized optima before reflection")
        return
    result = search(args.k, args.length, args.island, args.batch, args.nvrtc, args.group,
                    args.standard_order)
    if result is None:
        print(f"C_2({args.k}) < {args.length}")
    else:
        print(f"C_2({args.k}) >= {args.length}, phases:", *result)


if __name__ == "__main__":
    main()
