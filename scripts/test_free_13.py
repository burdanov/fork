"""Cross-check the free M(13) CUDA kernel against small exact covering problems."""
import argparse
from functools import lru_cache
import random

import check_free_13 as solver


def scalar(problem, index, domain):
    """Cover a chosen hole by one of its possible passes. No weight bounds."""
    tail = problem.small + solver.WIDE
    support = [[] for _ in range(problem.length)]
    for j in tail:
        q, gap = solver.PERIODS[j], solver.GAPS[j]
        for a in domain[j]:
            cells = [x for x in range(problem.length) if (x-a) % q in (0, gap)]
            hits = sum(1 << x for x in cells)
            for x in cells:
                support[x].append((1 << j, hits))

    @lru_cache(maxsize=25000)
    def visit(holes, active):
        if not holes:
            return True
        bits = holes
        fewest = None
        while bits:
            cell = bits & -bits
            bits ^= cell
            options = [(bit, hits) for bit, hits in support[cell.bit_length()-1] if active & bit]
            if not options:
                return False
            if fewest is None or len(options) < len(fewest):
                fewest = options
                if len(fewest) == 1:
                    break
        return any(visit(holes & ~hits, active ^ bit) for bit, hits in fewest)

    result = visit(problem.rows[index][0], sum(1 << j for j in tail))
    visit.cache_clear()
    return result


def compare(gpu, problem, index, domain):
    expected = scalar(problem, index, domain)
    try:
        witness, nodes = solver.cuda.search_partition(
            gpu, problem.length, solver.PERIODS, solver.GAPS,
            problem.fixed, problem.small, solver.WIDE, problem.children(index),
            domain, problem.hits, 256, "left")
    finally:
        gpu.clear()
    if (witness is not None) != expected:
        raise RuntimeError(f"CUDA mismatch for {problem.length}, root {index}, {domain}")
    if witness is not None:
        problem.check(index, witness)
        if not all(a in domain[j] for j,a in enumerate(witness)):
            raise RuntimeError("witness outside restricted domains")
    return int(expected), nodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvrtc")
    args = parser.parse_args()
    rng = random.Random(675)
    control = solver.PivotProblem(674)
    root, witness = control.control()
    prefix = control.rows[root][1]
    gpu = solver.device(args.nvrtc, control)
    total = yes = visited = 0
    try:
        for length in (674, 675, 420, 312):
            problem = solver.PivotProblem(length)
            target = next(i for i,(_,p) in enumerate(problem.rows) if p == prefix)
            for trial in range(32):
                index = target if trial < 16 or trial >= 24 else rng.randrange(len(problem.rows))
                domain = problem.options(problem.rows[index][1])
                tail = problem.small + solver.WIDE
                # Plant the known assignment in some cases. In others,
                # perturb a pass or choose entirely independent lists.
                drop = rng.choice(tail) if 8 <= trial < 16 or trial >= 28 else None
                wide = solver.WIDE[trial % len(solver.WIDE)] if trial >= 24 else None
                for j in tail:
                    choices = domain[j].copy()
                    if j == drop:
                        choices.remove(witness[j])
                    options = choices if j == wide else rng.sample(choices, min(len(choices), rng.randint(2, 6)))
                    if index == target and j != drop and witness[j] not in options:
                        options.append(witness[j])
                    rng.shuffle(options)
                    domain[j] = options
                positive, nodes = compare(gpu, problem, index, domain)
                yes += positive
                total += 1
                visited += nodes
    finally:
        gpu.close()
    if not 0 < yes < total:
        raise RuntimeError("incomplete test coverage")
    print(f"{total} matches, {yes} YES, {total-yes} NO, {visited} CUDA states.")


if __name__ == "__main__":
    main()
