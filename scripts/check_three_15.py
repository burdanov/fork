"""Try to preserve seven phases of a 934-cell record using at most three centers.

Relax all restrictions except the residues modulo 5 and 7 forced by the
prescribed phases. In this relaxation each of 55, 65, 77, 85 and 91 is
independent. If it has the same center modulo p as the pass p, it is
redundant. Replacing it by any allowed phase therefore loses no coverage.
No condition is imposed on the two neighboring cells.
"""
import argparse
from pathlib import Path
import time

from centers import ROOT, check_run, examples, passes
from check_two import Cuda, hits, search_partition
from check_two_joint import Fork15Kernel


SPECS = passes(15)
PERIODS, GAPS = zip(*[(q, 2*i) for q, i in SPECS])
LENGTH = 934
FIXED = (5, 7, 11, 13, 25, 35, 49)


def seeds():
    length, first = examples()[15]
    k, other, *second = map(int, (ROOT / 'data/alternative_15.txt').read_text().split())
    if k != 15 or length != other or length != LENGTH:
        raise ValueError("the two records must have length 934")
    return {"A": first, "B": second}


def setup(phases):
    check_run(15, LENGTH, phases)
    fixed = [PERIODS.index(q) for q in FIXED]
    row = tuple(phases[j] for j in fixed)
    residue = {q: a+(q+1)//6 for q, a in zip(FIXED, row)}
    domains = [list(range(q)) for q in PERIODS]
    for p, fixed_multiples, tail in ((5, (25, 35), (55, 65, 85)), (7, (35, 49), (77, 91))):
        available = {residue[q] % p for q in fixed_multiples}
        if len(available | {residue[p] % p}) != 3:
            raise ValueError(f"prefix does not specify three residues mod {p}")
        for q in tail:
            j = PERIODS.index(q)
            domains[j] = [a for a in range(q) if (a+SPECS[j][1]) % p in available]
            if len(domains[j]) != 2*q//p:
                raise ValueError("wrong number of allowed lifts")
            # Verify the redundancy argument over the whole period.
            for x in range(q):
                if (6*(x-residue[p])) % p in (1, p-1):
                    continue
                for a in range(q):
                    if (a+SPECS[j][1]-residue[p]) % p == 0 and (x-a) % q in (0, GAPS[j]):
                        raise ValueError("period not covered by its prime divisor")
    masks = [{a: hits(LENGTH, q, d, a) for a in range(q)} for q, d in zip(PERIODS, GAPS)]
    holes = (1 << LENGTH)-1
    for j in fixed:
        holes &= ~masks[j][phases[j]]
    for x in range(LENGTH):
        covered = any(6*(x-residue[q]) % q in (1, q-1) for q in FIXED)
        if bool((holes >> x) & 1) == covered:
            raise ValueError("inconsistent root")
    return fixed, row, holes, domains, masks


def search(fixed, row, holes, domains, masks, nvrtc):
    tail = [j for j in range(len(PERIODS)) if j not in fixed]
    small = [j for j in tail if len(domains[j]) <= 64]
    wide = [j for j in tail if len(domains[j]) > 64]
    kernel = Fork15Kernel(small + wide, PERIODS, {55: 12, 65: 15, 77: 15, 85: 20, 91: 18})
    words = (holes.bit_count()+63)//64
    gpu = Cuda(words, len(tail), words*64, nvrtc, len(wide), packed=True, kernel_path=kernel)
    try:
        answer, count = search_partition(
            gpu, LENGTH, PERIODS, GAPS, fixed, small, wide, [(holes, row)], domains,
            masks, 32768, "free")
    finally:
        gpu.close()
    if answer is not None:
        if tuple(answer[j] for j in fixed) != row or any(answer[j] not in domains[j] for j in tail):
            raise RuntimeError("assignment outside the requested domains")
    return answer, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=["A", "B"])
    parser.add_argument("--audit", action="store_true", help="check the reductions only, without CUDA")
    parser.add_argument("--nvrtc", type=Path)
    args = parser.parse_args()
    for name, phases in seeds().items():
        if args.family and args.family != name:
            continue
        task = setup(phases)
        print(f"Family {name}, phases {task[1]} in order {FIXED}, {task[2].bit_count()} holes.", flush=True)
        if not args.audit:
            t = time.monotonic()
            answer, count = search(*task, args.nvrtc)
            print(f"{count:,} states in {time.monotonic()-t:.2f} s", flush=True)
            if answer is None:
                print(f"No three-center cover with these seven phases in family {name}.", flush=True)
            else:
                print("Relaxed solution, check the remaining congruences:", *answer, flush=True)


if __name__ == "__main__":
    main()
