"""Check whether 3 whole-fork centers can keep selected phases of the 808 record."""
import argparse
from itertools import product
import time

from centers import centers, check_run, examples, passes
from check_two import Cuda, hits, search_partition
from check_two_joint import Fork14Kernel


SPECS = passes(14)
P, G = zip(*[(q, 2*i) for q, i in SPECS])
LENGTH = 808
PREFIX = {5: 0, 7: 2, 25: 6, 35: 24, 49: 15}
BASE5, BASE7 = (PREFIX[35]+6) % 5, (PREFIX[35]+6) % 7


def boxes(c):
    """The center of 35 is B. The alternative C has residue c modulo 5."""
    domains = [list(range(q)) for q in P]
    for q, i in ((65, 11), (85, 14)):
        domains[P.index(q)] = [a for a in range(q) if (a+i) % 5 in (BASE5, c)]
    # 55 belongs to B, so 77 can use C with any phase.
    domains[P.index(55)] = [a for a in range(55) if (a+9) % 5 == BASE5]
    yield domains
    if c == BASE5:
        return
    # 55 belongs to C. Then 77 can use B, or C if compatible modulo 11.
    for a in range(55):
        if (a+9) % 5 == c:
            child = domains.copy()
            child[P.index(55)] = [a]
            child[P.index(77)] = [b for b in range(77) if (b+13) % 7 == BASE7
                                  or (b+13-a-9) % 11 == 0]
            yield child


def audit():
    # Test the boxes against all 2^4 assignments of 55, 65, 77, 85 to B or C.
    length, phases = examples()[14]
    check_run(14, length, phases)
    if length != LENGTH or any(phases[P.index(q)] != a for q, a in PREFIX.items()):
        raise ValueError("the stored 808 witness has changed")
    if len(centers(phases)) != 4 or len(centers(phases, True)) != 3:
        raise ValueError("unexpected center counts")
    if (PREFIX[25]+4) % 5 != BASE5 or (PREFIX[49]+8) % 7 != BASE7:
        raise ValueError("incompatible fixed residues")
    for c in range(5):
        allowed = set()
        for u, v in product(range(55), range(77)):
            for s, t in product(range(2), repeat=2):
                if (u+9) % 5 != (BASE5, c)[s] or (not t and (v+13) % 7 != BASE7):
                    continue
                if s != t or (u+9-v-13) % 11 == 0:
                    allowed.add((u, v))
        actual = set()
        for d in boxes(c):
            pairs = set(product(d[P.index(55)], d[P.index(77)]))
            if actual & pairs:
                raise ValueError("duplicate phase pair")
            actual |= pairs
            for q, i in ((65, 11), (85, 14)):
                expected = {(z-i) % q for b in (BASE5, c) for z in range(b, q, 5)}
                if set(d[P.index(q)]) != expected:
                    raise ValueError(f"wrong domain for {q}")
        if actual != allowed:
            raise ValueError(f"phase pair mismatch at C mod 5 = {c}")
    print("All five choices of C mod 5 and all 55, 65, 77, 85 domains verified.", flush=True)


def search(batch, nvrtc):
    fixed = [P.index(q) for q in PREFIX]
    row = tuple(PREFIX.values())
    masks = [{a: hits(LENGTH, q, g, a) for a in range(q)} for q, g in zip(P, G)]
    h = (1 << LENGTH)-1
    for j, a in zip(fixed, row):
        h &= ~masks[j][a]
    words = (h.bit_count()+63)//64
    total = 0
    started = time.monotonic()
    tail = [j for j in range(len(P)) if j not in fixed]
    # The same order works even when the 77 domain shrinks.
    small = [j for j in tail if P[j] <= 65 or P[j] == 85]
    wide = [j for j in tail if j not in small]
    kernel = Fork14Kernel(small+wide, P, {55: 26, 65: 30, 77: 32, 85: 38})
    gpu = Cuda(words, len(tail), words*64, nvrtc, len(wide), packed=True, kernel_path=kernel)
    try:
        for c in range(5):
            count = 0
            for d in boxes(c):
                a, n = search_partition(gpu, LENGTH, P, G, fixed, small, wide, [(h, row)],
                                        d, masks, batch, "free")
                gpu.clear()
                count += n
                if a is not None:
                    if len(centers(a)) > 3 or any(a[P.index(q)] != x for q, x in PREFIX.items()):
                        raise RuntimeError("unexpected solution")
                    print("Solution:", *a, flush=True)
                    return a
            total += count
            print(f"C mod 5 = {c}: {count:,} states, {time.monotonic()-started:.1f} s", flush=True)
        print(f"No covering at 808 for the fixed phases ({total:,} states).")
    finally:
        gpu.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="verify the domains without CUDA")
    parser.add_argument("--batch", type=int, default=16384)
    parser.add_argument("--nvrtc")
    args = parser.parse_args()
    if not 1 <= args.batch <= 65536:
        parser.error("batch must be in 1..65536")
    audit()
    if not args.audit:
        search(args.batch, args.nvrtc)


if __name__ == "__main__":
    main()
