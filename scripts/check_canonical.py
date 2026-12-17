"""Exhaustively check the five-pass reduction on CPU, without CUDA."""

from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "cuda"))
from fork_cuda import canonical_roots


FIXED = (0, 1, 7, 10, 15)
PERIODS = (5, 7, 25, 35, 49)
GAPS = (2, 2, 8, 12, 16)
PERIOD = 1225
ALL = (1 << PERIOD) - 1


def configurations(left):
    phases = [None] * 16
    masks = [None] * 16
    for i, p, d in zip(FIXED, PERIODS, GAPS):
        phases[i] = [a for a in range(p) if not left or (-1 - a) % p not in (0, d)]
        masks[i] = [sum(1 << x for x in range(PERIOD) if (x - a) % p in (0, d))
                    for a in range(p)]
    roots = canonical_roots(PERIOD, FIXED, phases, masks)
    return roots, [masks[i] for i in FIXED]


def main():
    unrestricted, masks = configurations(False)
    anchored, _ = configurations(True)
    # Check every translation of the phase pair (0,0) simultaneously.
    # The unrestricted set of covered masks must be closed under unit shift,
    # even when the representative of an isolated residue modulo 35 changes.
    covers = {ALL ^ holes for holes, _ in unrestricted}
    for cover in covers:
        shifted = ((cover << 1) & ALL) | (cover >> (PERIOD - 1))
        if shifted not in covers:
            raise RuntimeError("translation failed")
    if {ALL ^ h for h, _ in anchored} != {c for c in covers if not (c >> (PERIOD - 1))}:
        raise RuntimeError("left anchor dropped a canonical covering")
    if len(anchored) != 15132:
        raise RuntimeError("unexpected number of anchored configurations")

    # By CRT, translate a5 and a7 to zero. Test the original configuration
    # and its image under x -> 2-x (which preserves both short passes).
    base = masks[0][0] | masks[1][0]
    choices = [set() for _ in range(3)]
    for _, (x, y, *tail) in unrestricted:
        if x == y == 0:
            for pool, a in zip(choices, tail):
                pool.add(a)
    replacements = []
    for table, pool in zip(masks[2:], choices):
        replacements.append([next((table[b] for b in pool if not hit & ~(base | table[b])), None)
                             for hit in table])
    total = 0
    for u, v, w in product(range(25), range(35), range(49)):
        for abc in ((u, v, w), ((2-u-8) % 25, (2-v-12) % 35, (2-w-16) % 49)):
            new = [table[a] for table, a in zip(replacements, abc)]
            if None not in new and (base | new[0] | new[1] | new[2]) in covers:
                break
        else:
            raise RuntimeError(f"no dominating configuration for {(u, v, w)}")
        total += 1
    print(f"Verified {total} configurations up to translation over the full period {PERIOD}.")
    print(f"Left-anchored roots: {len(anchored)}.")


if __name__ == "__main__":
    main()
