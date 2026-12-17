"""Recheck the common-center maximum using only prime passes (CUDA and NVRTC)."""
import argparse
import sys
import time

from centers import ROOT, passes, prime, common, check_run

sys.path.insert(0, str(ROOT / 'src' / 'cuda'))
from fork_cuda import Cuda, base_configurations, hits, search_partition


def search(k, length, batch, nvrtc):
    periods, gaps = zip(*[(p, 2*i) for p, i in passes(k) if prime(p)])
    # Prime phases are independent by CRT. Any maximal run can be translated
    # to start at zero with cell -1 uncovered.
    allowed = [[a for a in range(p) if (-1-a) % p not in (0, g)]
               for p, g in zip(periods, gaps)]
    masks = [{a: hits(length, p, g, a) for a in choices}
             for p, g, choices in zip(periods, gaps, allowed)]
    fixed = list(range(4))
    tail = range(4, len(periods))
    small = [j for j in tail if len(allowed[j]) <= 64]
    wide = [j for j in tail if len(allowed[j]) > 64]
    roots = base_configurations(length, fixed, allowed, masks)
    roots.reverse()
    nodes = 0
    gpu = None
    try:
        for i in range(0, len(roots), 128):
            group = roots[i:i+128]
            words = max(1, (max(h.bit_count() for h, _ in group) + 63) // 64)
            if gpu is None or gpu.words != words:
                if gpu is not None:
                    gpu.close()
                    gpu = None
                gpu = Cuda(words, len(tail), 64*words, nvrtc, len(wide), packed=True)
            answer, count = search_partition(gpu, length, periods, gaps, fixed,
                                             small, wide, group, allowed, masks,
                                             batch, "left")
            nodes += count
            gpu.clear()
            print(f"{i+len(group)}/{len(roots)} roots visited, {nodes:,} states", flush=True)
            if answer is not None:
                return answer
        return None
    finally:
        if gpu is not None:
            gpu.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("k", type=int, choices=range(4, 17))
    parser.add_argument("--batch", type=int, default=32768)
    parser.add_argument("--nvrtc")
    args = parser.parse_args()
    if not 1 <= args.batch <= 65536:
        parser.error("--batch must be in 1..65536")
    start = time.monotonic()
    for line in (ROOT / 'data' / 'common_center.txt').read_text().splitlines():
        k, length, *phases = map(int, line.split())
        if k != args.k:
            continue
        t, _, full = common(k, phases)
        check_run(k, length, full)
        print(f"Verified length {length} at center {t}. Searching for {length+1}.", flush=True)
        other = search(k, length+1, args.batch, args.nvrtc)
        if other is not None:
            raise SystemExit(f"Found a longer run with prime phases {other}")
        print(f"Exact C({k}) = {length} ({time.monotonic()-start:.2f} s)")
        return
    raise SystemExit("Missing common-center witness")


if __name__ == "__main__":
    main()
