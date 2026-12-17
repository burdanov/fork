"""Extend each placement in a search pool by one fork, on CPU."""

import argparse
from pathlib import Path
import sys

from check_extension import RECORDS, parameters, read_records, solver


def extend(missing, width, periods, gaps, minimum=1):
    """Best run of length >= minimum inside a finite window, adding two passes.

    All coordinates, including the returned phases, are relative to its left edge.
    """
    best = minimum - 1
    result = None
    holes = []
    while missing:
        bit = missing & -missing
        holes.append(bit.bit_length() - 1)
        missing ^= bit
    n = len(holes)
    for i in range(n + 1):
        start = 0 if i == 0 else holes[i - 1] + 1
        if width - start <= best:
            break
        # If at most two holes remain, one tooth of each pass is enough.
        if n - i <= 2:
            phases = tuple(x % q for x, q in zip(holes[i:] + [0, 0], periods))
            return width - start, start, phases
        # One of the two passes must hit the first hole. For each of its
        # four possible assignments, the first hole it misses forces the other.
        for j in (0, 1):
            p, q = periods[j], periods[1 - j]
            d, e = gaps[j], gaps[1 - j]
            for a in (holes[i] % p, (holes[i] - d) % p):
                r = i + 1
                while r < n and (holes[r] - a) % p in (0, d):
                    r += 1
                x = holes[r] if r < n else 0
                for b in (x % q, (x - e) % q):
                    t = r + 1
                    while t < n and ((holes[t] - a) % p in (0, d)
                                     or (holes[t] - b) % q in (0, e)):
                        t += 1
                    span = (holes[t] if t < n else width) - start
                    if span > best:
                        best = span
                        result = span, start, ((a, b) if j == 0 else (b, a))
                        if best == width - start:
                            return result
    return result


def search(k, paths, margin, records):
    periods, gaps = parameters(k + 1)
    bound = records.get(k + 1, (0, ()))[0]
    tables = []
    max_width = count = 0
    for path in paths:
        with path.open(encoding="utf-8") as file:
            for line, text in enumerate(file, 1):
                if not text.strip():
                    continue
                length, h, *phases = map(int, text.split())
                if not (1 <= length <= 8192 and len(phases) == 2 * k
                        and all(0 <= a < p for a, p in zip(phases, periods))):
                    raise ValueError(f"{path}:{line}: invalid placement")
                width = length + 2 * margin
                if width > max_width:
                    max_width = max(width, 2 * max_width)
                    tables = [[solver.hits(max_width, p, d, (a + margin) % p)
                               for a in range(p)]
                              for p, d in zip(periods[:-2], gaps[:-2])]
                missing = (1 << width) - 1
                for table, a in zip(tables, phases):
                    missing &= ~table[a]
                if ((missing >> margin) & ((1 << length) - 1)).bit_count() != h:
                    raise ValueError(f"{path}:{line}: incorrect hole count")
                count += 1
                match = extend(missing, width, periods[-2:], gaps[-2:], bound + 1)
                if match is None:
                    continue
                span, start, new = match
                row = [(a + margin - start) % p for a, p in zip(phases, periods)]
                row.extend((a - start) % p for a, p in zip(new, periods[-2:]))
                if not solver.valid_cover(row, span, periods, gaps, "free"):
                    raise RuntimeError("cover verification failed")
                bound = span
                print(k + 1, span, *row, flush=True)
    print(f"Checked {count} placements, M({k + 1}) >= {bound}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forks", type=int, choices=range(13, 32), help="fork count in the pool")
    parser.add_argument("pools", nargs="+", type=Path, help="rows: length holes phases...")
    parser.add_argument("--margin", type=int, default=128, help="extra cells on either side")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--records", type=Path, default=RECORDS)
    options.add_argument("--best", action="store_true",
                         help="start from zero to show the best run even below the current record")
    args = parser.parse_args()
    if not 0 <= args.margin <= 8192:
        parser.error("margin must be between 0 and 8192")
    search(args.forks, args.pools, args.margin, {} if args.best else read_records(args.records))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(str(error))
