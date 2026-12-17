"""Search for longer fork coverings by repairing shifted intervals on CUDA."""

import argparse
from array import array
import ctypes as ct
from pathlib import Path
import random
import time

from fork_cuda import Cuda, INT, PTR, SIZE, checked, hits, valid_cover


RECORDS = Path(__file__).resolve().parents[2] / "data" / "lower_bounds.txt"
BATCH = 1344
MAX_LENGTH = 8192
MARGIN = 220


def parameters(k):
    periods = [6 * i + sign for i in range(1, k + 1) for sign in (-1, 1)]
    gaps = [2 * i for i in range(1, k + 1) for _ in range(2)]
    return periods, gaps


def read_records(path):
    records = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        k, length, *phases = map(int, line.split())
        if not 13 <= k <= 32 or not 1 <= length <= MAX_LENGTH:
            raise ValueError(f"{path}:{number}: unsupported fork count or length")
        periods, gaps = parameters(k)
        if not valid_cover(phases, length, periods, gaps, "free"):
            raise ValueError(f"{path}:{number}: invalid covering")
        if k not in records or length > records[k][0]:
            records[k] = length, tuple(phases)
    if not records:
        raise ValueError(f"{path}: no coverings")
    return records


class Coverage:
    """Check returned hole counts and capture long runs on either side of a hole."""

    def __init__(self, periods, gaps):
        self.periods = periods
        self.tables = [
            [hits(MAX_LENGTH + 2 * MARGIN, p, d, (a + MARGIN) % p) for a in range(p)]
            for p, d in zip(periods, gaps)
        ]

    def covered(self, phases):
        covered = 0
        for table, a in zip(self.tables, phases):
            covered |= table[a]
        return covered

    def project(self, records, k, target, rng):
        # Drop the extra passes from longer covers. Keep windows with the fewest
        # holes, including some starts just beyond either end of the old run.
        seeds = []
        window = (1 << target) - 1
        for other in range(k + 1, k + 6):
            if other not in records:
                continue
            length, phases = records[other]
            if length < target:
                continue
            missing = ~self.covered(phases)
            starts = range(-60, length - target + 61)
            ranked = sorted((((missing >> (MARGIN + offset)) & window).bit_count(),
                             rng.random(), offset) for offset in starts)
            for _, _, offset in ranked[:60]:
                seeds.append(tuple((a - offset) % p for a, p in zip(phases, self.periods)))
        return seeds

    def longest(self, phases, length, missing):
        width = length + 2 * MARGIN
        holes = ((1 << width) - 1) & ~self.covered(phases)
        inner = (holes >> MARGIN) & ((1 << length) - 1)
        actual = inner.bit_count()
        if actual != missing:
            raise ValueError(f"GPU reported {missing} holes, counted {actual}")

        # A sentinel closes the last run even if the right margin is covered.
        holes |= 1 << width
        start = 0
        # A run inside the window has at least floor(length / (missing + 1))
        # cells. When this exceeds either margin, only the closest hole on
        # each side can affect the answer.
        if length // (missing + 1) > MARGIN:
            start = (holes & ((1 << MARGIN) - 1)).bit_length()
            right = holes >> (length + MARGIN)
            holes = (inner << MARGIN) | ((right & -right) << (length + MARGIN))
        best_start = longest = 0
        while holes:
            bit = holes & -holes
            end = bit.bit_length() - 1
            if end - start > longest:
                longest, best_start = end - start, start
            start = end + 1
            holes ^= bit
        shift = best_start - MARGIN
        return min(longest, MAX_LENGTH), tuple((a - shift) % p for a, p in zip(phases, self.periods))


def launch(gpu, initial, result, starts, length, steps, seed, returned, *,
           explore=False, protect=False):
    if not 1 <= length <= gpu.length or len(starts) != len(returned) + BATCH:
        raise ValueError("invalid CUDA search window or candidate batch")
    if explore and length > 2048:
        raise ValueError("exploratory walks support at most 2048 cells")
    if explore and protect:
        raise ValueError("exploration and protective moves are separate search modes")
    checked(gpu.driver.cuMemcpyHtoD_v2, initial, PTR(starts.buffer_info()[0]),
            SIZE(len(starts) * starts.itemsize))
    mode = 2 if protect else int(explore)
    args = [initial, result, INT(length), INT(steps), ct.c_uint32(seed), INT(mode)]
    pointers = (PTR * len(args))(*(ct.cast(ct.byref(a), PTR) for a in args))
    # One uint16 count/age pair and one byte for the XOR of tooth IDs per cell.
    checked(gpu.driver.cuLaunchKernel, gpu.kernel, BATCH, 1, 1, 32, 1, 1, 3 * length,
            PTR(), pointers, None)
    checked(gpu.driver.cuMemcpyDtoH_v2, PTR(returned.buffer_info()[0]), result,
            SIZE(len(returned) * returned.itemsize))


def candidates(periods, best, pool, near, projected, length, rng):
    # Shift a known run in either direction, exposing new cells near an edge.
    # Other walks restart from a previous attempt with only one hole.
    elite = sorted(pool, key=pool.get, reverse=True)[:500]
    first = max(len(periods) - 32, 6)
    # All periods fit in one byte. Let the warp shift the parent in parallel.
    starts = array("B")
    for i in range(BATCH):
        if projected and i % 3 == 0:
            parent = rng.choice(projected)
            shift = rng.randint(-12, 12)
        elif near and i % 7 == 1:
            parent = rng.choice(near)
            shift = rng.randint(-6, 6)
        else:
            parent = best if i % 5 == 0 else rng.choice(elite)
            margin = pool[parent] - length
            if i % 4 == 0:
                shift = rng.randint(min(0, margin), max(0, margin))
            else:
                extra = rng.randrange(1, rng.choice((6, 20, 45, 95)))
                shift = -extra if i & 1 else margin + extra
        phases = bytearray(parent)
        if i % 4 == 0:
            for _ in range(rng.randint(1, 9)):
                j = rng.randrange(first, len(periods))
                # The mutation is specified in the shifted coordinate system.
                phases[j] = (rng.randrange(periods[j]) + shift) % periods[j]
        starts.frombytes(phases)
        starts.frombytes(shift.to_bytes(2, "little", signed=True))
    return starts


def improve(args, records):
    k = args.forks
    periods, gaps = parameters(k)
    coverage = Coverage(periods, gaps)
    rng = random.Random(args.seed)
    record, best = records[k]
    projected = coverage.project(records, k, record + 1, rng)
    pool = {best: record}
    near = []
    width = 2 * k + 1
    returned = array("i", [0]) * (BATCH * width)
    gpu = Cuda(1, 2 * k, MAX_LENGTH, args.nvrtc, kernel_path=Path(__file__).with_suffix(".cu"))
    try:
        initial = gpu.allocate(BATCH * (2 * k + 2))
        result = gpu.allocate(BATCH * width * returned.itemsize)
        started = time.monotonic()
        rounds = 0
        while time.monotonic() - started < args.seconds and record < MAX_LENGTH:
            # Alternate direct extensions with repairs on shorter intervals.
            offsets = (8, 17, 26, 34, 48, 59) if rounds % 5 == 0 else (
                0, 0, 0, -1, -2, -4, -10, -20, -35, -50, -65, -90, -110)
            length = min(MAX_LENGTH, max(1, record + 1 + rng.choice(offsets)))
            starts = candidates(periods, best, pool, near, projected, length, rng)
            launch(gpu, initial, result, starts, length, args.steps, rng.getrandbits(32), returned,
                   protect=args.protect)
            close = {}
            for i in range(0, len(returned), width):
                missing = returned[i]
                if missing <= 2:
                    close[tuple(returned[i + 1:i + width])] = missing
            for phases, missing in close.items():
                span, normalized = coverage.longest(phases, length, missing)
                if span > record:
                    if not valid_cover(normalized, span, periods, gaps, "free"):
                        raise ValueError("independent witness verification failed")
                    record, best = span, normalized
                    print(k, record, *best, flush=True)
                    near = []
                if span >= record - 160:
                    # The margin can truncate a previously observed longer run.
                    pool[normalized] = max(pool.get(normalized, 0), span)
            if len(pool) > 2500:
                pool = {a: pool[a] for a in sorted(pool, key=pool.get, reverse=True)[:1150]}
            if length >= record:
                near = list(dict.fromkeys(near + [a for a, missing in close.items() if missing == 1]))
                if len(near) > 200:
                    near = rng.sample(near, 200)
            rounds += 1
    finally:
        gpu.close()
    print(f"{rounds * BATCH:,} walks, M({k}) >= {record}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forks", type=int, nargs="?", help="fork count from the records file")
    parser.add_argument("--records", type=Path, default=RECORDS, help="rows: k length phases...")
    parser.add_argument("--verify-only", action="store_true", help="check the records on CPU and exit")
    parser.add_argument("--protect", action="store_true",
                        help="sometimes cover a vulnerable cell before moving its only owner")
    parser.add_argument("--seconds", type=int, default=30, help="search time excluding setup")
    parser.add_argument("--steps", type=int, default=2600, help="maximum moves per walk")
    parser.add_argument("--seed", type=int, default=74213)
    parser.add_argument("--nvrtc", type=Path)
    args = parser.parse_args()
    if args.seconds <= 0 or not 1 <= args.steps <= 20000:
        parser.error("seconds must be positive and steps must be in 1..20000")
    records = read_records(args.records)
    if args.forks is not None and args.forks not in records:
        parser.error("no starting cover for this fork count")
    if args.verify_only:
        for k in sorted(records):
            if args.forks is None or k == args.forks:
                print(f"Verified M({k}) >= {records[k][0]}")
        return
    if args.forks is None:
        parser.error("choose a fork count or use --verify-only")
    improve(args, records)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error))
