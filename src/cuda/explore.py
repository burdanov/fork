"""Repair shifted windows on CUDA using CPU seeds or neighbouring fork counts."""

import argparse
from array import array
from collections import Counter
from functools import lru_cache
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from improve import (BATCH, MAX_LENGTH, RECORDS, Coverage, Cuda, launch, parameters,
                     read_records, valid_cover)


GENERATOR = RECORDS.parents[1] / "build" / ("fork_seeds.exe" if os.name == "nt" else "fork_seeds")
LIMIT = 2048
# The first four periods are pairwise coprime. Recover a representative
# translation from their phases, then compare four more passes relative to it.
MODULUS = 5 * 7 * 11 * 13
CRT = [MODULUS // q * pow(MODULUS // q, -1, q) for q in (5, 7, 11, 13)]


@lru_cache(maxsize=60000)
def family(prefix):
    """Approximate similarity for ranking only. A wrap can split a family."""
    center = MODULUS // 2
    shift = (sum(c * x for c, x in zip(CRT, prefix)) + center) % MODULUS - center
    return tuple((prefix[j] - shift) % q for j, q in ((4, 17), (5, 19), (7, 25), (11, 37)))


def read_phases(lines, periods, skip):
    for number, line in enumerate(lines, 1):
        values = list(map(int, line.split()))
        phases = values[skip:]
        if len(phases) != len(periods) or any(not 0 <= a < p for a, p in zip(phases, periods)):
            raise ValueError(f"invalid phases on row {number}")
        yield values[:skip], bytes(phases)


def generate(args, target, periods):
    prefix = args.prefix or min(args.forks - 7, (args.forks + 3) // 2)
    command = [str(args.generator.resolve()), str(args.forks), str(prefix), str(target),
               str(args.samples), str(args.seed)]
    output = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True)
    starts = [a for _, a in read_phases(output.stdout.splitlines(), periods, 3)]
    if not starts:
        raise ValueError("the generator returned no phases")
    print(f"Generated {len(starts)} starts, prefix {prefix}, target {target}", file=sys.stderr)
    return starts


def select(pool, visits):
    """Limit both the number of related parents and their time at the top."""
    ranked = sorted(pool, key=lambda a: pool[a][0] - 3 * visits[family(a[:12])], reverse=True)
    counts = Counter()
    elite = []
    for a in ranked:
        group = family(a[:12])
        if counts[group] < 4:
            counts[group] += 1
            elite.append(a)
            if len(elite) >= 1600:
                break
    hot = elite[:80]
    visits.update(family(a[:12]) for a in hot)
    return elite, hot


def parents(starts, near, pool, elite, hot, length, rng):
    data = array("B")
    for i in range(BATCH):
        if near and i % 10 == 1:
            old, a = rng.choice(near)
            shift = rng.randint(min(0, old - length), max(0, old - length))
        elif not elite or i % 4 == 2:
            a = rng.choice(starts)
            shift = rng.randint(-55, 55)
        else:
            a = rng.choice(elite if i % 3 else hot)
            margin = pool[a][1] - length
            if i % 5 == 0:
                shift = rng.randint(min(0, margin), max(0, margin))
            else:
                shift = rng.choice((0, margin)) + rng.randint(-90, 90)
        data.frombytes(a)
        data.frombytes(shift.to_bytes(2, "little", signed=True))
    return data


def transfer_sources(k, records, paths):
    """Keep distinct early-phase patterns from k-1 through k+5."""
    groups = {}
    seen = set()

    def add(s, length, phases):
        key = s, family(phases[:12])
        if key not in seen:
            groups.setdefault(s, []).append((length, phases[:2 * k]))
            seen.add(key)

    for s in range(k - 1, k + 6):
        if s in records:
            length, phases = records[s]
            add(s, length, bytes(phases))
    for path in paths:
        with path.open(encoding="utf-8") as file:
            for number, line in enumerate(file, 1):
                if not line.strip():
                    continue
                length, h, *phases = map(int, line.split())
                s = len(phases) // 2
                if not (13 <= s <= 32 and k - 1 <= s <= k + 5 and len(phases) == 2 * s
                        and 0 < length <= MAX_LENGTH and h in (0, 1, 2)):
                    raise ValueError(f"{path}:{number}: invalid transfer row")
                periods, _ = parameters(s)
                if any(not 0 <= a < p for a, p in zip(phases, periods)):
                    raise ValueError(f"{path}:{number}: invalid phase")
                add(s, length, bytes(phases))
    return list(groups.values())


def transfer_batch(groups, periods, pool, elite, length, rng):
    """Translate a window, add missing passes and perturb some phases."""
    data = array("B")
    hot = elite[:26]
    for i in range(BATCH):
        if not elite or i % 4 == 0:
            group = rng.choice(groups)
            old, a = group[0] if i % 7 == 1 else rng.choice(group)
            if len(a) < len(periods):
                a += bytes(rng.randrange(p) for p in periods[len(a):])
            margin = old - length
            shift = rng.randint(min(0, margin) - 41, max(0, margin) + 41)
        else:
            a = rng.choice(elite if i % 3 else hot)
            shift = rng.choice((0, pool[a][1] - length))
            shift += rng.randint(-rng.choice((10, 42, 90)), rng.choice((10, 42, 90)))
        if i % 4 == 3:
            phases = bytearray(a)
            for _ in range(rng.randint(1, 7)):
                j = rng.randrange(2, len(periods))
                if i % 11:
                    phases[j] = rng.randrange(periods[j])
                else:
                    gap = 2 * (j // 2 + 1)
                    phases[j] = (phases[j] + rng.choice((-gap, gap))) % periods[j]
            a = phases
        data.frombytes(a)
        data.frombytes(shift.to_bytes(2, "little", signed=True))
    return data


def promising(returned, width, length, record):
    # Limit transfers into Python objects on easy short windows.
    picked = {}
    for i in range(0, len(returned), width):
        holes = returned[i]
        if holes == 0 or (holes == 1 and length >= record - 18) or (holes <= 4 and len(picked) < 64):
            phases = bytes(returned[i + 1:i + width].tolist())
            picked[phases] = holes
    return picked.items()


def search(args, records):
    k = args.forks
    record = records[k][0]
    periods, gaps = parameters(k)
    coverage = Coverage(periods, gaps)
    rng = random.Random(args.seed + k)
    if args.transfer:
        groups = transfer_sources(k, records, args.source)
        limit = MAX_LENGTH
    else:
        starts = generate(args, record + 1, periods)
        limit = LIMIT
    near = []
    if args.pool:
        with args.pool.open(encoding="utf-8") as rows:
            for (length, holes), phases in read_phases(rows, periods, 2):
                if not 1 <= length <= LIMIT or holes not in (0, 1, 2):
                    raise ValueError("invalid length or hole count in pool")
                coverage.longest(phases, length, holes)
                if length >= record - 80:
                    near.append((length, phases))

    width = 2 * k + 1
    returned = array("i", [0]) * (BATCH * width)
    gpu = Cuda(1, 2 * k, limit, args.nvrtc, kernel_path=Path(__file__).with_name("improve.cu"))
    try:
        initial = gpu.allocate(BATCH * (2 * k + 2))
        result = gpu.allocate(len(returned) * returned.itemsize)
        pool, archive = {}, {}
        visits = Counter()
        elite, hot = [], []
        rounds = 0
        started = time.monotonic()
        while time.monotonic() - started < args.seconds and record < limit:
            if args.transfer:
                offset = rng.choice((-110, -90, -70, -55, -45, -35, -22, -12, -6, -2,
                                     1, 1, 1, 1, 1, 8, 19, 27, 42, 67, 84, 120, 143))
                length = min(limit, max(1, record + offset))
                data = transfer_batch(groups, periods, pool, elite, length, rng)
                steps = rng.choice((1700, 2500, 3200, 4400, 6400))
            else:
                offset = rng.choice((-120, -92, -80, -64, -50, -40, -30, -24, -17, -10,
                                     -6, -2, 1, 1, 1, 1, 1, 1, 5, 15, 24, 44))
                length = min(limit, max(1, record + offset))
                data = parents(starts, near, pool, elite, hot, length, rng)
                steps = rng.choice((1200, 1600, 2200, 3200, 5100, 7000))
            launch(gpu, initial, result, data, length, steps, rng.getrandbits(32), returned,
                   explore=not args.transfer, protect=args.transfer and rounds % 4 != 3)
            for a, holes in promising(returned, width, length, record):
                span = length
                if holes == 0 or (holes == 1 and length >= record - 18):
                    longest, normalized = coverage.longest(a, length, holes)
                    if holes == 0 or longest > record:
                        span, a, holes = longest, bytes(normalized), 0
                        if span > record:
                            if not valid_cover(a, span, periods, gaps, "free"):
                                raise ValueError("independent witness verification failed")
                            record = span
                            print(k, record, *a, flush=True)
                score = span - holes * int(record * 0.048) + rng.random() * 7
                if a not in pool or score > pool[a][0]:
                    pool[a] = (score, span)
                margin = 100 if args.transfer else 55
                if args.save_pool and holes <= 2 and record - margin <= span <= limit:
                    group = (family(a[:12]), holes)
                    if group not in archive or archive[group][0] < span:
                        archive[group] = (span, a)
            rounds += 1
            if not elite or rounds % 6 == 0:
                elite, hot = select(pool, visits)
                pool = {a: pool[a] for a in elite}
            if rounds % 440 == 0:
                pool, elite, hot = {}, [], []
    finally:
        gpu.close()

    if args.save_pool:
        with args.save_pool.open("w", encoding="utf-8") as out:
            for (_, holes), (span, a) in archive.items():
                coverage.longest(a, span, holes)
                print(span, holes, *a, file=out)
    print(f"{rounds * BATCH:,} walks, M({k}) >= {record}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forks", type=int, choices=range(13, 33))
    parser.add_argument("--transfer", action="store_true",
                        help="start from neighbouring records instead of generating CPU seeds")
    parser.add_argument("--source", type=Path, action="append", default=[],
                        help="extra pool for --transfer, from k-1 through k+5 (repeatable)")
    parser.add_argument("--generator", type=Path, default=GENERATOR)
    parser.add_argument("--records", type=Path, default=RECORDS)
    parser.add_argument("--prefix", type=int, help="number of forks optimized first on CPU")
    parser.add_argument("--samples", type=int, default=50000, help="number of CPU trials")
    parser.add_argument("--seconds", type=int, default=60, help="GPU search time excluding setup")
    parser.add_argument("--seed", type=int, default=234401)
    parser.add_argument("--nvrtc", type=Path)
    parser.add_argument("--pool", type=Path, help="also use a previous pool for the same k")
    parser.add_argument("--save-pool", type=Path, help="write starts for later runs, including near covers")
    args = parser.parse_args()
    if not args.transfer and (args.forks > 20 or args.source):
        parser.error("use --transfer for k > 20 or --source")
    if args.transfer and (args.pool or args.prefix is not None):
        parser.error("use --source with --transfer, without --pool or --prefix")
    if args.prefix is not None and not 1 <= args.prefix < args.forks:
        parser.error("prefix must be in 1..k-1")
    if not 0 < args.samples < 2**32 or not 0 <= args.seed < 2**32 or args.seconds <= 0:
        parser.error("choose positive seconds and samples, with samples and seed in uint32 range")
    inputs = [args.records, RECORDS, *args.source] + ([args.pool] if args.pool else [])
    if args.save_pool and args.save_pool.resolve() in {path.resolve() for path in inputs}:
        parser.error("use a separate file for the pool")
    records = read_records(args.records)
    limit = MAX_LENGTH if args.transfer else LIMIT
    if args.forks not in records or records[args.forks][0] >= limit:
        parser.error(f"need a starting record shorter than {limit} for this fork count")
    search(args, records)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error))
