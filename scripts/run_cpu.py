"""Check M(k), or one interval length, with the portable C++ solver."""

import argparse
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
CPU = ROOT / "build" / ("fork_search.exe" if os.name == "nt" else "fork_search")
CANDIDATES = (4, 10, 24, 41, 71, 126, 159, 224, 314, 373, 463)


def search(executable, forks, length, threads):
    command = [str(executable.resolve()), str(forks), str(length)]
    if threads is not None:
        command.append(str(threads))
    print(f"Searching k={forks}, length={length} ...", flush=True)
    result = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True).stdout.strip()
    print(result, flush=True)
    if result == "uncoverable":
        return False
    prefix = "covered, left-tooth phases:"
    if not result.startswith(prefix):
        raise ValueError("unrecognized solver output")
    phases = list(map(int, result[len(prefix):].split()))
    passes = [(6 * i + sign, 2 * i) for i in range(1, forks + 1) for sign in (-1, 1)]
    if len(phases) != len(passes) or any(
        not 0 <= a < p for a, (p, gap) in zip(phases, passes)
    ):
        raise ValueError("invalid witness phases")
    for cell in range(length):
        if not any((cell - a) % p in (0, gap) for a, (p, gap) in zip(phases, passes)):
            raise ValueError(f"witness leaves cell {cell} uncovered")
    print(f"Witness verified on all {length} cells.", flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forks", nargs="?", type=int, default=6, help="number of forks (default: 6)")
    parser.add_argument("--length", type=int, help="test just this interval length (1..512)")
    parser.add_argument("--threads", type=int, help="solver threads (1..128; parallel search starts at 8 forks)")
    parser.add_argument("--cpu", type=Path, default=CPU, help="path to the portable fork_search executable")
    args = parser.parse_args()
    if not 1 <= args.forks <= 12:
        parser.error("forks must be in 1..12")
    if args.length is not None and not 1 <= args.length <= 512:
        parser.error("--length must be in 1..512")
    if args.forks > len(CANDIDATES) and args.length is None:
        parser.error("for 12 forks choose an interval with --length (1..512)")
    if args.threads is not None and not 1 <= args.threads <= 128:
        parser.error("--threads must be in 1..128")
    if not args.cpu.is_file():
        parser.exit(1, f"CPU executable missing at {args.cpu}. Build it with 'make' or pass --cpu.\n")

    try:
        if args.length is not None:
            search(args.cpu, args.forks, args.length, args.threads)
            return
        candidate = CANDIDATES[args.forks - 1]
        if not search(args.cpu, args.forks, candidate, args.threads):
            raise ValueError(f"no cover at the proposed maximum {candidate}")
        if search(args.cpu, args.forks, candidate + 1, args.threads):
            raise ValueError(f"found a longer cover of length {candidate + 1}")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Search failed: {error}\n")
    print(f"M({args.forks}) = {candidate}")


if __name__ == "__main__":
    main()
