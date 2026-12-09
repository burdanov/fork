"""Reproduce the exhaustive upper bound and check an explicit cover for M(11)."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
CPU = ROOT / "build" / ("fork_search_11.exe" if os.name == "nt" else "fork_search_11")
CUDA = ROOT / "src" / "cuda" / "fork_cuda.py"
PHASES = (0, 0, 4, 10, 6, 15, 6, 21, 22, 2, 6, 16, 14, 24, 26, 45, 46, 13, 56, 53, 17, 46)
LOWER = 463
DIRECT = 472


def check_witness():
    passes = [(6 * i + sign, 2 * i) for i in range(1, 12) for sign in (-1, 1)]
    if len(PHASES) != len(passes) or any(
        not 0 <= a < p for a, (p, gap) in zip(PHASES, passes)
    ):
        raise ValueError("invalid witness phases")
    for cell in range(-1, LOWER + 1):
        hit = any((cell - a) % p in (0, gap) for a, (p, gap) in zip(PHASES, passes))
        if hit != (0 <= cell < LOWER):
            raise ValueError(f"witness mismatch at cell {cell}")
    print(f"Witness verified: cells 0..{LOWER - 1} covered; -1 and {LOWER} free.", flush=True)


def check_search(command, negative):
    seen = 0
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True, errors="replace") as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                seen += line.strip() == negative
            code = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            raise
    if code != 0:
        raise RuntimeError(f"solver exited with status {code}")
    if seen != 1:
        raise RuntimeError(f"solver did not certify the expected result ({negative})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("hybrid", "cpu", "cuda"), default="hybrid",
                        help="hybrid uses CUDA for islands 467 and 469, CPU for the other searches")
    parser.add_argument("--threads", type=int, help="thread count for each CPU search")
    parser.add_argument("--cpu", type=Path, default=CPU, help="path to the specialized CPU solver")
    parser.add_argument("--nvrtc", help="path to the NVRTC library for CUDA searches")
    parser.add_argument("--dry-run", action="store_true", help="check the witness and print the search commands")
    args = parser.parse_args()
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be positive")

    check_witness()
    if args.backend != "cuda" and not args.dry_run and not args.cpu.is_file():
        parser.exit(1, f"CPU executable missing at {args.cpu}. Build it with 'make cpu11' or pass --cpu.\n")
    for length in (DIRECT, *range(LOWER + 1, DIRECT)):
        island = length != DIRECT
        cuda = args.backend == "cuda" or (args.backend == "hybrid" and length in (467, 469))
        if cuda:
            command = [sys.executable, "-u", str(CUDA), "11", str(length)]
            if args.nvrtc:
                command.extend(["--nvrtc", args.nvrtc])
            negative = "no island of this exact length" if island else "uncoverable"
        else:
            command = [str(args.cpu.resolve()), str(length)]
            if args.threads is not None:
                command.extend(["--threads", str(args.threads)])
            negative = "UNCOVERABLE"
        if island:
            command.append("--island")
        printable = subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)
        print(printable, flush=True)
        if not args.dry_run:
            try:
                check_search(command, negative)
            except (OSError, RuntimeError) as error:
                parser.exit(1, f"Search at length {length} failed: {error}\n")
    if not args.dry_run:
        print(f"M(11) = {LOWER}", flush=True)


if __name__ == "__main__":
    main()
