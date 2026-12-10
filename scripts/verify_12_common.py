"""Shared definitions and direct cell checks for the two M(12) verifiers."""

import os
from pathlib import Path
import shlex
import subprocess


ROOT = Path(__file__).resolve().parents[1]
CUDA = ROOT / "src" / "cuda" / "fork_cuda.py"
LENGTH = 552
ROOT_COUNT = 35_594
PASSES = tuple((6 * i + sign, 2 * i) for i in range(1, 13) for sign in (-1, 1))
PHASES_551 = (0, 0, 9, 2, 11, 4, 10, 6, 1, 1, 24, 7,
              7, 40, 3, 13, 8, 10, 57, 37, 21, 52, 14, 3)


def verify_cover(phases, length, *, right_free=False):
    if len(phases) != len(PASSES) or any(
        not 0 <= a < p for a, (p, gap) in zip(phases, PASSES)
    ):
        raise ValueError("invalid left-tooth phases")

    def hit(x):
        return any((x - a) % p in (0, gap) for a, (p, gap) in zip(phases, PASSES))

    if hit(-1) or (right_free and hit(length)):
        raise ValueError("witness violates the boundary conditions")
    for cell in range(length):
        if not hit(cell):
            raise ValueError(f"witness leaves cell {cell} uncovered")


def check_lower_bound():
    verify_cover(PHASES_551, LENGTH - 1, right_free=True)
    print("Verified the 551-cell witness on cells 0..550 and both neighbors.", flush=True)


def report_cover(phases):
    verify_cover(phases, LENGTH)
    print(f"M(12) >= {LENGTH}. Verified left-tooth phases:", *phases, flush=True)


def show_command(command):
    print(subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command), flush=True)
