"""Verify M(12) with the CUDA solver and a resumable root-batch checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from verify_12_common import (CUDA, LENGTH, ROOT, ROOT_COUNT, check_lower_bound,
                              report_cover, show_command)


def checkpoint_position(path):
    digest = hashlib.sha256()
    for source in (CUDA, CUDA.with_suffix(".cu")):
        digest.update(source.read_bytes())
    signature = dict(forks=12, length=LENGTH, mode="left", roots=ROOT_COUNT,
                     solver=digest.hexdigest())
    saved = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(saved, dict) or saved.get("search") != signature:
        raise ValueError(f"{path}: checkpoint belongs to a different search or solver version")
    finished, states = saved.get("roots_done"), saved.get("states")
    if type(finished) is not int or not 0 <= finished <= ROOT_COUNT or type(states) is not int or states < 0:
        raise ValueError(f"{path}: invalid checkpoint counters")
    return finished


def run_cuda(command, checkpoint):
    witness = None
    negatives = 0
    prefix = "covered, left-tooth phases:"
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True, errors="replace") as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                result = line.strip()
                if result == "uncoverable":
                    negatives += 1
                elif result.startswith(prefix):
                    if witness is not None:
                        raise ValueError("CUDA solver reported multiple terminal results")
                    witness = tuple(map(int, result[len(prefix):].split()))
            code = process.wait()
        except BaseException:
            if process.poll() is None:
                process.terminate()
            process.wait()
            raise
    if code:
        print(f"CUDA search exited with status {code}. Checkpoint: {checkpoint}", file=sys.stderr)
        return code if code > 0 else 128 - code
    if negatives == 0 and witness is not None:
        report_cover(witness)
    elif negatives == 1 and witness is None and checkpoint_position(checkpoint) == ROOT_COUNT:
        print("M(12) = 551", flush=True)
    else:
        raise ValueError("CUDA search did not return a unique verified result for all roots")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "m12-cuda.json",
                        help="CUDA checkpoint file to write or resume")
    parser.add_argument("--nvrtc", type=Path, help="path to the NVIDIA runtime compiler library")
    parser.add_argument("--dry-run", action="store_true", help="check the witness and show the plan")
    args = parser.parse_args()
    check_lower_bound()
    checkpoint = args.checkpoint.resolve()
    finished = checkpoint_position(checkpoint) if checkpoint.exists() else 0
    print(f"CUDA checkpoint: {finished}/{ROOT_COUNT} roots complete.", flush=True)
    command = [sys.executable, "-u", str(CUDA), "12", str(LENGTH), "--checkpoint", str(checkpoint),
               "--root-batch", "8", "--batch", "65536"]
    if args.nvrtc:
        command.extend(["--nvrtc", str(args.nvrtc.resolve())])
    show_command(command)
    if args.dry_run:
        return 0
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    return run_cuda(command, checkpoint)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError) as error:
        sys.exit(str(error))
