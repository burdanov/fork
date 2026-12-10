"""Verify M(12) with the CPU solver, resuming from completed root records."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from verify_12_common import (CUDA, LENGTH, PASSES, ROOT, ROOT_COUNT, check_lower_bound,
                              report_cover, show_command, verify_cover)

sys.path.insert(0, str(CUDA.parent))
from fork_cuda import base_configurations, hits


FIXED = (0, 1, 7, 10, 15)
HEADER = f"FORK_GPU_ROOTS_V1 12 {LENGTH} left {ROOT_COUNT}"
DEFAULT_CPU = ROOT / "build" / ("fork_search_12.exe" if os.name == "nt" else "fork_search_12")


def build_roots():
    allowed = [[a for a in range(p) if (-1 - a) % p not in (0, gap)] for p, gap in PASSES]
    masks = [{a: hits(LENGTH, p, gap, a) for a in choices}
             for (p, gap), choices in zip(PASSES, allowed)]
    roots = base_configurations(LENGTH, FIXED, allowed, masks)
    roots.reverse()  # The CPU ledger uses the CUDA driver's root numbering.
    if len(roots) != ROOT_COUNT:
        raise ValueError(f"expected {ROOT_COUNT} roots, generated {len(roots)}")
    return roots


def read_results(directory, roots):
    negative = set()
    positive = {}
    for path in sorted(directory.glob("run-*/results.tsv")):
        with path.open("rb") as source:
            header = source.readline()
            # A crash can interrupt the first write or the last record. Only
            # complete records count, and a fresh run never appends to this file.
            if not header.endswith(b"\n") and HEADER.encode("ascii").startswith(header.rstrip(b"\r")):
                continue
            if header.rstrip(b"\r\n") != HEADER.encode("ascii"):
                raise ValueError(f"{path}: incompatible ledger header")
            for line_number, row in enumerate(source, start=2):
                if not row.endswith(b"\n"):
                    break
                fields = row.split()
                try:
                    if not fields or fields[0] not in (b"U", b"W"):
                        raise ValueError("unrecognized record")
                    witness = fields[0] == b"W"
                    if len(fields) != 2 + len(FIXED) + (len(PASSES) if witness else 0):
                        raise ValueError("wrong number of fields")
                    root, *values = map(int, fields[1:])
                    prefix = tuple(values[:len(FIXED)])
                    if not 0 <= root < len(roots) or roots[root][1] != prefix:
                        raise ValueError("ID and five fixed phases do not match the root table")
                    if witness:
                        phases = tuple(values[len(FIXED):])
                        if tuple(phases[i] for i in FIXED) != prefix:
                            raise ValueError("witness and root phases disagree")
                        verify_cover(phases, LENGTH)
                        positive[root] = phases
                    else:
                        negative.add(root)
                    if root in positive and root in negative:
                        raise ValueError("conflicting positive and negative records")
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc
    return negative, next(iter(positive.values()), None)


def run_cpu(command, stop_file):
    # Keep terminal Ctrl-C in this wrapper so workers can flush completed roots.
    options = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
               if os.name == "nt" else {"start_new_session": True})
    with subprocess.Popen(command, **options) as process:
        try:
            return process.wait()
        except KeyboardInterrupt:
            stop_file.touch()
            print("Stopping CPU search. Completed ledger rows will be reused.", flush=True)
            try:
                process.wait()
            except KeyboardInterrupt:
                process.terminate()
                process.wait()
            return 130


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=1, help="CPU worker threads (default: 1)")
    parser.add_argument("--cpu", type=Path, default=DEFAULT_CPU, help="path to fork_search_12")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints" / "m12-cpu",
                        help="directory for work lists and per-run ledgers")
    parser.add_argument("--dry-run", action="store_true", help="check the witness and show the plan")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    check_lower_bound()
    directory = args.checkpoint_dir.resolve()
    if directory.exists() and not directory.is_dir():
        parser.error(f"checkpoint directory is a file: {directory}")
    roots = build_roots()
    negative, witness = read_results(directory, roots)
    outstanding = len(roots) - len(negative)
    print(f"CPU roots verified negative: {len(negative)}/{len(roots)}.", flush=True)
    if witness is not None:
        report_cover(witness)
        return 0
    if not outstanding:
        print("All CPU root records are present." if args.dry_run else "M(12) = 551", flush=True)
        return 0
    if args.dry_run:
        run = directory / "run-NEW"
    else:
        if not args.cpu.is_file():
            parser.error(f"CPU executable missing at {args.cpu}; build fork_search_12 or pass --cpu")
        directory.mkdir(parents=True, exist_ok=True)
        run = Path(tempfile.mkdtemp(prefix="run-", dir=directory))
    work, ledger, stop = run / "work.tsv", run / "results.tsv", run / "stop"
    command = [str(args.cpu.resolve()), str(LENGTH), "12", "left", str(args.threads),
               "96", str(work), str(ledger), "--stop-file", str(stop)]
    print(f"Search {outstanding} remaining roots. Checkpoints: {directory}", flush=True)
    show_command(command)
    if args.dry_run:
        return 0
    with work.open("x", encoding="ascii") as output:
        print(HEADER, file=output)
        for root, (holes, phases) in enumerate(roots):
            if root not in negative:
                print(root, *phases, holes.bit_count(), file=output)
    code = run_cpu(command, stop)
    if code:
        print(f"CPU search exited with status {code}. Results retained in {run}.", file=sys.stderr)
        return code if code > 0 else 128 - code
    negative, witness = read_results(directory, roots)
    if witness is not None:
        report_cover(witness)
    elif len(negative) == len(roots):
        print("M(12) = 551", flush=True)
    else:
        raise ValueError(f"incomplete CPU proof: {len(negative)}/{len(roots)} negative roots")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        sys.exit(str(error))
