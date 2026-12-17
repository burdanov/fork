"""Check length 856 for 16 forks, by the distance between centers modulo 5."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path

from check_two_joint import JointSearch, Q49


LENGTH = 856
EXPECTED = {1: [381, 418, 381, 381, 418, 381], 2: [438, 476, 438, 438, 452, 438]}


def residues(row):
    x, y, u, v = row[:4]
    return (v+5-x) % 5, (v+5-y) % 7


def read_ledger(path):
    if path is None:
        return set()
    rows = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        length, *phases = map(int, line.split())
        if length != LENGTH or len(phases) != 5 or tuple(phases) in rows:
            raise ValueError(f"invalid or duplicate row in {path}")
        rows.add(tuple(phases))
    return rows


class DeltaSearch(JointSearch):
    def __init__(self, delta, excluded):
        super().__init__(16)
        self.delta = delta
        self.excluded = excluded

    def cases(self, length, edges):
        if length != LENGTH or tuple(edges) != (-1,):
            raise ValueError("this partition is for the left-edge search at 856")
        for pairs, choices, table, roots in super().cases(length, edges):
            pending = []
            for holes, prefix in roots:
                if self.delta and residues(prefix)[0] != self.delta:
                    continue
                count = sum(prefix+(w,) in self.excluded for w in choices[Q49])
                if count == 0:
                    pending.append((holes, prefix))
                elif count != len(choices[Q49]):
                    raise ValueError(f"incomplete 49 group in ledger at {prefix}")
            if pending:
                yield pairs, choices, table, pending

    def signature(self, length, enumerate_all):
        sig = super().signature(length, enumerate_all)
        sig["delta5"] = self.delta
        sig["partition"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        sig["excluded"] = hashlib.sha256(str(sorted(self.excluded)).encode()).hexdigest()
        return sig

    def audit_partition(self):
        def rows(cases):
            return {prefix+(w,) for _, d, _, roots in cases
                    for _, prefix in roots for w in d[Q49]}

        universe = rows(super().cases(LENGTH, (-1,)))
        counts = Counter(map(residues, universe))
        if (len(universe) != 5040 or
                any([counts[x,y] for y in range(1,7)] != expected
                    for x, expected in EXPECTED.items())):
            raise ValueError("unexpected partition")
        if not self.excluded <= universe:
            raise ValueError("unknown prefixes in ledger")
        wanted = {r for r in universe if not self.delta or residues(r)[0] == self.delta}
        pending = rows(self.cases(LENGTH, (-1,)))
        if pending != wanted - self.excluded:
            raise ValueError("inconsistent partition")
        left = Counter(map(residues, pending))
        for x in EXPECTED:
            if not self.delta or self.delta == x:
                print(f"delta5={x}, pending by delta7=1..6:", [left[x,y] for y in range(1,7)])
        print(f"{len(wanted)} selected, {len(wanted)-len(pending)} in ledger, {len(pending)} pending.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delta5", type=int, choices=[1, 2], help="by default, check both classes")
    parser.add_argument("--audit", action="store_true", help="audit the partition without CUDA")
    parser.add_argument("--exclude", type=Path, help="trusted, static ledger of completed five-pass prefixes")
    parser.add_argument("--checkpoint", type=Path, help="save or resume new work on the remaining groups")
    parser.add_argument("--nvrtc")
    args = parser.parse_args()
    solver = DeltaSearch(args.delta5, read_ledger(args.exclude))
    solver.audit_partition()
    if args.audit:
        JointSearch(16).audit(LENGTH, (-1,))
        return
    if args.checkpoint:
        if args.exclude and args.checkpoint.resolve() == args.exclude.resolve():
            parser.error("use separate paths for the input ledger and the new checkpoint")
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    answer = solver.search(LENGTH, 16384, 1, args.nvrtc, args.checkpoint)
    if answer is None:
        print("No 856-cell cover in the selected search, subject to any supplied ledger.")
    else:
        print("Cover of at least 856 cells:", *answer)


if __name__ == "__main__":
    main()
