"""Light tests for the 13-fork window search. No CUDA context or open search."""
import csv
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_free_13_windows as run
from run_free_13_windows import windows as w, base


class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = base.PivotProblem(675)
        cls.control, cls.row = w.check_control()
        cls.inputs = run.Inputs(675)

    def test_removing_starts_keeps_interior_holes(self):
        # Reconstruct the shape of the 48-entry pilot for a regression test.
        # The real solver only accepts verified ledger entries, never CSV.
        lookup = {w.prefix(i): i for i in range(w.N)}
        with (base.ROOT/"docs/free-13-benchmark.csv").open(encoding="ascii") as file:
            excluded = {lookup[self.old.rows[int(r["index"])][1]] for r in csv.DictReader(file)}
        pairs = w.minimal(675, excluded)
        self.assertEqual(len(excluded), 48)
        self.assertEqual(len(pairs), 4313)
        self.assertIn((165, 337), w.minimal(675))
        self.assertIn((164, 337), pairs)
        self.assertIn(165, excluded)
        bits, _ = self.inputs.root(w.Window(164, 337, False, False))
        self.assertTrue(bits & (1 << (w.hole(165)-w.hole(164)-1)))
        total, plan = w.orient(pairs, excluded)
        self.assertEqual(total, 2127342921867)
        self.assertEqual(len(w.audit(plan, 675, excluded)), len(plan))
        self.assertEqual(sum(map(run.cpu_eligible, plan)), 3020)

    def test_prior_validation(self):
        row = dict(index=0, prefix=self.old.rows[0][1], signature=base.signature(self.old),
                   nodes=1, backend="gpu", answer=None)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"test.jsonl"
            for bad in (dict(index=-1), dict(signature="bad"), dict(nodes=0),
                        dict(prefix=[]), dict(answer=[0])):
                path.write_text(json.dumps({**row, **bad})+"\n", encoding="ascii")
                with self.assertRaises(ValueError):
                    w.prior_exclusions(self.old, path)
            path.write_text((json.dumps(row)+"\n")*2, encoding="ascii")
            with self.assertRaises(ValueError):
                w.prior_exclusions(self.old, path)

    def test_four_endpoint_modes(self):
        # Inspect the actual Python-to-CUDA interface without loading a driver.
        plan = w.orient(w.minimal(675))[1]
        cases = {(a.left, a.right): a for a in plan}
        self.assertEqual(len(cases), 4)
        class Dummy:
            def clear(self):
                pass
        for (left, right), window in cases.items():
            with patch.object(base.cuda, "search_partition", return_value=(None, 1)) as call:
                self.inputs.solve(Dummy(), window, 256)
            args = call.call_args.args
            self.assertEqual(args[-1], "free")
            self.assertEqual(args[7], [self.inputs.root(window)])
            for j in self.old.small + base.WIDE:
                q = base.PERIODS[j]
                for a in args[8][j]:
                    self.assertIn(a, args[9][j])
                    if left:
                        self.assertNotIn((-1-a) % q, (0, base.GAPS[j]))
                    if right:
                        self.assertNotIn((run.span(window)-a) % q, (0, base.GAPS[j]))
            # A prime tail pass has no restrictions beyond the two boundaries.
            self.assertEqual(len(args[8][4]), 17-len(w.forbidden(17, window.edges)))
        with self.assertRaises(ValueError):
            self.inputs.solve(Dummy(), cases[True, True], 256, self.row)

    def test_isolated_ledger_and_resume(self):
        # Test control flow only. These simulated decisions have no relation
        # to a proof ledger and are confined to the temporary directory.
        plan = w.orient(w.minimal(675))[1]
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            args = SimpleNamespace(folder=Path(folder), cpu=w.default_cpu(), cpu_workers=0,
                                   sample=4, seed=675, batch=256, nvrtc=None)
            ctrl = self.control, self.row
            with patch.object(base, "device") as device, patch.object(run.Inputs, "solve") as solve:
                solve.side_effect = [(self.row, 1)] + [(None, 1)]*4
                run.run(args, self.inputs, ctrl, plan, "test-only", b"")
                run.run(args, self.inputs, ctrl, plan, "test-only", b"")
                self.assertEqual(device.call_count, 1)
                self.assertEqual(solve.call_count, 5)
                ledger = Path(folder)/"completed.jsonl"
                done, result = run.read_ledger(ledger, "test-only", plan, args.cpu)
                self.assertEqual(len(done), 4)
                self.assertIsNone(result)
                with self.assertRaises(ValueError):
                    run.read_ledger(ledger, "incompatible", plan, args.cpu)
                with ledger.open("a", encoding="utf-8") as file:
                    file.write(ledger.read_text(encoding="utf-8").splitlines()[0]+"\n")
                with self.assertRaises(ValueError):
                    run.read_ledger(ledger, "test-only", plan, args.cpu)

    @unittest.skipUnless(w.default_cpu().is_file(), "optional cpu13 executable not built")
    def test_fixed_cpu_inputs(self):
        # Pin ALL remaining phases. No open tree and at most one second per case.
        with TemporaryDirectory() as folder:
            rootfile = Path(folder)/"root.txt"
            masks = Path(folder)/"mask.txt"
            for right in (False, True):
                test = w.Window(self.control.i, self.control.j, not right, right)
                job = run.CpuWindow(test)
                rootfile.write_bytes(job.line.encode("ascii"))
                masks.write_text(base.mask_text(job, test.i), encoding="ascii")
                row = run.reflect_row(self.row, job.length) if right else self.row.copy()
                for positive in (True, False):
                    if not positive:
                        row[4] = next(a for a in job.domains[4] if a != row[4])
                    cmd = [str(w.default_cpu()), "--pivot", str(job.length), str(rootfile),
                           str(masks), str(test.i), "24", "24", "8", "1"]
                    cmd.extend(f"{j}:{a}" for j, a in enumerate(row) if j not in base.PIVOT)
                    result = subprocess.run(cmd, check=True, capture_output=True,
                                            text=True, timeout=3).stdout.strip()
                    if positive:
                        self.assertTrue(result.startswith("FREE13 YES "))
                        answer = list(map(int, result.split("phases=")[1].split()))
                        self.assertEqual(answer, row)
                        run.check_witness(test, run.reflect_row(answer, job.length) if right else answer)
                    else:
                        self.assertTrue(result.startswith("FREE13 PARTIAL_NO "))


if __name__ == "__main__":
    unittest.main()
