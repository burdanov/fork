"""Exercise the M(13) monitor with temporary, synthetic ledgers only."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import progress_13 as progress


class MonitorTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory())).resolve()
        self.folder = self.root/"repeat13"
        self.cpu = self.root/"no-cpu"
        self.plan = [progress.w.Window(1, 2, False, False)]
        self.entry = dict(i=1, j=2, signature="test", answer=None, backend="gpu", nodes=1)
        stack.enter_context(patch.object(progress, "ROOT", self.root))
        self.output = stack.enter_context(redirect_stdout(StringIO()))

    def write_entry(self):
        self.folder.mkdir(exist_ok=True)
        path = self.folder/"completed.jsonl"
        path.write_text(json.dumps(self.entry)+"\n", encoding="utf-8")
        return path

    def test_wait_for_first_decision(self):
        self.assertEqual(progress.default_folder(), self.folder)
        with self.assertRaises(ValueError):
            progress.monitor(self.folder, None, self.cpu, False)
        self.assertFalse(self.folder.exists())
        with patch.object(progress, "setup", return_value=(self.plan, "test")) as setup, \
                patch.object(progress.time, "sleep", side_effect=lambda _: self.write_entry()) as sleep:
            progress.monitor(self.folder, None, self.cpu, True)
            sleep.assert_called_once_with(5)
            setup.assert_called_once_with(None, self.cpu)
        self.assertIn("100.00%", self.output.getvalue())

    def test_original_and_fresh_folders(self):
        self.folder = self.root/"free13-windows"
        old = self.root/"free13-fast/completed.jsonl"
        old.parent.mkdir()
        old.touch()
        self.write_entry()
        self.assertEqual(progress.default_folder(), self.folder)
        with patch.object(progress, "setup", side_effect=[(self.plan, "new"), (self.plan, "test")]) as setup:
            progress.monitor(self.folder, None, self.cpu, False)
            setup.assert_called_with(old, self.cpu)
        with patch.object(progress, "setup", return_value=(self.plan, "test")) as setup:
            progress.monitor(self.folder, None, self.cpu, False)
            setup.assert_called_once_with(None, self.cpu)
        (self.root/"repeat13").mkdir()
        self.assertEqual(progress.default_folder(), self.root/"repeat13")

    def test_invalid_ledger_is_not_counted(self):
        path = self.write_entry()
        with self.assertRaises(ValueError):
            progress.report(path, self.plan, "wrong", self.cpu)
        duplicate = path.read_bytes()*2
        path.write_bytes(duplicate)
        with self.assertRaises(ValueError):
            progress.report(path, self.plan, "test", self.cpu)
        self.assertEqual(path.read_bytes(), duplicate)


if __name__ == "__main__":
    unittest.main()
