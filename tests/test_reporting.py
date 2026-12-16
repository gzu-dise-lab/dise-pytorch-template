import json
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from framework.adapters.reporting import Reporter, Task


class ReportingTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / "run"
        self.summary = self.out / "dise.json"
        self.history = self.out / "metrics.jsonl"

    def read(self):
        return json.loads(self.summary.read_text(encoding="utf-8"))

    def test_progress_and_saved_position_are_independent(self):
        reporter = Reporter(self.out, "demo", device="cpu", device_name="Example", precision="fp32")
        initial = self.read()
        self.assertEqual(initial["schema"], "dise.experiment.v1")
        self.assertEqual(initial["tasks"], {})
        self.assertEqual(initial["device"], "cpu")
        self.assertEqual(initial["device_name"], "Example")
        self.assertEqual(initial["precision"], "fp32")
        self.assertEqual(datetime.fromisoformat(initial["updated_at"]).tzinfo, timezone.utc)
        saved = self.out / "cnn" / "epoch1.pt"
        saved.parent.mkdir()
        saved.touch()
        with reporter.task("cnn") as task:
            task.update("training", epoch_completed=1, epochs_total=3, step=8,
                        metrics={"train.loss": 0.3})
            task.update("training", checkpoint=saved)
            task.update("training", step=9)
            task.update("training", epoch_completed=2, step=16, metrics={"train.loss": 0.2})
            task.update("校验", split="test", count=64, metrics={"test.recall": 0.75})
            self.assertEqual(self.read()["tasks"]["cnn"]["phase"], "校验")
        state = self.read()["tasks"]["cnn"]
        self.assertEqual(state["phase"], "completed")
        self.assertEqual(state["epoch_completed"], 2)
        self.assertEqual(state["checkpoint"], {"epoch_completed": 1, "step": 8,
                                               "path": "cnn/epoch1.pt"})
        self.assertEqual(state["metrics"], {"train.loss": 0.2, "test.recall": 0.75})
        events = [json.loads(line) for line in self.history.read_text().splitlines()]
        self.assertEqual(len(events), 3)
        self.assertEqual(events[-1]["metrics"], {"test.recall": 0.75})
        self.assertEqual(events[-1]["step"], 16)
        self.assertEqual(events[-1]["epoch_completed"], 2)
        self.assertEqual(events[-1]["task_id"], "cnn")
        self.assertEqual(events[-1]["run_id"], "demo")
        self.assertEqual(events[-1]["phase"], "校验")

    def test_failed_task_preserves_others_and_original_exception(self):
        reporter = Reporter(self.out, "demo")
        with reporter.task("first") as task:
            task.update("predict", metrics=None)
        with self.assertRaisesRegex(RuntimeError, "sensitive"):
            with reporter.task("second"):
                raise RuntimeError("sensitive")
        self.assertEqual(self.read()["tasks"], {
            "first": {"phase": "completed"}, "second": {"phase": "failed"},
        })
        self.assertEqual(self.history.read_bytes(), b"")
        with self.assertRaises(ValueError), reporter.task("first"):
            self.fail("duplicate task")

    def test_only_active_handle_can_update(self):
        reporter = Reporter(self.out, "demo")
        with reporter.task("first") as task:
            with self.assertRaises(RuntimeError):
                Task(reporter, "first").update("training")
        with self.assertRaises(ValueError), reporter.task("second") as failed:
            raise ValueError("trial")
        previous = self.summary.read_bytes()
        for handle in (task, failed, Task(reporter, "first")):
            with self.assertRaises(RuntimeError):
                handle.update("training", metrics={"loss": 1})
        self.assertEqual(self.summary.read_bytes(), previous)
        self.assertEqual(self.history.read_bytes(), b"")

    def test_check_epoch_against_accumulated_progress(self):
        reporter = Reporter(self.out, "demo")
        with reporter.task("trial") as task:
            task.update("training", epoch_completed=2, epochs_total=3)
            previous = self.summary.read_bytes()
            with self.assertRaises(ValueError):
                task.update("training", epoch_completed=4)
            with self.assertRaises(ValueError):
                task.update("training", epochs_total=1)
            self.assertEqual(self.summary.read_bytes(), previous)

    def test_reject_existing_files(self):
        for name in ("dise.json", "metrics.jsonl"):
            out = self.root / name
            out.mkdir()
            old = out / name
            old.write_bytes(b"old")
            with self.assertRaises(FileExistsError):
                Reporter(out, "demo")
            self.assertEqual(old.read_bytes(), b"old")
            self.assertEqual(list(out.iterdir()), [old])

    def test_only_local_files_and_finite_scalars(self):
        reporter = Reporter(self.out, "demo")
        outside = self.root / "private.pt"
        outside.touch()
        link = self.out / "link"
        link.symlink_to(outside)
        local = self.out / "result.json"
        local.touch()
        with reporter.task("trial") as task:
            for path in (outside, link, self.out, self.out / "missing"):
                with self.assertRaises(ValueError):
                    task.update("save", weights=path)
            for value in (False, float("nan"), float("inf"), [1], "2"):
                with self.assertRaises(ValueError):
                    task.update("eval", metrics={"bad": value})
            with self.assertRaises(ValueError):
                task.update("eval", metrics={"x" * 1024**2: 1})
            task.update("eval", report=Path(os.path.relpath(local)))
        self.assertEqual(self.read()["tasks"]["trial"], {"phase": "completed", "report": local.name})
        self.assertEqual(self.history.read_bytes(), b"")

    def test_failed_replace_preserves_previous_document(self):
        reporter = Reporter(self.out, "demo")
        with reporter.task("trial") as task:
            previous = self.summary.read_bytes()
            with patch.object(Path, "replace", side_effect=OSError), self.assertRaises(OSError):
                task.update("train", metrics={"loss": 1})
            self.assertEqual(self.summary.read_bytes(), previous)
            self.assertEqual(set(self.out.iterdir()), {self.summary, self.history})
        self.assertEqual(self.history.read_bytes(), b"")
