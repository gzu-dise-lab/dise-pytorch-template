"""从公开入口运行，核对平台摘要与本次实际生成的详细结果。"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from examples.starter import run as starter
from framework.api import read_predictions
from run import main


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class ReportingExamplesTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {
            "WORLD_SIZE": "1", "RANK": "0", "LOCAL_RANK": "0", "GZU_DISE_DATA_DIR": "",
            "GZU_DISE_RESULTS_DIR": str(self.root), "GZU_DISE_RUN_ID": "example-test",
        }))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())

    def invoke(self, *args):
        return main(["--device", "cpu", "--synthetic", *args])

    def test_default_summary_and_history_match_run(self):
        out = self.invoke("--epochs", "2")
        summary = read_json(out / "dise.json")
        run = read_json(out / "run.json")
        self.assertEqual(summary["schema"], "dise.experiment.v1")
        self.assertEqual(summary["run_id"], run["run_id"])
        self.assertEqual((summary["device"], summary["precision"]), ("cpu", "float32"))
        self.assertEqual(run["performance"]["precision"], summary["precision"])
        self.assertEqual(run["performance"]["resources"]["device"], "cpu")
        self.assertEqual(run["performance"]["num_workers"], 0)
        tasks = summary["tasks"]
        self.assertEqual(set(tasks), {"mlp", "cnn", "comparison"})
        self.assertTrue(all(t["phase"] == "completed" for t in tasks.values()))
        self.assertEqual(tasks["comparison"]["report"], "comparison/report.json")
        self.assertEqual(tasks["comparison"]["metrics"], {"comparison.pairs": 1, "comparison.blocked": 0})
        self.assertTrue((out / tasks["comparison"]["report"]).is_file())
        events = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
        for name in ("mlp", "cnn"):
            task = tasks[name]
            old = run["runs"][name]
            self.assertEqual(task["weights"], old["weights"])
            self.assertEqual(task["predictions"], f"{name}/predictions.json")
            self.assertEqual((task["split"], task["count"]), ("test", 64))
            self.assertEqual(task["metrics"]["test.accuracy"], old["accuracy"])
            self.assertEqual(task["checkpoint"]["path"], f"{name}/checkpoint.pt")
            self.assertEqual(task["checkpoint"]["epoch_completed"], 2)
            losses = [(e["epoch_completed"], e["metrics"]["train.loss"]) for e in events
                      if e["task_id"] == name and e["phase"] == "training"]
            self.assertEqual(losses, [(h["epoch"], h["loss"]) for h in old["history"]])

    def test_resumption_and_two_external_weights(self):
        first = self.invoke("--model", "mlp", "--epochs", "1")
        resumed = self.invoke("--model", "mlp", "--epochs", "2", "--resume",
                              str(first / "mlp/checkpoint.pt"))
        task = read_json(resumed / "dise.json")["tasks"]["mlp"]
        self.assertEqual(task["epoch_completed"], 2)
        self.assertEqual(task["checkpoint"]["epoch_completed"], 2)
        self.assertNotIn(str(first), (resumed / "dise.json").read_text())
        weights = ["--weights", f"mlp={first / 'mlp/weights.pt'}",
                   "--weights", f"mlp={resumed / 'mlp/weights.pt'}"]
        for predict in (False, True):
            out = self.invoke(*weights, *(["--predict"] if predict else []))
            tasks = read_json(out / "dise.json")["tasks"]
            self.assertNotIn(str(self.root), (out / "dise.json").read_text())
            for name in ("mlp-1", "mlp-2"):
                task = tasks[name]
                self.assertEqual(task["predictions"], f"{name}/predictions.json")
                self.assertFalse({"weights", "checkpoint", "epoch_completed"} & task.keys())
                self.assertEqual(task["split"], "predict" if predict else "test")
                if predict:
                    self.assertFalse(task.get("metrics"))
                else:
                    result = read_predictions(out / task["predictions"])
                    self.assertEqual(task["metrics"]["test.accuracy"], result.value)

    def test_missing_weight_marks_only_failed_model(self):
        first = self.invoke("--model", "mlp", "--epochs", "1")
        with self.assertRaises(FileNotFoundError):
            self.invoke("--weights", f"mlp={first / 'mlp/weights.pt'}",
                        "--weights", f"mlp={self.root / 'private-missing.pt'}")
        failed, = set(self.root.iterdir()) - {first}
        tasks = read_json(failed / "dise.json")["tasks"]
        self.assertEqual(tasks["mlp-1"]["phase"], "completed")
        self.assertEqual(tasks["mlp-2"]["phase"], "failed")
        self.assertNotIn("predictions", tasks["mlp-2"])
        self.assertNotIn("comparison", tasks)
        for filename in ("dise.json", "metrics.jsonl"):
            text = (failed / filename).read_text()
            self.assertNotIn("private-missing", text)
            self.assertNotIn(str(self.root), text)

    def test_starter_custom_step(self):
        with patch.object(sys, "argv", ["starter", "--device", "cpu"]):
            starter.main()
        out, = self.root.iterdir()
        task = read_json(out / "dise.json")["tasks"]["linear"]
        self.assertEqual(task["phase"], "completed")
        self.assertEqual(task["epoch_completed"], 1)
        self.assertEqual(task["weights"], "weights.pt")
        self.assertNotIn("checkpoint", task)
        self.assertEqual(task["count"], 2)
        result = read_predictions(out / task["predictions"])
        self.assertEqual(task["metrics"]["test.accuracy"], result.value)

    def test_compare_without_site_packages_or_sample_details(self):
        for name, value in (("a", 0), ("b", 1)):
            (self.root / f"{name}.csv").write_text(f"id,prediction\nprivate-id,{value}\n")
        (self.root / "c.csv").write_text("id,prediction\nprivate-other,1\n")
        script = Path(__file__).resolve().parents[1] / "compare.py"
        done = subprocess.run(
            [sys.executable, "-S", "-B", script, "a.csv", "b.csv", "c.csv", "--dataset", "private-data",
             "--version", "1", "--split", "test", "--task", "classification", "--out", "review"],
            cwd=self.root, capture_output=True, text=True,
        )
        self.assertEqual(done.returncode, 1, done.stderr)
        out = self.root / "review"
        summary = read_json(out / "dise.json")
        self.assertNotIn("device", summary)
        self.assertNotIn("private-", (out / "dise.json").read_text())
        task = summary["tasks"]["comparison"]
        self.assertNotIn("epoch_completed", task)
        self.assertEqual(task["phase"], "completed")
        self.assertEqual(task["metrics"], {"comparison.pairs": 2, "comparison.blocked": 1})
        self.assertEqual(task["report"], "report.json")
        self.assertEqual(read_json(out / task["report"])["pairs"][0]["disagreements"], 1)
