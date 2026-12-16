import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from framework.api import Protocol, evaluate, write_predictions


class CompareCLI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "report"

    def cli(self, *args, status=0):
        done = subprocess.run(
            [sys.executable, "-S", "-B", "compare.py", *args, "--out", self.out],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
        )
        self.assertEqual(done.returncode, status, done.stderr + done.stdout)
        return done.stdout

    def report(self):
        self.assertTrue((self.out / "differences.csv").is_file())
        return json.loads((self.out / "report.json").read_text(encoding="utf-8"))

    def prediction(self, directory, split="test"):
        result = evaluate("cnn", str, [("a", 1)], targets={"a": "1"},
                          protocol=Protocol("sample", split, "classification", version="1"))
        return write_predictions(result, self.root / directory / "predictions.json")

    def test_json_names_and_no_overwrite(self):
        files = self.prediction("a"), self.prediction("b")
        self.cli(*files, "--names", "old", "new", "--version", "2", status=2)
        self.cli(*files, "--names", "old", "new")
        original = self.report()
        self.assertEqual(original["pairs"][0]["candidate"], "new")
        self.cli(*files, "--names", "a", "b", status=2)
        self.assertEqual(self.report(), original)

    def test_blocked_preserves_measurements(self):
        output = self.cli(self.prediction("a"), self.prediction("b", "train"),
                          "--names", "A", "B", status=1)
        self.assertIn("protocol.split", output)
        self.assertEqual([r["value"] for r in self.report()["runs"]], [1, 1])

    def test_external_intersection_and_opt_in_labels(self):
        a, b = self.root / "a.csv", self.root / "b.jsonl"
        a.write_text("row_id,pred,label\n1,0,1\n2,1,1\n", encoding="utf-8")
        b.write_text('{"row_id":1,"pred":1,"label":1}\n', encoding="utf-8")
        args = [a, b, "--dataset", "d", "--version", "1", "--split", "test",
                "--task", "classification", "--intersection", "--id-column", "row_id",
                "--prediction-column", "pred"]
        self.cli(*args)
        pair = self.report()["pairs"][0]
        self.assertNotIn("delta", pair)
        self.assertEqual(pair["disagreements"], 1)
        self.out = self.root / "labeled"
        output = self.cli(*args, "--target-column", "label")
        self.assertIn("+100.0000", output)
        self.assertEqual(self.report()["pairs"][0]["delta"], 1)

    def test_mixed_labels_and_threshold(self):
        protocol = Protocol("d", "test", "classification", version="1",
                            labels=("0", "1"), threshold=0.5)
        saved = evaluate("stored", int, [("a", 1)], protocol=protocol, targets={"a": 1})
        a = write_predictions(saved, self.root / "stored.json")
        b = self.root / "other.csv"
        b.write_text("id,prediction,label\na,0,1\n", encoding="utf-8")
        args = [a, b, "--dataset", "d", "--version", "1", "--split", "test",
                "--task", "classification", "--target-column", "label"]
        self.cli(a, a, "--names", "A", "B", "--labels", "0", "1", status=2)
        self.cli(*args, "--labels", "0", "0", status=2)
        self.cli(*args, "--threshold", "nan", status=2)
        output = self.cli(*args, "--labels", "1", "0", "--threshold", "0.6", status=1)
        self.assertIn("protocol.threshold", output)
        self.assertIn("protocol.labels", output)
        self.assertEqual(self.report()["runs"][0]["protocol"]["labels"], ["0", "1"])
        self.out = self.root / "matched"
        self.cli(*args, "--labels", "0", "1", "--threshold", "0.5")
        self.assertEqual(self.report()["pairs"][0]["delta"], -1)

    def test_platform_inputs_with_relative_report(self):
        data = self.root / "mounted"
        data.mkdir()
        for name, value in (("a", 0), ("b", 1)):
            (data / f"{name}.csv").write_text(f"id,prediction\nx,{value}\n", encoding="utf-8")
        script = Path(__file__).resolve().parents[1] / "compare.py"
        env = dict(os.environ, GZU_DISE_DATA_DIR=str(data))
        subprocess.run(
            [sys.executable, "-S", "-B", script, "@data/a.csv", "@data/b.csv",
             "--dataset", "d", "--version", "1", "--split", "test", "--task", "classification",
             "--out", "reports/paired"],
            cwd=self.root, env=env, check=True, stdout=subprocess.PIPE,
        )
        self.out = self.root / "reports/paired"
        self.assertEqual(self.report()["pairs"][0]["disagreements"], 1)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["mounted", "reports"])
