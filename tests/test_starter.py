"""模拟复制 starter 到两个独立项目。临时仓库内没有 examples。"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class StarterTest(unittest.TestCase):
    def test_copy_train_and_compare(self):
        template = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(template / "framework", root / "framework")
            shutil.copy(template / "compare.py", root)
            env = dict(os.environ, GZU_DISE_DATA_DIR="", WORLD_SIZE="1", RANK="0", LOCAL_RANK="0")
            files = []
            for name in ("my_trial", "another_trial"):
                shutil.copytree(template / "examples/starter", root / "projects" / name)
                subprocess.run(
                    [sys.executable, "-B", "-m", f"projects.{name}.run",
                     "--device", "cpu", "--out", name],
                    cwd=root, env=env, check=True, stdout=subprocess.PIPE,
                )
                path, = (root / name).glob("*/predictions.json")
                self.assertTrue(path.with_name("weights.pt").is_file())
                files.append(path)

            subprocess.run(
                [sys.executable, "-S", "-B", "compare.py", *files, "--out", "report"],
                cwd=root, env=env, check=True, stdout=subprocess.PIPE,
            )
            report = json.loads((root / "report/report.json").read_text(encoding="utf-8"))
            self.assertEqual([r["name"] for r in report["runs"]], ["my_trial", "another_trial"])
            self.assertEqual(report["pairs"][0]["count"], 2)
            self.assertEqual(report["pairs"][0]["delta"], 0)

    def test_reject_multi_process_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, WORLD_SIZE="2", RANK="1", LOCAL_RANK="1", GZU_DISE_DATA_DIR="")
            result = subprocess.run(
                [sys.executable, "-B", "-m", "examples.starter.run", "--device", "cpu", "--out", tmp],
                cwd=Path(__file__).resolve().parents[1], env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("WORLD_SIZE", result.stderr)
            self.assertFalse(any(p.is_file() for p in Path(tmp).rglob("*")))
