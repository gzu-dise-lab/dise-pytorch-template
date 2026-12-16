"""在临时目录中走通示例入口，无需下载数据或访问平台。"""

import json
import os
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from examples import experiment
from framework.api import read_predictions
from run import main


class ExamplesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        env = patch.dict(os.environ, {"GZU_DISE_DATA_DIR": "", "WORLD_SIZE": "1",
                                      "RANK": "0", "LOCAL_RANK": "0"})
        env.start()
        self.addCleanup(env.stop)

    def invoke(self, *args):
        return main(["--device", "cpu", "--out", str(self.root), *args])

    def test_training_and_reevaluation(self):
        out = self.invoke()
        report = json.loads((out / "comparison/report.json").read_text())
        self.assertEqual([r["name"] for r in report["runs"]], ["mlp", "cnn"])
        self.assertEqual(report["pairs"][0]["count"], 64)
        self.assertTrue((out / "comparison/differences.csv").is_file())
        saved = out / "cnn"
        fresh = self.invoke("--weights", f"cnn={saved / 'weights.pt'}",
                            "--weights", f"cnn={saved / 'checkpoint.pt'}")
        original = read_predictions(saved / "predictions.json")
        for name in ("cnn-1", "cnn-2"):
            reloaded = read_predictions(fresh / name / "predictions.json")
            self.assertEqual(original.predictions, reloaded.predictions)
            self.assertEqual(original.value, reloaded.value)
            self.assertFalse((fresh / name / "weights.pt").exists())

    def test_release_optimizer_before_next_model(self):
        references = []
        real_fit = experiment.fit
        build_cnn = experiment.MODELS["cnn"]

        def track(model, loader, optimizer, *args, **kwargs):
            references.extend([weakref.ref(model), weakref.ref(optimizer)])
            return real_fit(model, loader, optimizer, *args, **kwargs)

        def check_then_build():
            self.assertEqual([ref() for ref in references], [None, None])
            return build_cnn()

        with patch.object(experiment, "fit", track), patch.dict(experiment.MODELS, {"cnn": check_then_build}):
            self.invoke("--epochs", "1")

    def test_synthetic_samples_with_external_weights_only(self):
        first = self.invoke("--model", "mlp", "--epochs", "1")
        mounted = self.root / "mounted"
        mounted.mkdir()
        for file in ("weights.pt", "checkpoint.pt"):
            (mounted / file).write_bytes((first / "mlp" / file).read_bytes())

        with patch.dict(os.environ, {"GZU_DISE_DATA_DIR": str(mounted)}):
            with self.assertRaises(FileNotFoundError):
                self.invoke("--weights", "mlp=@data/weights.pt")
            fresh = self.invoke("--synthetic", "--weights", "mlp=@data/weights.pt")
            resumed = self.invoke("--synthetic", "--model", "mlp", "--epochs", "2",
                                  "--resume", "@data/checkpoint.pt")

        original = read_predictions(first / "mlp/predictions.json")
        loaded = read_predictions(fresh / "mlp/predictions.json")
        self.assertEqual(original.predictions, loaded.predictions)
        self.assertEqual(original.protocol, loaded.protocol)
        summary = json.loads((resumed / "run.json").read_text())
        self.assertEqual(summary["runs"]["mlp"]["history"][0]["epoch"], 2)
        self.assertEqual(summary["sample_source"], "synthetic")
        self.assertEqual(summary["data_dir"], str(mounted.resolve()))
        self.assertEqual(summary["data_dir_source"], "environment")
        self.assertEqual(summary["torch_version"], str(torch.__version__))

    def test_resume_matches_uninterrupted_training(self):
        first = self.invoke("--model", "mlp", "--epochs", "1")
        resumed = self.invoke("--model", "mlp", "--epochs", "2", "--resume",
                              str(first / "mlp/checkpoint.pt"))
        reference = self.invoke("--model", "mlp", "--epochs", "2")
        actual = torch.load(resumed / "mlp/weights.pt", weights_only=True)
        expected = torch.load(reference / "mlp/weights.pt", weights_only=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertFalse((resumed / "comparison").exists())

    def test_folder_and_unlabeled_prediction(self):
        root = self.root / "images"
        for split in ("train", "test"):
            for label in (0, 1):
                directory = root / split / str(label)
                directory.mkdir(parents=True)
                Image.new("L", (12, 20), label * 255).save(directory / "image.png")
        out = self.invoke("--data", str(root), "--model", "mlp", "--epochs", "1")
        self.assertEqual(len(read_predictions(out / "mlp/predictions.json").predictions), 2)
        unseen = self.root / "unseen"
        (unseen / "predict").mkdir(parents=True)
        Image.new("RGB", (20, 12)).save(unseen / "predict/new.jpg")
        models = unseen / "models"
        models.mkdir()
        (models / "a.pt").write_bytes((out / "mlp/weights.pt").read_bytes())
        weight = "mlp=@data/models/a.pt"
        with patch.dict(os.environ, {"GZU_DISE_DATA_DIR": str(unseen)}):
            fresh = self.invoke("--predict", "--weights", weight, "--weights", weight)
            with self.assertRaises(FileNotFoundError):
                self.invoke("--predict", "--weights", "mlp=@data/missing.pt")
        (root / "last.pt").write_bytes((out / "mlp/checkpoint.pt").read_bytes())
        resumed = self.invoke("--data", str(root), "--model", "mlp", "--epochs", "2",
                              "--resume", "@data/last.pt")
        run = json.loads((resumed / "run.json").read_text())["runs"]["mlp"]
        self.assertEqual(run["resume"], str((root / "last.pt").resolve()))
        self.assertEqual(run["history"][0]["epoch"], 2)
        result = read_predictions(fresh / "mlp-1/predictions.json")
        self.assertEqual(list(result.predictions), ["new.jpg"])
        self.assertIsNone(result.targets)
        self.assertIsNone(result.value)
        pair = json.loads((fresh / "comparison/report.json").read_text())["pairs"][0]
        self.assertNotIn("delta", pair)
        self.assertEqual(pair["disagreements"], 0)

    def test_invalid_inputs_do_not_trigger_training(self):
        with self.assertRaises(FileNotFoundError):
            self.invoke("--weights", f"cnn={self.root / 'missing.pt'}")
        empty = self.root / "empty"
        empty.mkdir()
        with patch.dict(os.environ, {"GZU_DISE_DATA_DIR": str(empty)}):
            with self.assertRaises(FileNotFoundError):
                self.invoke()
        with patch.dict(os.environ, {"WORLD_SIZE": "2"}):
            with self.assertRaisesRegex(RuntimeError, "单进程"):
                self.invoke()
        self.assertFalse(list(self.root.rglob("*.pt")))
