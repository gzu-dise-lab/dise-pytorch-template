"""真实 CPU 训练状态与模拟 CUDA。无需连接平台或使用实体 GPU。"""

import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

import torch

from framework import backends
from framework.api import device_info, fit, reporter, runtime


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {}, clear=True))

    def test_platform_gpu_requires_cuda_before_output_creation(self):
        os.environ["GZU_DISE_RUN_ID"] = "job-8"
        unavailable = Mock()
        unavailable.cuda.is_available.return_value = False
        for visible in ("4", "GPU-1234", "MIG-1234"):
            os.environ["CUDA_VISIBLE_DEVICES"] = visible
            for module in (None, unavailable):
                with self.subTest(visible=visible, module=module), patch.dict(sys.modules, {"torch": module}):
                    with self.assertRaisesRegex(RuntimeError, "CUDA"):
                        runtime(out=self.root)
        self.assertFalse(list(self.root.iterdir()))
        self.assertEqual(runtime("cpu", out=self.root).device, "cpu")

    def test_visibility_alone_and_empty_gpu_allocations_allow_cpu(self):
        with patch.dict(sys.modules, {"torch": None}):
            os.environ["CUDA_VISIBLE_DEVICES"] = "1"
            self.assertEqual(runtime(out=self.root).device, "cpu")
            os.environ["GZU_DISE_RUN_ID"] = "job-9"
            for visible in ("", " -1 ", "none", "NoDevFiles", "void"):
                os.environ["CUDA_VISIBLE_DEVICES"] = visible
                self.assertEqual(runtime(out=self.root).device, "cpu")

    def test_gpu_metadata_and_random_state_use_logical_device(self):
        os.environ.update(GZU_DISE_RUN_ID="job-10", CUDA_VISIBLE_DEVICES="7")
        gpu = Mock()
        gpu.cuda.device_count.return_value = 1
        gpu.cuda.is_available.return_value = True
        gpu.cuda.get_device_name.return_value = "GPU model"
        gpu.version.cuda = "12.3"
        with patch.dict(sys.modules, {"torch": gpu}):
            ctx = runtime(out=self.root)
            self.assertEqual(ctx.device, "cuda:0")
            self.assertEqual(device_info(ctx.device), {"device_name": "GPU model", "cuda_version": "12.3"})
            gpu.cuda.get_device_name.assert_called_once_with("cuda:0")
            reporter(ctx)
            summary = json.loads((ctx.output_dir / "dise.json").read_text())
            self.assertEqual((summary["device"], summary["device_name"]), ("cuda:0", "GPU model"))
            device = torch.device("cuda:0")
            state = backends.get_rng_state(device)
            self.assertEqual(state, {"torch": gpu.get_rng_state.return_value,
                                     "cuda": gpu.cuda.get_rng_state.return_value})
            gpu.cuda.get_rng_state.assert_called_once_with(device)
            backends.set_rng_state(device, state)
            gpu.set_rng_state.assert_called_once_with(state["torch"])
            gpu.cuda.set_rng_state.assert_called_once_with(state["cuda"], device)


class TrainingEventsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(random.setstate, random.getstate())
        self.model = torch.nn.Linear(1, 1)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.5)

    def test_old_checkpoint_and_progress_across_a_long_epoch(self):
        saved = self.root / "old.pt"
        target = self.root / "new.pt"
        torch.save({
            "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
            "optimizer_type": "torch.optim.sgd.SGD", "epoch": 1, "iteration": 3,
            "rng": {"python": random.getstate(), "torch": torch.get_rng_state()},
        }, saved)
        task = Mock()
        with patch("framework.training.trainer.monotonic", return_value=0) as clock:
            def step(model, batch, optimizer, device):
                clock.return_value = batch
                return batch

            fit(self.model, [1, 6, 8], self.optimizer, epochs=2, step=step,
                resume=saved, checkpoint=target, task=task)
        self.assertEqual(task.update.call_args_list, [
            call("training", epoch_completed=1, epochs_total=2, step=3),
            call("training", epoch_completed=1, epochs_total=2, step=5),
            call("training", epoch_completed=2, epochs_total=2, step=6, metrics={"train.loss": 5.0}),
            call("training", epoch_completed=2, epochs_total=2, step=6, checkpoint=target),
        ])
        state = torch.load(target, weights_only=True)
        self.assertEqual(state["iteration"], 6)
        self.assertEqual(set(state["rng"]), {"torch", "python"})

    def test_failed_save_never_reports_checkpoint(self):
        task = Mock()
        with patch("torch.save", side_effect=OSError("disk full")), self.assertRaises(OSError):
            fit(self.model, [1], self.optimizer, epochs=1, step=lambda *args: 1,
                checkpoint=self.root / "checkpoint.pt", task=task)
        self.assertTrue(task.update.called)
        self.assertFalse(any("checkpoint" in entry.kwargs for entry in task.update.call_args_list))
