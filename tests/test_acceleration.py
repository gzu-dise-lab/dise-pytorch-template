"""资源策略使用合成快照。独立循环和 fit 在 CPU 上实际更新参数。"""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from torch import nn

from framework.api import (PerformancePolicy, Resources, accelerator, fit,
                           performance_plan)
from framework.backends.resources import host_resources

GIB = 1024 ** 3
GPU = Resources("cuda:1", "RTX 5090 D", 16, 16 * GIB, 32 * GIB, 27 * GIB, True, True)


class ResourceTests(unittest.TestCase):
    def plan(self, info=GPU, policy=None):
        with patch("framework.api.backends.probe_resources", return_value=info):
            return performance_plan(info.device, policy)

    def test_allocated_gpu_and_native_precision(self):
        with (patch("torch.cuda.device") as context,
              patch("torch.cuda.mem_get_info", return_value=(27 * GIB, 32 * GIB)) as memory,
              patch("torch.cuda.get_device_name", return_value=GPU.name),
              patch("torch.cuda.get_device_capability", return_value=(12, 0)),
              patch("torch.cuda.is_bf16_supported", return_value=True),
              patch("framework.backends.available_shared_memory", return_value=None),
              patch("framework.backends.host_resources", return_value=(16, 16 * GIB))):
            plan = performance_plan("cuda:1")
        memory.assert_called_once_with(torch.device("cuda:1"))
        context.assert_called_once_with(torch.device("cuda:1"))
        self.assertEqual(plan.resources, GPU)
        self.assertEqual(plan.precision, "bf16")
        self.assertTrue(plan.non_blocking and plan.pin_memory)
        self.assertEqual(plan.loader_kwargs(), dict(num_workers=4, pin_memory=True, prefetch_factor=2))
        moved = Mock()
        accelerator(plan).move(moved)
        moved.to.assert_called_once_with(torch.device("cuda:1"), non_blocking=True)

    def test_limits_and_unknown(self):
        self.assertEqual(self.plan(replace(GPU, cpu_count=2)).num_workers, 1)
        self.assertEqual(self.plan(replace(GPU, available_ram=2 * GIB)).prefetch_factor, 1)
        self.assertEqual(self.plan(replace(GPU, shared_memory=64 * 1024 ** 2)).num_workers, 0)
        for ram in (0, None, 100):
            plan = self.plan(replace(GPU, available_ram=ram))
            self.assertEqual(plan.loader_kwargs(), dict(num_workers=0, pin_memory=False))
        self.assertEqual(self.plan(policy=PerformancePolicy(batch_bytes=2 * GIB)).num_workers, 0)

    def test_custom_policy_and_unsupported_options(self):
        def custom(info):
            return PerformancePolicy(precision="float32", num_workers=1, prefetch_factor=3,
                                     non_blocking=False, pin_memory=info.free_vram < GIB)
        plan = self.plan(policy=custom)
        self.assertEqual(plan.precision, "float32")
        self.assertFalse(plan.non_blocking or plan.pin_memory)
        self.assertEqual(plan.loader_kwargs(), dict(num_workers=1, prefetch_factor=3, pin_memory=False))
        old = replace(GPU, bf16=False)
        self.assertEqual(self.plan(old).precision, "fp16")
        self.assertEqual(self.plan(replace(old, fp16=False)).precision, "float32")
        for policy in (PerformancePolicy("bf16"), PerformancePolicy(num_workers=-1),
                       PerformancePolicy(num_workers=0, prefetch_factor=1)):
            with self.assertRaises(ValueError):
                self.plan(old, policy)

    def test_linux_cgroup_ancestors(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc, root = Path(tmp) / "proc", Path(tmp) / "group"
            (proc / "self").mkdir(parents=True)
            (proc / "self/cgroup").write_text("0::/team/job\n")
            (proc / "meminfo").write_text("MemAvailable: 8388608 kB\n")
            child = root / "team/job"
            child.mkdir(parents=True)
            (child / "cpu.max").write_text("max 100000")
            (child.parent / "cpu.max").write_text("250000 100000")
            (child / "memory.max").write_text("max")
            (child.parent / "memory.max").write_text(str(4 * GIB))
            (child.parent / "memory.current").write_text(str(3 * GIB))
            with patch("os.cpu_count", return_value=32), patch(
                    "os.sched_getaffinity", create=True, return_value=set(range(6))):
                self.assertEqual(host_resources(proc, root), (2, GIB))

    def test_scaler_round_trip(self):
        with patch("framework.backends.cuda.grad_scaler") as factory:
            scaler = factory.return_value
            scaler.state_dict.return_value = {"scale": 1024}
            engine = accelerator(self.plan(replace(GPU, bf16=False)))
            loss, optimizer = Mock(), Mock()
            engine.backward(loss)
            engine.unscale_(optimizer)
            engine.step(optimizer)
            scaler.scale.assert_called_once_with(loss)
            scaler.scale.return_value.backward.assert_called_once()
            scaler.step.assert_called_once_with(optimizer)
            scaler.update.assert_called_once()
            engine.load_state_dict(engine.state_dict())
            scaler.load_state_dict.assert_called_once_with({"scale": 1024})


class LoopTests(unittest.TestCase):
    def test_cpu_independent_and_fit_match(self):
        plan = performance_plan("cpu", PerformancePolicy(num_workers=0))
        self.assertEqual(plan.precision, "float32")
        engine = accelerator(plan)
        first, second = nn.Linear(2, 1), nn.Linear(2, 1)
        second.load_state_dict(first.state_dict())
        x, y = torch.ones(2, 2), torch.ones(2, 1)
        loss_fn = nn.MSELoss()
        opt = torch.optim.SGD(first.parameters(), lr=0.1)
        opt.zero_grad()
        with engine.autocast():
            loss = loss_fn(first(engine.move(x)), engine.move(y))
        engine.backward(loss)
        engine.step(opt)
        with tempfile.TemporaryDirectory() as tmp:
            saved = Path(tmp) / "checkpoint.pt"
            fit(second, [(x, y)], torch.optim.SGD(second.parameters(), lr=0.1), loss_fn,
                epochs=1, policy=plan, checkpoint=saved)
            self.assertEqual(torch.load(saved, weights_only=True)["acceleration"], engine.state_dict())
        for actual, expected in zip(first.parameters(), second.parameters()):
            self.assertTrue(torch.equal(actual, expected))

    def test_standalone_without_ignite(self):
        import sys
        with patch.dict(sys.modules, {"ignite": None, "ignite.engine": None}):
            engine = accelerator(performance_plan("cpu"))
            with engine.autocast():
                x = engine.move(torch.tensor([1], dtype=torch.long))
                self.assertEqual(x.dtype, torch.long)

    def test_plan_mismatch_and_custom_step(self):
        model = nn.Linear(1, 1)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        with self.assertRaisesRegex(ValueError, "Plan"):
            fit(model, [], opt, nn.MSELoss(), epochs=1, device="cuda:0", policy=performance_plan("cpu"))
        with self.assertRaisesRegex(ValueError, "step"):
            fit(model, [], opt, step=Mock(), epochs=1, policy=PerformancePolicy())
