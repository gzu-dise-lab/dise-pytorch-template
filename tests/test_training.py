import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from framework.training import fit, load_weights, save_weights


def setup_run():
    model = nn.Sequential(nn.Dropout(0.25), nn.Linear(2, 1))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    data = TensorDataset(torch.arange(8).float().view(4, 2) / 8, torch.ones(4, 1))
    loader = DataLoader(data, 2, shuffle=True, generator=torch.Generator().manual_seed(11))
    return model, loader, optimizer


class TrainingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "model.pth"
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(random.setstate, random.getstate())
        torch.manual_seed(13)
        self.model, self.loader, self.opt = setup_run()

    def test_import_without_ignite(self):
        subprocess.run([sys.executable, "-B", "-c",
                        "import sys; sys.modules['ignite'] = None; import framework.training"],
                       check=True)

    def test_plain_nested_and_explicit(self):
        target, _, _ = setup_run()
        weights = self.model.state_dict()
        save_weights(self.model, self.path)
        for key in (None, "model", "state_dict", "author"):
            if key:
                torch.save({key: weights}, self.path)
            target[1].reset_parameters()
            load_weights(target, self.path, key=key if key == "author" else None)
            self.assertTrue(torch.equal(target[1].weight, self.model[1].weight))
        torch.save({"model": weights, "state_dict": weights}, self.path)
        with self.assertRaisesRegex(ValueError, "key"):
            load_weights(target, self.path)
        load_weights(target, self.path, key="model")

    def test_errors_preserve_model_and_file(self):
        with self.assertRaises(FileNotFoundError):
            load_weights(self.model, self.path)
        before = self.model[1].weight.detach().clone()
        torch.save({"1.weight": before + 1, "1.bias": torch.ones(3)}, self.path)
        with self.assertRaisesRegex(RuntimeError, "size mismatch"):
            load_weights(self.model, self.path)
        self.assertTrue(torch.equal(self.model[1].weight, before))
        torch.save({"bad": before}, self.path)
        with self.assertRaisesRegex(RuntimeError, "(?s)Missing.*Unexpected"):
            load_weights(self.model, self.path)
        content = self.path.read_bytes()
        with self.assertRaises(FileExistsError):
            save_weights(self.model, self.path)
        with self.assertRaises(FileExistsError):
            fit(self.model, self.loader, self.opt, nn.MSELoss(), epochs=1, checkpoint=self.path)
        self.assertEqual(self.path.read_bytes(), content)

    def test_resume_matches_native_dropout_shuffle_momentum(self):
        def criterion(output, target):
            return nn.functional.mse_loss(output, target) * random.random()

        random.seed(7)
        for _ in range(3):
            for x, y in self.loader:
                self.opt.zero_grad()
                criterion(self.model(x), y).backward()
                self.opt.step()

        torch.manual_seed(13)
        random.seed(7)
        first = setup_run()
        logs = fit(*first, criterion, epochs=1, checkpoint=self.path)
        model, loader, opt = setup_run()
        load_weights(model, self.path)
        self.assertTrue(torch.equal(model[1].weight, first[0][1].weight))
        random.seed(42)
        logs += fit(model, loader, opt, criterion, epochs=3, resume=self.path)
        self.assertEqual([row["epoch"] for row in logs], [1, 2, 3])
        for actual, expected in zip(model.parameters(), self.model.parameters()):
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(opt.state[actual]["momentum_buffer"],
                                        self.opt.state[expected]["momentum_buffer"]))

    def test_weights_alone_cannot_resume(self):
        save_weights(self.model, self.path)
        with self.assertRaisesRegex(ValueError, "load_weights"):
            fit(self.model, self.loader, self.opt, nn.MSELoss(), epochs=2, resume=self.path)

    def test_custom_update_once(self):
        calls = []

        def update(model, batch, optimizer, device):
            calls.append(batch)
            self.assertEqual(device, torch.device("cpu"))
            optimizer.zero_grad()
            model[1].bias.sum().backward()
            optimizer.step()
            return float(batch)

        before = self.model[1].bias.item()
        logs = fit(self.model, [1, 3], self.opt, epochs=1, step=update)
        self.assertEqual(calls, [1, 3])
        self.assertAlmostEqual(self.model[1].bias.item(), before - 0.029)
        self.assertEqual(logs, [{"epoch": 1, "loss": 2.0}])
        with self.assertRaises(ValueError):
            fit(self.model, self.loader, self.opt, nn.MSELoss(), epochs=1, step=update)

    def test_nonfinite_stops_before_default_update(self):
        args = self.model, self.loader, self.opt
        with self.assertRaisesRegex(FloatingPointError, "epoch=1, iteration=1"):
            fit(*args, lambda x, y: x.sum() * float("nan"), epochs=1, checkpoint=self.path)
        self.assertFalse(self.path.exists())
        self.assertFalse(self.opt.state)
        with self.assertRaises(FloatingPointError):
            fit(*args, epochs=1, step=lambda *args: float("inf"))
