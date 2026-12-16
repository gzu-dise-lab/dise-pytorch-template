import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from framework.adapters import runtime


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        environ = patch.dict(os.environ, {}, clear=True)
        environ.start()
        self.addCleanup(environ.stop)

    def test_import_public_api_without_packages(self):
        code = """
from framework.api import runtime, compare
import sys
assert runtime(device='cpu', out=sys.argv[1]).device == 'cpu'
assert 'torch' not in sys.modules and 'ignite' not in sys.modules
"""
        subprocess.run([sys.executable, "-B", "-S", "-c", code, self.base], check=True)

    def test_fallback_and_no_data_directory_creation(self):
        os.environ.update(GZU_DISE_DATA_DIR=" ", WORLD_SIZE="", LOCAL_RANK=" ")
        with patch.dict(sys.modules, {"torch": None}):
            context = runtime(out=self.base)
        self.assertEqual(context.data_dir, Path("data"))
        self.assertFalse(context.has_data)
        self.assertEqual(context.device, "cpu")
        self.assertEqual((context.world_size, context.rank, context.local_rank), (1, 0, 0))

    def test_platform_and_overrides(self):
        os.environ.update(GZU_DISE_RESULTS_DIR=str(self.base / "out"),
                          GZU_DISE_DATA_DIR=str(self.base / "input"),
                          GZU_DISE_RUN_ID="job-17", WORLD_SIZE="4", RANK="3", LOCAL_RANK="1")
        first = runtime("cpu")
        second = runtime("cpu")
        self.assertEqual(first.output_dir.parent, self.base / "out")
        self.assertIn("rank3", first.output_dir.name)
        self.assertTrue(first.output_dir.is_dir())
        self.assertTrue(second.output_dir.is_dir())
        self.assertNotEqual(first.output_dir, second.output_dir)
        self.assertEqual(first.run_id, "job-17")
        self.assertTrue(first.has_data)
        self.assertEqual(first.data_dir, self.base / "input")
        self.assertFalse(first.data_dir.exists())
        override = runtime("cpu", data="custom", out=self.base)
        self.assertEqual(override.output_dir.parent, self.base)
        self.assertEqual(override.data_dir, Path("custom"))

    def test_unsafe_run_id(self):
        os.environ["GZU_DISE_RUN_ID"] = "../../escaped"
        output = runtime("cpu", out=self.base).output_dir
        self.assertEqual(output.resolve().parent, self.base.resolve())
        self.assertNotIn("escaped", output.name)

    def test_invalid_process_values(self):
        for name, value in (("WORLD_SIZE", "0"), ("RANK", "1"), ("LOCAL_RANK", "-1"),
                            ("RANK", "abc"), ("LOCAL_RANK", "2")):
            with self.subTest(name=name, value=value), patch.dict(os.environ, {name: value}):
                with self.assertRaises(ValueError):
                    runtime("cpu", out=self.base)
        self.assertFalse(list(self.base.iterdir()))

    def test_cuda_uses_logical_indices(self):
        os.environ.update(WORLD_SIZE="2", RANK="1", LOCAL_RANK="1", CUDA_VISIBLE_DEVICES="4,7")
        torch = Mock()
        torch.cuda.device_count.return_value = 2
        torch.cuda.is_available.return_value = True
        with patch.dict(sys.modules, {"torch": torch}):
            self.assertEqual(runtime(out=self.base).device, "cuda:1")
            self.assertEqual(runtime("cuda:0", out=self.base).device, "cuda:0")
            with self.assertRaises(RuntimeError):
                runtime("cuda:4", out=self.base)
            torch.cuda.is_available.return_value = False
            with self.assertRaises(RuntimeError):
                runtime("cuda", out=self.base)
            self.assertEqual(runtime(out=self.base).device, "cpu")

    def test_input_is_read_only_even_via_symlink(self):
        data = self.base / "input"
        data.mkdir()
        alias = self.base / "alias"
        alias.symlink_to(data, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "只读"):
            runtime("cpu", data, alias / "results")
        os.environ.update(GZU_DISE_DATA_DIR=str(alias), GZU_DISE_RESULTS_DIR=str(data))
        with self.assertRaisesRegex(ValueError, "只读"):
            runtime("cpu")
        self.assertFalse(list(data.iterdir()))

    def test_cuda_without_torch(self):
        with patch.dict(sys.modules, {"torch": None}), self.assertRaisesRegex(RuntimeError, "CUDA"):
            runtime("cuda", out=self.base)

    def test_input_path(self):
        from framework.api import input_path

        self.assertEqual(input_path("@data/a.csv"), Path("data/a.csv"))
        source = self.base / "input"
        source.mkdir()
        os.environ["GZU_DISE_DATA_DIR"] = str(source)
        self.assertEqual(input_path("@data/a.csv"), source / "a.csv")
        self.assertEqual(input_path("@data/a.csv", self.base), self.base / "a.csv")
        self.assertEqual(input_path("a.csv"), Path("a.csv"))
        self.assertEqual(input_path(self.base), self.base)
        (source / "escape").symlink_to(self.base, target_is_directory=True)
        for name in ("@data/", "@data/../x", "@data//tmp/x", "@data/escape/x"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                input_path(name)
