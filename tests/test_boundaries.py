"""检查官方模块的静态依赖。用户的 projects/ 无须遵循示例布局。"""

import ast
import subprocess
import sys
import unittest
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _imports(node, package):
    if isinstance(node, ast.Import):
        yield from (alias.name for alias in node.names)
    elif isinstance(node, ast.ImportFrom):
        base = resolve_name("." * node.level + (node.module or ""), package)
        # from framework import core 也会引入 framework.core。
        for alias in node.names:
            yield f"{base}.{alias.name}"


def _violations(path, source):
    package = ".".join(path.parent.parts)
    owner = ".".join(path.with_suffix("").parts[:2])
    internal = owner.startswith("framework.")
    for node in ast.walk(ast.parse(source, filename=str(path))):
        if (owner != "framework.adapters" and isinstance(node, ast.Constant)
                and isinstance(node.value, str) and node.value.startswith("GZU_DISE_")):
            yield node.lineno, node.value

        for name in _imports(node, package):
            root = name.split(".")[0]
            layer = ".".join(name.split(".")[:2])
            if root == "projects" or (internal and root in {"examples", "run", "compare"}):
                yield node.lineno, name
            elif root == "framework":
                if not internal and layer != "framework.api":
                    yield node.lineno, name
                elif internal and owner != "framework.api" and layer != owner:
                    yield node.lineno, name
            elif owner == "framework.core" and root not in sys.stdlib_module_names:
                yield node.lineno, name


class BoundariesTest(unittest.TestCase):
    def test_official_modules(self):
        paths = [ROOT / "run.py", ROOT / "compare.py"]
        for directory in ("framework", "examples"):
            paths.extend((ROOT / directory).rglob("*.py"))
        for path in paths:
            relative = path.relative_to(ROOT)
            with self.subTest(path=relative):
                self.assertEqual(list(_violations(relative, path.read_text(encoding="utf-8"))), [])

    def test_rejected_dependencies(self):
        for path, source in [
            ("framework/core/x.py", "from torch import nn"),
            ("framework/core/x.py", "import os, ignite.engine as e"),
            ("framework/training/x.py", "from .. import adapters"),
            ("framework/adapters/x.py", "from ..api import fit"),
            ("framework/api.py", "from examples import cnn"),
            ("framework/api.py", "import projects.mine"),
            ("examples/x.py", "from framework import training"),
            ("examples/x.py", "import framework.core as api"),
            ("examples/x.py", "import projects.mine"),
            ("compare.py", "from framework.core import compare"),
            ("run.py", "os.environ['GZU_DISE_DATA_DIR']"),
        ]:
            with self.subTest(path=path, source=source):
                self.assertTrue(list(_violations(Path(path), source)))

    def test_compare_without_site_packages(self):
        code = """
import sys
from framework.api import Protocol, evaluate, compare, read_predictions
protocol = Protocol("demo", "test", "classification")
runs = [evaluate(name, int, [("sample", i)], protocol=protocol)
        for i, name in enumerate(("a", "b"))]
assert compare(runs)["pairs"][0]["disagreements"] == 1
assert "torch" not in sys.modules and "ignite" not in sys.modules
"""
        subprocess.run([sys.executable, "-E", "-S", "-B", "-c", code], cwd=ROOT, check=True)
