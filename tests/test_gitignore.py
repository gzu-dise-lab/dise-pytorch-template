"""只检查模板根规则，不读取用户项目或个人 Git 忽略配置。"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(shutil.which("git"), "未安装 Git")
class GitignoreTest(unittest.TestCase):
    def test_template_defaults(self):
        project = "projects/my_model/"
        tracked = [
            ".env.example", "examples/data.py", "projects/study/compare.py",
            *(project + name for name in (
                "train.py", "study.py", "requirements.txt", "config.yaml", "data.py",
                "src/data/loader.py", "src/models/net.py",
            )),
        ]
        generated = [
            base + folder + "/sample.json"
            for base in ("", project)
            for folder in ("data", "runs", "outputs", "checkpoints", ".gzu-dise")
        ]
        private = [
            base + name
            for base in ("", project, project + "src/nested/")
            for name in (
                ".env.local", "train.log", "a.pt", "b.pth", "c.ckpt", "d.safetensors",
                ".venv/pyvenv.cfg", "__pycache__/cache.bin",
            )
        ]
        ignored = generated + private
        with tempfile.TemporaryDirectory() as tmp:
            env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
            env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
            subprocess.run(["git", "init", "-q", "--template="], cwd=tmp, env=env, check=True)
            shutil.copyfile(Path(__file__).resolve().parents[1] / ".gitignore", Path(tmp) / ".gitignore")
            result = subprocess.run(
                ["git", "-c", f"core.excludesFile={os.devnull}", "check-ignore", "--no-index", "--stdin"],
                cwd=tmp, env=env, input="\n".join(tracked + ignored) + "\n",
                text=True, capture_output=True,
            )
            self.assertIn(result.returncode, (0, 1), result.stderr)
            self.assertCountEqual(result.stdout.splitlines(), ignored)
