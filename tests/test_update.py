"""用本地临时 Git 仓库验证更新，不访问 GitHub。"""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from update import TEMPLATE


@unittest.skipUnless(shutil.which("git"), "需要 Git")
class UpdateTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "official"
        self.local = Path(temp.name) / "personal"
        self.source.mkdir()
        self.env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
                        GIT_AUTHOR_NAME="Test", GIT_AUTHOR_EMAIL="test@example.org",
                        GIT_COMMITTER_NAME="Test", GIT_COMMITTER_EMAIL="test@example.org",
                        GIT_ALLOW_PROTOCOL="file")
        self.git(self.source, "init", "-b", "master")
        shutil.copy(Path(__file__).resolve().parents[1] / "update.py", self.source)
        (self.source / ".gitignore").write_text("data/\n")
        self.commit(self.source, "run.py", "original")
        self.git(self.source, "clone", ".", str(self.local))
        self.git(self.local, "remote", "set-url", "origin", "private")
        self.git(self.local, "config", f"url.{self.source.as_uri()}.insteadOf", TEMPLATE)

    def git(self, repo, *args):
        return subprocess.check_output(["git", *args], cwd=repo, env=self.env,
                                       stderr=subprocess.PIPE, text=True).strip()

    def commit(self, repo, name, content):
        path = repo / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(content)
        self.git(repo, "add", ".")
        self.git(repo, "commit", "-m", content)

    def run_update(self, success=True):
        result = subprocess.run([sys.executable, "-B", "update.py"], cwd=self.local,
                                env=self.env, capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def test_private_branch_and_repeat(self):
        self.commit(self.local, "projects/model.py", "mine")
        self.commit(self.source, "run.py", "new")
        self.run_update()
        self.assertEqual((self.local / "run.py").read_text(), "new")
        self.assertEqual((self.local / "projects/model.py").read_text(), "mine")
        self.assertEqual(self.git(self.local, "remote", "get-url", "origin"), "private")
        self.assertIn("已包含", self.run_update())

    def test_project_change_rejected(self):
        self.commit(self.source, "projects/other.py", "bad")
        self.assertIn("projects/", self.run_update(False))
        self.assertFalse((self.local / "projects").exists())

    def test_conflict_keeps_worktree_clean(self):
        self.commit(self.local, "run.py", "mine")
        self.commit(self.source, "run.py", "other")
        self.assertIn("预合并失败", self.run_update(False))
        self.assertEqual(self.git(self.local, "status", "--porcelain"), "")
        self.assertEqual((self.local / "run.py").read_text(), "mine")

    def test_uncommitted_work_then_fast_forward(self):
        self.commit(self.source, "run.py", "new")
        draft = self.local / "draft.py"
        draft.write_text("work")
        self.assertIn("git status", self.run_update(False))
        self.assertEqual(draft.read_text(), "work")
        draft.unlink()
        self.run_update()
        self.assertEqual(self.git(self.local, "rev-parse", "HEAD"),
                         self.git(self.source, "rev-parse", "HEAD"))

    def test_ignored_data_is_not_overwritten(self):
        self.commit(self.local, "projects/model.py", "mine")
        for repo, value in ((self.source, "remote"), (self.local, "private")):
            (repo / "data").mkdir()
            (repo / "data/sample").write_text(value)
        self.git(self.source, "add", "-f", "data/sample")
        self.git(self.source, "commit", "-m", "data")
        self.run_update(False)
        self.assertEqual((self.local / "data/sample").read_text(), "private")
