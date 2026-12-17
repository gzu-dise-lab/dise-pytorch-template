"""从公开模板更新当前分支，保留个人仓库的远端配置。"""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TEMPLATE = "https://github.com/gzu-dise-lab/dise-pytorch-template.git"


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        encoding="utf-8", errors="replace",
    )
    if result.returncode:
        detail = (result.stderr + result.stdout).strip()
        raise RuntimeError(detail or f"git {args[0]} 失败")
    return result.stdout.rstrip("\n")


def update() -> None:
    """预检官方 master 的合并结果，成功后只更新本地当前分支。"""
    if not (ROOT / ".git").exists() or _git("rev-parse", "--show-prefix"):
        raise RuntimeError("请在完整的模板 Git 仓库中运行，不能使用 ZIP 副本。")
    branch = _git("branch", "--show-current")
    if not branch:
        raise RuntimeError("请先切换到需要更新的本地分支。")
    git_dir = Path(_git("rev-parse", "--absolute-git-dir"))
    for marker in ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "rebase-merge",
                   "rebase-apply", "sequencer", "BISECT_START"):
        if (git_dir / marker).exists():
            raise RuntimeError("请先完成正在进行的 Git 操作。")
    if _git("status", "--porcelain", "--untracked-files=normal"):
        raise RuntimeError("存在未提交或未跟踪的文件，请先运行 git status 检查并保存改动。")

    head = _git("rev-parse", "HEAD")
    print(f"正在为 {branch} 获取官方模板 master…", flush=True)
    _git("fetch", "--no-tags", "--no-recurse-submodules", TEMPLATE, "refs/heads/master")
    target = _git("rev-parse", "--verify", "FETCH_HEAD^{commit}")
    try:
        base = _git("merge-base", head, target)
    except RuntimeError as exc:
        raise RuntimeError("找不到共同历史，请检查是否为浅克隆或独立初始化的仓库。") from exc
    if base == target:
        print("当前分支已包含官方最新更新。")
        return

    # 预演不会写工作区或索引。检查合并后的树，覆盖目录重命名带来的间接变更。
    try:
        tree = _git("merge-tree", "--write-tree", head, target).splitlines()[0]
    except RuntimeError as exc:
        raise RuntimeError(f"预合并失败，请检查冲突及 Git 版本（需 2.38+）。\n{exc}") from exc
    if _git("diff", "--name-only", "--no-renames", head, tree, "--", ":(icase)projects"):
        raise RuntimeError("此次合并会改变 projects/，已停止更新。")
    # 非快进合并时，单靠 --no-overwrite-ignore 仍可能覆盖忽略的文件。
    added = _git("diff", "--name-only", "--no-renames", "--diff-filter=A", "-z", head, tree)
    for name in added.split("\0"):
        if not name:
            continue
        path = ROOT / name
        if path.exists() or path.is_symlink():
            raise RuntimeError(f"新增路径与本地文件重名，已停止更新。{name}")
        for parent in path.parents:
            if parent == ROOT:
                break
            if parent.is_symlink() or (parent.exists() and not parent.is_dir()):
                raise RuntimeError(f"新增路径的父目录被占用，已停止更新。{name}")
    if _git("rev-parse", "HEAD") != head or _git("branch", "--show-current") != branch:
        raise RuntimeError("当前分支已变化，请检查后重新运行。")
    print(_git("merge", "--ff", "--no-edit", "--no-autostash", "--no-overwrite-ignore",
               "-s", "ort", "-m", f"合并官方模板 {target[:12]}", target))
    print(f"本地 {branch} 已更新，未推送。更新前版本 {head[:12]}。")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    try:
        update()
    except (OSError, RuntimeError) as error:
        sys.exit(f"更新停止。{error}")
