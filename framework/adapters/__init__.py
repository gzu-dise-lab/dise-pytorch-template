"""读取当前进程的环境。启动进程与分布式同步由调用方负责。"""

import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import mkdtemp


@dataclass(frozen=True)
class Runtime:
    device: str
    data_dir: Path
    output_dir: Path
    run_id: str
    world_size: int
    rank: int
    local_rank: int
    has_data: bool


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def input_path(path: str | Path, data: str | Path | None = None) -> Path:
    """只解析 @data/ 下的相对路径。普通路径仍相对于当前工作目录。"""
    raw = str(path)
    if not raw.startswith("@data/"):
        return Path(path)
    relative = Path(raw.removeprefix("@data/"))
    if not relative.parts or relative.anchor or ".." in relative.parts:
        raise ValueError(f"@data/ 后需要输入目录内的相对路径，收到 {raw!r}")
    root = Path(data or _env("GZU_DISE_DATA_DIR") or "data")
    source = root / relative
    if not source.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"输入路径越出数据目录，收到 {raw!r}")
    return source


def _number(name: str, default: int) -> int:
    value = _env(name)
    if not value:
        return default
    if not value.isascii() or not value.isdecimal():
        raise ValueError(f"{name} 应为非负整数")
    return int(value)


def platform_run_id() -> str:
    return _env("GZU_DISE_RUN_ID")


def create_runtime(
    device: str,
    data: str | Path | None,
    out: str | Path | None,
    select_device: Callable[[str, int], str],
) -> Runtime:
    """读取平台资源，先核对设备，成功后再创建独立目录。"""
    world = _number("WORLD_SIZE", 1)
    rank = _number("RANK", 0)
    local = _number("LOCAL_RANK", 0)
    if not 0 <= rank < world or local >= world:
        raise ValueError("RANK 和 LOCAL_RANK 应小于 WORLD_SIZE，且 WORLD_SIZE 至少为 1")
    run_id = platform_run_id()
    visible = _env("CUDA_VISIBLE_DEVICES").lower()
    # 本地用户也常限制可见范围。只在平台作业明确有卡时收紧 auto。
    if device == "auto" and run_id and visible not in {"", "-1", "none", "nodevfiles", "void"}:
        device = "cuda"
    selected = select_device(device, local)
    source = data or _env("GZU_DISE_DATA_DIR")
    base = Path(out or _env("GZU_DISE_RESULTS_DIR") or "runs")
    if source and base.resolve().is_relative_to(Path(source).resolve()):
        raise ValueError("输出目录不能位于只读输入目录内，请指定其他 out")
    base.mkdir(parents=True, exist_ok=True)
    prefix = run_id if re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]{0,95}", run_id) else "run"
    output = Path(mkdtemp(prefix=f"{prefix}-rank{rank}-", dir=base))
    return Runtime(selected, Path(source or "data"), output, run_id or output.name,
                   world, rank, local, bool(source))
