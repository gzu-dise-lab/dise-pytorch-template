"""读取当前进程的环境。启动进程与分布式同步由调用方负责。"""

import os
import re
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


def _device(requested: str, local_rank: int) -> str:
    if requested == "cpu":
        return "cpu"
    if requested != "auto" and not re.fullmatch(r"cuda(?::[0-9]+)?", requested):
        raise ValueError("device 仅支持 auto、cpu、cuda 和 cuda:N")
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        if requested != "auto":
            raise RuntimeError("未安装 PyTorch，无法使用 CUDA") from exc
        return "cpu"
    # PyTorch 已按 CUDA_VISIBLE_DEVICES 重排逻辑编号。
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if requested == "auto" and count == 0:
        return "cpu"
    index = int(requested.split(":")[1]) if ":" in requested else local_rank
    if index >= count:
        raise RuntimeError(f"cuda:{index} 不可用，当前可见 CUDA 设备数为 {count}")
    return f"cuda:{index}"


def runtime(
    device: str = "auto",
    data: str | Path | None = None,
    out: str | Path | None = None,
) -> Runtime:
    """解析设备与路径。每次调用在 out 下新建独立目录，输入目录只读。"""
    world = _number("WORLD_SIZE", 1)
    rank = _number("RANK", 0)
    local = _number("LOCAL_RANK", 0)
    if not 0 <= rank < world or local >= world:
        raise ValueError("RANK 和 LOCAL_RANK 应小于 WORLD_SIZE，且 WORLD_SIZE 至少为 1")
    selected = _device(device, local)
    source = data or _env("GZU_DISE_DATA_DIR")
    base = Path(out or _env("GZU_DISE_RESULTS_DIR") or "runs")
    if source and base.resolve().is_relative_to(Path(source).resolve()):
        raise ValueError("输出目录不能位于只读输入目录内，请指定其他 out")
    base.mkdir(parents=True, exist_ok=True)
    run_id = _env("GZU_DISE_RUN_ID")
    prefix = run_id if re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]{0,95}", run_id) else "run"
    output = Path(mkdtemp(prefix=f"{prefix}-rank{rank}-", dir=base))
    return Runtime(selected, Path(source or "data"), output, run_id or output.name,
                   world, rank, local, bool(source))
