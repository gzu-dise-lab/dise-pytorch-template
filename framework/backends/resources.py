"""进程可使用的主机资源。缺失的信息保持未知，避免按整机容量过度分配。"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Resources:
    device: str
    name: str
    cpu_count: int
    available_ram: int | None
    total_vram: int | None = None
    free_vram: int | None = None
    bf16: bool = False
    fp16: bool = False
    shared_memory: int | None = None


def available_shared_memory() -> int | None:
    """容器的共享内存挂载可能远小于可用主存。"""
    try:
        return shutil.disk_usage("/dev/shm").free
    except OSError:
        return None


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def _limits(proc: Path, root: Path) -> list[Path]:
    # 容器常把自己的 cgroup 直接挂到根目录，宿主机则需沿进程路径向上查找。
    groups = [root]
    for line in _read(proc / "self/cgroup").splitlines():
        if line.startswith("0::/"):
            current = root
            for part in Path(line[4:]).parts:
                if part in ("/", ".."):
                    break
                current /= part
                groups.append(current)
    return groups


def host_resources(proc: Path = Path("/proc"), root: Path = Path("/sys/fs/cgroup")) -> tuple[int, int | None]:
    """返回可调度的逻辑 CPU 数及可用内存字节数，考虑 Linux cgroup v2 父级限制。"""
    count = os.cpu_count() or 1
    try:
        count = min(count, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    memory = []
    for line in _read(proc / "meminfo").splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0] == "MemAvailable:" and fields[1].isdigit():
            memory.append(int(fields[1]) * 1024)
    if not memory:
        try:
            pages = os.sysconf("SC_AVPHYS_PAGES")
            if pages >= 0:
                memory.append(pages * os.sysconf("SC_PAGE_SIZE"))
        except (AttributeError, OSError, ValueError):
            pass
    if not memory and proc == Path("/proc"):
        try:
            import psutil
            memory.append(psutil.virtual_memory().available)
        except (ImportError, OSError, NotImplementedError):
            pass
    for group in _limits(proc, root):
        quota = _read(group / "cpu.max").split()
        if len(quota) == 2 and all(x.isdigit() for x in quota) and int(quota[1]):
            count = min(count, int(quota[0]) // int(quota[1]))
        usage = _read(group / "memory.current")
        for key in ("memory.max", "memory.high"):
            limit = _read(group / key)
            if limit.isdigit() and usage.isdigit():
                memory.append(max(0, int(limit) - int(usage)))
    return max(1, count), min(memory, default=None)
