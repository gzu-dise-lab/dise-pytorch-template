"""使用 PyTorch 重排后的逻辑编号，不修改可见设备范围。"""

from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def _torch() -> ModuleType | None:
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        return None
    return torch


def visible_count(*, required: bool) -> int:
    torch = _torch()
    if torch is None:
        if required:
            raise RuntimeError("未安装 PyTorch，无法使用 CUDA")
        return 0
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def name(device: str | torch.device) -> str:
    import torch

    return torch.cuda.get_device_name(device)


def build_version() -> str | None:
    torch = _torch()
    return torch.version.cuda if torch is not None else None


def get_rng_state(device: torch.device) -> torch.Tensor:
    import torch

    return torch.cuda.get_rng_state(device)


def set_rng_state(device: torch.device, state: torch.Tensor) -> None:
    import torch

    torch.cuda.set_rng_state(state, device)


def capabilities(device: torch.device) -> dict[str, int | bool]:
    """查询指定逻辑卡，离开作用域时恢复原设备。只采纳原生 BF16。"""
    import torch

    with torch.cuda.device(device):
        free, total = torch.cuda.mem_get_info(device)
        major, _ = torch.cuda.get_device_capability(device)
        try:
            native = torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:  # 旧版 PyTorch 没有 including_emulation 参数
            native = major >= 8 and torch.cuda.is_bf16_supported()
        return dict(free_vram=free, total_vram=total, bf16=native, fp16=major >= 7)


def grad_scaler() -> object:
    """兼容 PyTorch 2.2 的 AMP 入口。"""
    import torch

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda")
    return torch.cuda.amp.GradScaler()
