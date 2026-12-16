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
