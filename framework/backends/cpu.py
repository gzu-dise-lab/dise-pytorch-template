"""所有 PyTorch 训练都保留 CPU 随机状态。"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

NAME = "CPU"


def get_rng_state() -> torch.Tensor:
    import torch

    return torch.get_rng_state()


def set_rng_state(state: torch.Tensor) -> None:
    import torch

    torch.set_rng_state(state)
