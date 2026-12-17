"""独立于 Ignite 的单优化器训练原语。"""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any

import torch
from torch import Tensor
from torch.optim import Optimizer


class Accelerator:
    """每个训练任务独立持有缩放器，避免不同对照模型共享动态缩放状态。"""

    def __init__(self, device: torch.device, precision: str, non_blocking: bool,
                 scaler: Any = None) -> None:
        self.device = device
        self.precision = precision
        self.non_blocking = non_blocking
        self.scaler = scaler

    def move(self, tensor: Tensor) -> Tensor:
        """保持标签和输入的原始 dtype，自定义结构由调用者选择要搬运的张量。"""
        return tensor.to(self.device, non_blocking=self.non_blocking)

    def autocast(self) -> AbstractContextManager:
        """仅包裹前向和损失计算。"""
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(self.precision)
        return torch.autocast(self.device.type, dtype=dtype, enabled=dtype is not None)

    def backward(self, loss: Tensor) -> None:
        (self.scaler.scale(loss) if self.scaler is not None else loss).backward()

    def unscale_(self, optimizer: Optimizer) -> None:
        """需要梯度裁剪时，在裁剪前调用一次。"""
        if self.scaler is not None:
            self.scaler.unscale_(optimizer)

    def step(self, optimizer: Optimizer) -> None:
        if self.scaler is None:
            optimizer.step()
        else:
            self.scaler.step(optimizer)
            self.scaler.update()

    def state_dict(self) -> dict[str, Any]:
        return {"precision": self.precision, "non_blocking": self.non_blocking,
                "scaler": self.scaler.state_dict() if self.scaler is not None else None}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """沿用当前目标精度，只有 FP16 到 FP16 才恢复缩放状态。"""
        if self.scaler is not None and state.get("precision") == "fp16":
            self.scaler.load_state_dict(state["scaler"])
