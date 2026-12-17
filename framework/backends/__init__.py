"""CPU 与 CUDA 操作。导入本模块时不加载 PyTorch 或探测设备。"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from . import cpu, cuda
from .resources import Resources, available_shared_memory, host_resources

if TYPE_CHECKING:
    import torch


def select_device(requested: str, local_rank: int) -> str:
    """编号由 PyTorch 在本进程可见范围内解释，只有 auto 允许回退。"""
    if requested == "cpu":
        return "cpu"
    if requested != "auto" and not re.fullmatch(r"cuda(?::[0-9]+)?", requested):
        raise ValueError("device 仅支持 auto、cpu、cuda 和 cuda:N")
    count = cuda.visible_count(required=requested != "auto")
    if requested == "auto" and count == 0:
        return "cpu"
    index = int(requested.split(":")[1]) if ":" in requested else local_rank
    if index >= count:
        raise RuntimeError(f"cuda:{index} 不可用，当前可见 CUDA 设备数为 {count}")
    return f"cuda:{index}"


def device_name(device: str | torch.device) -> str:
    """记录实际选用的设备，CPU 路径无需安装 PyTorch。"""
    if str(device) == "cpu":
        return cpu.NAME
    if not re.fullmatch(r"cuda(?::[0-9]+)?", str(device)):
        raise ValueError("请提供已选定的 cpu、cuda 或 cuda:N 设备")
    return cuda.name(device)


def device_info(device: str | torch.device) -> dict[str, str | None]:
    """cuda_version 沿用 run.json 中 PyTorch 的构建版本，不能用它推断是否用了 GPU。"""
    return {"device_name": device_name(device), "cuda_version": cuda.build_version()}


def get_rng_state(device: torch.device) -> dict[str, torch.Tensor]:
    """沿用检查点中的 torch（CPU）及 cuda（当前卡）两个键。"""
    state = {"torch": cpu.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = cuda.get_rng_state(device)
    return state


def set_rng_state(device: torch.device, state: dict[str, torch.Tensor]) -> None:
    cpu.set_rng_state(state["torch"])
    if device.type == "cuda":
        cuda.set_rng_state(device, state["cuda"])


def probe_resources(device: str | torch.device) -> Resources:
    """只读取所选设备和当前进程资源，不分配训练张量。"""
    import torch

    target = torch.device(device)
    count, memory = host_resources()
    extra = cuda.capabilities(target) if target.type == "cuda" else {}
    return Resources(str(target), device_name(target), count, memory,
                     shared_memory=available_shared_memory(), **extra)


def make_scaler(device: str, precision: str) -> object | None:
    """只有 FP16 训练需要动态梯度缩放。"""
    if precision != "fp16":
        return None
    if device.startswith("cuda"):
        return cuda.grad_scaler()
    raise ValueError(f"{device} 不支持 FP16 梯度缩放")
