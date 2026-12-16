from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn


def _save_new(data: object, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        torch.save(data, stream)


def save_weights(model: nn.Module, path: str | Path) -> None:
    """将普通 state_dict 保存到新文件，供独立推理或新一轮训练使用。"""
    _save_new(model.state_dict(), path)


def load_weights(model: nn.Module, path: str | Path, *, key: str | None = None) -> None:
    """严格加载纯权重或一层嵌套的权重。多个候选项需要用 key 明确选择。"""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, Mapping):
        raise TypeError("权重文件应包含 state_dict 或含有权重的字典")
    if key is None:
        # 参数本身也可能名为 model 或 state_dict。
        candidates = [k for k in ("model", "state_dict") if isinstance(data.get(k), Mapping)]
        if len(candidates) > 1:
            raise ValueError("同时存在 model 和 state_dict，请指定 key")
        if candidates:
            key = candidates[0]
    weights = data if key is None else data[key]
    if not isinstance(weights, Mapping):
        raise TypeError(f"{key!r} 下应为 state_dict")
    _load_strict(model, weights)


def _load_strict(model: nn.Module, weights: Mapping) -> None:
    """先查常见错误，避免 PyTorch 在报错前已写入部分匹配的参数。"""
    expected = model.state_dict()
    errors = []
    for label, keys in (
        ("Missing keys", expected.keys() - weights.keys()),
        ("Unexpected keys", weights.keys() - expected.keys()),
    ):
        if keys:
            errors.append(f"{label}: {sorted(keys, key=str)}")
    for name, param in expected.items():
        if name not in weights or not isinstance(param, torch.Tensor) or nn.parameter.is_lazy(param):
            continue
        incoming = weights[name]
        if not isinstance(incoming, torch.Tensor):
            errors.append(f"{name} requires a tensor")
        elif incoming.shape != param.shape:
            errors.append(f"size mismatch for {name}: {incoming.shape} vs {param.shape}")
    if errors:
        raise RuntimeError("\n".join(errors))
    model.load_state_dict(weights, strict=True)
