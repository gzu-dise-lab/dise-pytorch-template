from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from .weights import _load_strict, _save_new

Step = Callable[[nn.Module, Any, Optimizer, torch.device], Tensor | float]


def _rng_state(device: torch.device, loader: Iterable[Any]) -> dict[str, Any]:
    state = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    generator = getattr(loader, "generator", None)
    if isinstance(generator, torch.Generator):
        state["loader"] = generator.get_state()
    return state


def _restore_rng(state: dict[str, Any], device: torch.device, loader: Iterable[Any]) -> None:
    if state.keys() != _rng_state(device, loader).keys():
        raise ValueError("检查点的随机数来源不匹配，请核对设备及 DataLoader.generator")
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"], device)
    if "loader" in state:
        loader.generator.set_state(state["loader"])


def fit(
    model: nn.Module,
    loader: Iterable[Any],
    optimizer: Optimizer,
    loss_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    *,
    epochs: int,
    device: str | torch.device = "cpu",
    step: Step | None = None,
    resume: str | Path | None = None,
    checkpoint: str | Path | None = None,
) -> list[dict[str, int | float]]:
    """训练至目标总轮数，返回本次各轮的批损失算术平均值。

    构造优化器前请将模型移到指定设备。默认接收 (输入张量, 目标张量)。
    自定义 step 收到原始批次，自行搬运数据、清梯度、反向和更新，返回标量损失。
    checkpoint 仅在末轮完成后写入新文件。续训需保持优化器参数顺序和数据流程。
    随机状态覆盖 Python、PyTorch CPU、当前 CUDA 设备和 DataLoader.generator，
    其他随机源、持久 worker 和自定义步骤的额外状态由作者自行管理。
    """
    from ignite.engine import Engine

    if (loss_fn is None) == (step is None):
        raise ValueError("请在 loss_fn 和 step 中指定且只指定一个")
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs 应为正整数")
    if checkpoint is not None and Path(checkpoint).exists():
        raise FileExistsError(checkpoint)

    target = torch.device(device)
    model.to(target)
    parameters = set(model.parameters())
    if any(p not in parameters for group in optimizer.param_groups for p in group["params"]):
        raise ValueError("请先将模型移动到指定设备，再用该模型参数构造优化器")

    history: list[dict[str, int | float]] = []
    completed = 0
    iterations = 0

    def update(engine: Engine, batch: Any) -> None:
        nonlocal loss_sum, iterations
        iterations += 1
        if step is None:
            inputs, targets = batch
            optimizer.zero_grad()
            loss = loss_fn(model(inputs.to(target)), targets.to(target))
        else:
            loss = step(model, batch, optimizer, target)

        where = f"epoch={epoch}, iteration={iterations}"
        if isinstance(loss, Tensor) and loss.ndim != 0:
            raise ValueError(f"{where} 损失应为标量")
        value = float(loss.detach() if isinstance(loss, Tensor) else loss)
        if not math.isfinite(value):
            raise FloatingPointError(f"{where} loss={value}")
        if step is None:
            loss.backward()
            optimizer.step()
        loss_sum += value

    optimizer_type = f"{type(optimizer).__module__}.{type(optimizer).__qualname__}"
    if resume is not None:
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        required = {"model", "optimizer", "optimizer_type", "epoch", "iteration", "rng"}
        if not isinstance(saved, dict) or not required.issubset(saved):
            raise ValueError("resume 需要完整训练检查点，只有权重时请使用 load_weights")
        if saved["optimizer_type"] != optimizer_type:
            raise ValueError("续训优化器类型与检查点不一致")
        completed, iterations = saved["epoch"], saved["iteration"]
        if epochs <= completed:
            raise ValueError("epochs 应大于检查点已完成的轮数")
        _load_strict(model, saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        _restore_rng(saved["rng"], target, loader)

    # 让每轮迭代自然结束。随机采样器可能在最后一次 next() 时仍消耗随机数，
    # 按 len(loader) 提前截断会让续训时的下一轮洗牌与原生循环不同。
    engine = Engine(update)
    for epoch in range(completed + 1, epochs + 1):
        model.train()
        loss_sum = 0.0
        state = engine.run((batch for batch in loader), max_epochs=1)
        if not state.iteration:
            raise ValueError("每轮均需要非空、可重复遍历的 loader")
        history.append({"epoch": epoch, "loss": loss_sum / state.iteration})
    if checkpoint is not None:
        _save_new({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "optimizer_type": optimizer_type,
            "epoch": epochs,
            "iteration": iterations,
            "rng": _rng_state(target, loader),
        }, checkpoint)
    return history
