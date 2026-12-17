from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable
from pathlib import Path
from time import monotonic
from typing import Any

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from .acceleration import Accelerator
from .weights import _load_strict, _save_new

Step = Callable[[nn.Module, Any, Optimizer, torch.device], Tensor | float]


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
    accelerator: Accelerator | None = None,
    get_rng_state: Callable[[torch.device], dict[str, Tensor]],
    set_rng_state: Callable[[torch.device, dict[str, Tensor]], None],
    progress: Callable[..., None] | None = None,
) -> list[dict[str, int | float]]:
    """设备状态与进度记录由调用方提供。"""
    from ignite.engine import Engine

    if (loss_fn is None) == (step is None):
        raise ValueError("请在 loss_fn 和 step 中指定且只指定一个")
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs 应为正整数")
    if checkpoint is not None and Path(checkpoint).exists():
        raise FileExistsError(checkpoint)

    target = torch.device(device)
    if step is None and accelerator is None:
        accelerator = Accelerator(target, "float32", False)
    model.to(target)
    parameters = set(model.parameters())
    if any(p not in parameters for group in optimizer.param_groups for p in group["params"]):
        raise ValueError("请先将模型移动到指定设备，再用该模型参数构造优化器")

    history: list[dict[str, int | float]] = []
    completed = 0
    iterations = 0

    def rng_state() -> dict[str, Any]:
        state = {"python": random.getstate(), **get_rng_state(target)}
        generator = getattr(loader, "generator", None)
        if isinstance(generator, torch.Generator):
            state["loader"] = generator.get_state()
        return state

    next_progress = 0.0

    def report(finished: int, **details: Any) -> None:
        nonlocal next_progress
        if progress is not None:
            progress(epoch_completed=finished, epochs_total=epochs, step=iterations, **details)
            next_progress = monotonic() + 5.0

    def update(engine: Engine, batch: Any) -> None:
        nonlocal loss_sum, iterations
        iterations += 1
        if step is None:
            inputs, targets = batch
            optimizer.zero_grad()
            assert accelerator is not None
            inputs, targets = accelerator.move(inputs), accelerator.move(targets)
            with accelerator.autocast():
                loss = loss_fn(model(inputs), targets)
        else:
            loss = step(model, batch, optimizer, target)

        where = f"epoch={epoch}, iteration={iterations}"
        if isinstance(loss, Tensor) and loss.ndim != 0:
            raise ValueError(f"{where} 损失应为标量")
        value = float(loss.detach() if isinstance(loss, Tensor) else loss)
        if not math.isfinite(value):
            raise FloatingPointError(f"{where} loss={value}")
        if step is None:
            accelerator.backward(loss)
            accelerator.step(optimizer)
        loss_sum += value
        if progress is not None and monotonic() >= next_progress:
            report(epoch - 1)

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
        if accelerator is not None:
            accelerator.load_state_dict(saved.get("acceleration", {}))
        rng = saved["rng"]
        if rng.keys() != rng_state().keys():
            raise ValueError("检查点的随机数来源不匹配，请核对设备及 DataLoader.generator")
        random.setstate(rng["python"])
        set_rng_state(target, rng)
        if "loader" in rng:
            loader.generator.set_state(rng["loader"])

    # 让每轮迭代自然结束。随机采样器可能在最后一次 next() 时仍消耗随机数，
    # 按 len(loader) 提前截断会让续训时的下一轮洗牌与原生循环不同。
    engine = Engine(update)
    report(completed)
    for epoch in range(completed + 1, epochs + 1):
        model.train()
        loss_sum = 0.0
        state = engine.run((batch for batch in loader), max_epochs=1)
        if not state.iteration:
            raise ValueError("每轮均需要非空、可重复遍历的 loader")
        mean_loss = loss_sum / state.iteration
        history.append({"epoch": epoch, "loss": mean_loss})
        report(epoch, metrics={"train.loss": mean_loss})
    if checkpoint is not None:
        _save_new({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "optimizer_type": optimizer_type,
            "epoch": epochs,
            "iteration": iterations,
            "rng": rng_state(),
            "acceleration": accelerator.state_dict() if accelerator is not None else {},
        }, checkpoint)
        report(epochs, checkpoint=Path(checkpoint))
    return history
