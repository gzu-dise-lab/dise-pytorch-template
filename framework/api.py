"""实验公共接口。纯 Python 评估和对比无需安装 PyTorch。"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import backends
from .adapters import Runtime, create_runtime, input_path, platform_run_id
from .adapters.reporting import Reporter, Task
from .backends import Resources, device_info
from .backends.policy import PerformancePolicy, Plan, resolve
from .core import Protocol, Result, compare, evaluate, read_predictions, write_predictions, write_report

if TYPE_CHECKING:
    import torch
    from torch import Tensor, nn
    from torch.optim import Optimizer

    from .training.acceleration import Accelerator
    from .training.trainer import Step

Policy = PerformancePolicy | Callable[[Resources], PerformancePolicy]

__all__ = [
    "Resources", "PerformancePolicy", "Plan", "performance_plan", "accelerator",
    "Runtime", "input_path", "runtime", "device_info", "Reporter", "Task", "reporter",
    "Protocol", "Result", "compare", "evaluate", "read_predictions", "write_predictions",
    "write_report", "fit", "load_weights", "save_weights",
]


def runtime(
    device: str = "auto",
    data: str | Path | None = None,
    out: str | Path | None = None,
) -> Runtime:
    """解析设备与路径。每次调用在 out 下新建独立目录，输入目录只读。"""
    return create_runtime(device, data, out, backends.select_device)


def reporter(source: Runtime | str | Path, *, precision: str | None = None) -> Reporter:
    """为本次运行记录进度。只传结果目录时无需探测设备或新建运行目录。"""
    if isinstance(source, Runtime):
        return Reporter(source.output_dir, source.run_id, device=source.device,
                        device_name=backends.device_name(source.device), precision=precision)
    directory = Path(source)
    return Reporter(directory, platform_run_id() or directory.resolve().name, precision=precision)


def performance_plan(
    device: str | torch.device, policy: Policy | None = None,
) -> Plan:
    """读取 runtime().device 对应的资源快照，允许项目提供决策函数。"""
    info = backends.probe_resources(device)
    selected = policy(info) if callable(policy) else policy
    return resolve(info, PerformancePolicy() if policy is None else selected)


def accelerator(plan: Plan) -> Accelerator:
    """为一次训练创建独立的传输、自动精度与反向传播工具，无需 Ignite。"""
    import torch
    from .training.acceleration import Accelerator

    scaler = backends.make_scaler(plan.resources.device, plan.precision)
    return Accelerator(torch.device(plan.resources.device), plan.precision,
                       plan.non_blocking, scaler)


def fit(
    model: nn.Module,
    loader: Iterable[Any],
    optimizer: Optimizer,
    loss_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    *,
    epochs: int,
    device: str | torch.device = "cpu",
    step: Step | None = None,
    policy: Policy | Plan | None = None,
    resume: str | Path | None = None,
    checkpoint: str | Path | None = None,
    task: Task | None = None,
) -> list[dict[str, int | float]]:
    """训练至目标总轮数，返回本次各轮的批损失算术平均值。

    构造优化器前请将模型移到指定设备。默认接收 (输入张量, 目标张量)。
    自定义 step 收到原始批次，自行搬运数据、清梯度、反向和更新，返回标量损失。
    默认步骤自动选择训练精度和传输方式。可传入已解析的 Plan 或策略覆盖。
    checkpoint 仅在末轮完成后写入新文件。续训需保持优化器参数顺序和数据流程。
    随机状态覆盖 Python、PyTorch CPU、当前 CUDA 设备和 DataLoader.generator，
    其他随机源、持久 worker 和自定义步骤的额外状态由作者自行管理。
    可传入 task 记录累计进度、每轮损失和已写完的检查点。
    """
    from .training import fit as train

    engine = None
    if step is None:
        plan = policy if isinstance(policy, Plan) else performance_plan(device, policy)
        if plan.resources.device != str(device):
            raise ValueError("训练设备与 Plan 不一致")
        engine = accelerator(plan)
    elif policy is not None:
        raise ValueError("自定义 step 请在步骤内显式使用 accelerator，避免重复更新")

    return train(
        model, loader, optimizer, loss_fn, epochs=epochs, device=device, step=step, accelerator=engine,
        resume=resume, checkpoint=checkpoint, get_rng_state=backends.get_rng_state,
        set_rng_state=backends.set_rng_state,
        progress=partial(task.update, "training") if task is not None else None,
    )


def load_weights(model: nn.Module, path: str | Path, *, key: str | None = None) -> None:
    """严格加载纯权重或一层嵌套的权重。多个候选项需要用 key 明确选择。"""
    from .training import load_weights as load

    load(model, path, key=key)


def save_weights(model: nn.Module, path: str | Path) -> None:
    """将普通 state_dict 保存到新文件，供独立推理或新一轮训练使用。"""
    from .training import save_weights as save

    save(model, path)
