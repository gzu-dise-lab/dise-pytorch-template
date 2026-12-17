"""纯策略计算，既能使用实机快照，也能用模拟资源复查决策。"""

from __future__ import annotations

from dataclasses import dataclass

from .resources import Resources

_MIB = 1024 ** 2


@dataclass(frozen=True)
class PerformancePolicy:
    """None 使用自动值。batch_bytes 是一个解码后 CPU 批次的估计大小。"""

    precision: str = "auto"
    non_blocking: bool | None = None
    pin_memory: bool | None = None
    num_workers: int | None = None
    prefetch_factor: int | None = None
    batch_bytes: int | None = None


@dataclass(frozen=True)
class Plan:
    resources: Resources
    precision: str
    non_blocking: bool
    pin_memory: bool
    num_workers: int
    prefetch_factor: int | None

    def loader_kwargs(self) -> dict[str, int | bool]:
        """仅在构造新 DataLoader 时使用，保留自定义 loader 的控制权。"""
        options = dict(num_workers=self.num_workers, pin_memory=self.pin_memory)
        if self.prefetch_factor is not None:
            options["prefetch_factor"] = self.prefetch_factor
        return options


def resolve(info: Resources, policy: PerformancePolicy) -> Plan:
    """自动值为保守起点。显式要求不支持的精度时拒绝静默降级。"""
    if not isinstance(policy, PerformancePolicy):
        raise TypeError("策略必须返回 PerformancePolicy")
    for key, minimum in (("num_workers", 0), ("prefetch_factor", 1), ("batch_bytes", 1)):
        value = getattr(policy, key)
        if value is not None and (type(value) is not int or value < minimum):
            raise ValueError(f"{key} 必须是至少为 {minimum} 的整数")
    for value in (policy.non_blocking, policy.pin_memory):
        if value is not None and type(value) is not bool:
            raise ValueError("non_blocking 和 pin_memory 必须为布尔值")

    gpu = info.device.startswith("cuda")
    precision = policy.precision
    if precision == "auto":
        precision = "bf16" if info.bf16 else "fp16" if info.fp16 else "float32"
    if not {"float32": True, "bf16": info.bf16, "fp16": info.fp16}.get(precision):
        raise ValueError(f"{info.device} 不支持训练精度 {precision}")
    # 预留主线程，每个 worker 暂估 256 MiB。按可用主存的 1/4 估算队列预算。
    ram = info.available_ram or 0
    batch = policy.batch_bytes or 64 * _MIB
    transfer = gpu if policy.non_blocking is None else policy.non_blocking
    pin = policy.pin_memory
    if pin is None:
        pin = gpu and transfer and ram >= max(512 * _MIB, 8 * batch)
    if not gpu and (pin or transfer):
        raise ValueError("当前 CPU 后端不提供锁页或异步设备传输")
    factor = policy.prefetch_factor
    if factor is None:
        # DataLoader 在主机内存预取。内存紧张时优先缩短队列。
        factor = 1 if ram < max(4096 * _MIB, 32 * batch) else 2
    workers = policy.num_workers
    if workers is None:
        cost = 256 * _MIB + batch * factor * (2 if pin else 1)
        workers = min(4, max(0, info.cpu_count - 1), (ram // 4) // cost)
        if info.shared_memory is not None:
            # 留一批给主进程，预取队列不能占满共享内存。
            slots = max(0, info.shared_memory // batch - 1)
            if not policy.prefetch_factor and slots < factor:
                factor = 1
            workers = min(workers, slots // factor)
    if not workers and policy.prefetch_factor is not None:
        raise ValueError("prefetch_factor 需要 num_workers 大于 0")
    return Plan(info, precision, transfer, pin, workers, factor if workers else None)
