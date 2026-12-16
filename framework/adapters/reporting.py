"""单进程实验摘要与指标历史。调用方决定普通进度的上报频率。"""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _label(value: str) -> str:
    if (not isinstance(value, str) or not value.strip() or not value.isprintable()
            or PureWindowsPath(value).root):
        raise ValueError("标识与名称应为非空文本，不能使用绝对路径")
    return value


class Reporter:
    """为一次独立运行创建 dise.json 和 metrics.jsonl，拒绝复用历史文件。"""

    def __init__(
        self, directory: str | Path, run_id: str, *,
        device: str | None = None, device_name: str | None = None,
        precision: str | None = None,
    ) -> None:
        self._root = Path(directory).resolve()
        self._summary = self._root / "dise.json"
        self._history = self._root / "metrics.jsonl"
        self._metadata = {"schema": "dise.experiment.v1", "run_id": _label(run_id)}
        if device is not None:
            self._metadata["device"] = _label(device)
        if device_name is not None:
            self._metadata["device_name"] = _label(device_name)
        if precision is not None:
            self._metadata["precision"] = _label(precision)
        self._tasks: dict[str, dict] = {}
        self._active: dict[str, Task] = {}
        self._root.mkdir(parents=True, exist_ok=True)
        if self._summary.exists() or self._summary.is_symlink():
            raise FileExistsError(self._summary)
        self._history.touch(exist_ok=False)
        self._publish({}, _now())

    def _publish(self, tasks: dict, timestamp: str) -> None:
        document = dict(self._metadata, updated_at=timestamp, tasks=tasks)
        data = json.dumps(document, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(data) > 1024 * 1024:
            raise ValueError("dise.json 超出 1 MiB，请缩减摘要内容")
        stream = NamedTemporaryFile(dir=self._root, delete=False)
        temporary = Path(stream.name)
        try:
            with stream:
                stream.write(data)
            temporary.replace(self._summary)
        finally:
            temporary.unlink(missing_ok=True)
        self._tasks = tasks

    def _relative(self, path: str | Path) -> str:
        file = Path(path).resolve()
        if not file.is_relative_to(self._root) or not file.is_file():
            raise ValueError("只能记录本次输出目录内已写好的文件")
        return file.relative_to(self._root).as_posix()

    @contextmanager
    def task(self, task_id: str) -> Iterator["Task"]:
        """任务标识在本次运行中唯一。退出时自动记录完成或失败。"""
        if _label(task_id) in self._tasks:
            raise ValueError("任务标识已使用")
        task = Task(self, task_id)
        self._publish({**self._tasks, task_id: {"phase": "running"}}, _now())
        self._active[task_id] = task
        try:
            yield task
        except BaseException as error:
            try:
                task.update("failed")
            except Exception as failure:
                error.add_note(f"无法记录任务失败状态：{failure}")
            raise
        else:
            task.update("completed")
        finally:
            del self._active[task_id]


class Task:
    """在 with reporter.task(...) 中记录一个任务的事件。"""

    def __init__(self, reporter: Reporter, task_id: str) -> None:
        self._reporter = reporter
        self._id = task_id

    def update(
        self, phase: str, *,
        epoch_completed: int | None = None, epochs_total: int | None = None,
        step: int | None = None, metrics: Mapping[str, float] | None = None,
        checkpoint: str | Path | None = None, weights: str | Path | None = None,
        predictions: str | Path | None = None, report: str | Path | None = None,
        split: str | None = None, count: int | None = None,
    ) -> None:
        """记录累计进度与本次指标。文件按实际写入路径传入，相对路径从工作目录解析。"""
        owner = self._reporter
        if owner._active.get(self._id) is not self:
            raise RuntimeError("只能在 reporter.task 上下文中更新该任务")
        state = dict(owner._tasks[self._id], phase=_label(phase))
        for key, value in (("epoch_completed", epoch_completed), ("epochs_total", epochs_total),
                           ("step", step), ("count", count)):
            if value is not None:
                if type(value) is not int or value < 0:
                    raise ValueError(f"{key} 应为非负整数")
                state[key] = value
        if "epochs_total" in state and state.get("epoch_completed", 0) > state["epochs_total"]:
            raise ValueError("已完成轮数不能超过目标轮数")
        if split is not None:
            state["split"] = _label(split)
        for key, path in (("weights", weights), ("predictions", predictions), ("report", report)):
            if path is not None:
                state[key] = owner._relative(path)

        # 检查点只对应保存时的进度，后续训练不会推进它。
        progress = {key: state[key] for key in ("epoch_completed", "step") if key in state}
        if checkpoint is not None:
            state["checkpoint"] = {"path": owner._relative(checkpoint), **progress}

        current = dict(metrics or {})
        for name, number in current.items():
            _label(name)
            if type(number) not in (float, int) or not math.isfinite(number):
                raise ValueError("指标必须是有限数值")
        if current:
            state["metrics"] = {**state.get("metrics", {}), **current}

        timestamp = _now()
        owner._publish({**owner._tasks, self._id: state}, timestamp)
        if current:
            event = dict(updated_at=timestamp, run_id=owner._metadata["run_id"],
                         task_id=self._id, phase=phase, metrics=current, **progress)
            with owner._history.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
