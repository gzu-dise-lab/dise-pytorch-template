"""预测完成后再按样本标识匹配真值。"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import KW_ONLY, dataclass, field
from statistics import mean
from typing import Any

Values = Mapping[str, Any]
Score = Callable[[Any, Any], float]
Aggregate = Callable[[Values, Values], float]


def _text(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} 应为非空字符串，收到 {value!r}")


def _finite(value: float, where: str) -> float:
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"{where}: 应为有限数，收到 {value!r}")
    return float(value)


def _check_json(value: Any, where: str) -> None:
    """拒绝经过 JSON 往返后会改变的类型，例如元组和非字符串键。"""
    if isinstance(value, list):
        for item in value:
            _check_json(item, where)
    elif isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{where}: JSON 对象的键应为字符串")
            _check_json(item, where)
    elif isinstance(value, float):
        _finite(value, where)
    elif value is not None and type(value) not in (str, bool, int):
        raise ValueError(f"{where}: 请先将 {type(value).__name__} 转为 JSON 值")


def _sample(value: Any, where: str) -> Any:
    if value is None or isinstance(value, str) and not value.strip():
        raise ValueError(f"{where}: 缺少值")
    _check_json(value, where)
    return deepcopy(value)


@dataclass(frozen=True)
class Protocol:
    """描述数据与评分约定。预测器自行应用 threshold，框架只记录该值。

    labels 按类别编号顺序列出类别含义。把预处理、忽略标签、空掩码等约定
    记入相应的数据版本或指标名。默认 accuracy 按预测类别与真值是否相等
    计 1 或 0。classification 整批统一使用整数编号（包括 1.0 等整数值）、
    字符串类名或二分类布尔值。mean 对所有样本等权平均。逐图平均和全局像素汇总可能给出
    相反的排名，后者应指定不同的 aggregation 并提供 aggregate 函数。
    """

    dataset: str
    split: str
    task: str
    _: KW_ONLY
    version: str = ""
    labels: tuple[str, ...] = ()
    threshold: float | None = None
    metric: str = "accuracy"
    aggregation: str = "mean"

    def __post_init__(self) -> None:
        for key in ("dataset", "split", "task", "metric", "aggregation"):
            _text(getattr(self, key), key)
        if self.version != "":
            _text(self.version, "version")
        if not isinstance(self.labels, (list, tuple)):
            raise ValueError("labels 应按编号顺序列出类别名")
        for label in self.labels:
            _text(label, "label")
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("类别名重复")
        object.__setattr__(self, "labels", tuple(self.labels))
        if self.threshold is not None:
            _finite(self.threshold, "threshold")


@dataclass(frozen=True)
class Result:
    """一次评估的结果。请将其中保存的 JSON 值视为只读。"""

    name: str
    protocol: Protocol
    metadata: Values
    predictions: Values
    targets: Values | None
    scores: Mapping[str, float] | None
    value: float | None
    _aggregate: Aggregate | None = field(repr=False)

    def subset_value(self, ids: list[str]) -> float:
        """在指定样本上重新汇总，保留像素汇总等非均值指标的定义。"""
        if self.scores is None or self.targets is None or not ids:
            raise ValueError("评分需要标注和至少一个样本")
        return _summarize(self.name, ids, self.predictions, self.targets, self.scores, self._aggregate)


def _summarize(
    name: str, ids: list[str], predictions: Values, targets: Values,
    scores: Mapping[str, float], aggregate: Aggregate | None,
) -> float:
    if aggregate is None:
        return mean(scores[key] for key in ids)
    value = aggregate(
        {key: deepcopy(predictions[key]) for key in ids},
        {key: deepcopy(targets[key]) for key in ids},
    )
    return _finite(value, f"{name} aggregate")


def _encoding(value: Any) -> type:
    # CSV 可能将整数类标写成 1.0。保留原值，避免把概率截断或将 True 当作 1。
    if type(value) is float and value.is_integer():
        return int
    return type(value)


def _same_target(protocol: Protocol, left: Any, right: Any) -> bool:
    if protocol.task == "classification" and protocol.metric == "accuracy":
        if _encoding(left) is not _encoding(right):
            return False
    return left == right


def _check_classes(name: str, predictions: Values, truths: Values, labels: tuple[str, ...]) -> None:
    expected = _encoding(next(iter(truths.values())))
    for key, truth in truths.items():
        for field_name, value in (("target", truth), ("prediction", predictions[key])):
            where = f"{name} {field_name} {key!r}"
            kind = _encoding(value)
            if kind not in (int, str, bool):
                raise ValueError(f"{where}: accuracy 需要离散类别，请先将概率或得分转换为类别")
            if kind is not expected:
                raise ValueError(f"{where}: 类别编码应统一为 {expected.__name__}，收到 {value!r}")
            if not labels:
                continue
            if kind is int and not 0 <= value < len(labels):
                raise ValueError(f"{where}: 类别编号 {value!r} 超出范围 [0, {len(labels)})")
            if kind is str and value not in labels:
                raise ValueError(f"{where}: 类别名 {value!r} 未在 labels 中声明")
            if kind is bool and len(labels) != 2:
                raise ValueError(f"{where}: 布尔编码仅适用于二分类")


def _accuracy(prediction: Any, target: Any) -> float:
    if isinstance(prediction, (list, dict)) or isinstance(target, (list, dict)):
        raise ValueError("accuracy 只支持标量类别，其他任务请指定 metric 和 score")
    return float(prediction == target)


def evaluate(
    name: str,
    predictor: Callable[[Any], Any],
    inputs: Iterable[tuple[str, Any]],
    *,
    protocol: Protocol,
    targets: Values | None = None,
    metadata: Values | None = None,
    score: Score | None = None,
    aggregate: Aggregate | None = None,
) -> Result:
    """仅传入单个样本的推理输入。预测结果和标注均为 JSON 值。

    score(prediction, target) 返回逐样本分数。非均值汇总时用
    aggregate(predictions, targets) 接收两个按样本 ID 对齐的映射。
    自定义函数需在 protocol 中写明对应的指标名和汇总方式。
    """
    _text(name, "run name")
    info = {} if metadata is None else deepcopy(dict(metadata))
    _check_json(info, f"{name} metadata")
    predictions = {}
    for key, item in inputs:
        _text(key, f"{name} sample ID")
        if key in predictions:
            raise ValueError(f"{name}: 重复的样本 ID {key!r}")
        predictions[key] = _sample(predictor(item), f"{name} prediction {key!r}")
    if not predictions:
        raise ValueError(f"{name}: 没有预测样本")
    if targets is None:
        return Result(name, protocol, info, predictions, None, None, None, None)

    for key in targets:
        _text(key, f"{name} target ID")
    missing = predictions.keys() - targets.keys()
    extra = targets.keys() - predictions.keys()
    if missing or extra:
        raise ValueError(f"{name} targets: missing={sorted(missing)}, extra={sorted(extra)}")
    if (protocol.metric == "accuracy") != (score is None):
        raise ValueError("accuracy 使用内置评分，其他指标须提供 score 函数")
    if (protocol.aggregation == "mean") != (aggregate is None):
        raise ValueError("mean 使用内置均值，其他汇总方式须提供 aggregate 函数")

    truths = {key: _sample(targets[key], f"{name} target {key!r}") for key in predictions}
    if protocol.task == "classification" and protocol.metric == "accuracy":
        _check_classes(name, predictions, truths, protocol.labels)
    scores = {}
    scorer = _accuracy if score is None else score
    for key, pred in predictions.items():
        value = scorer(deepcopy(pred), deepcopy(truths[key]))
        scores[key] = _finite(value, f"{name} score {key!r}")
    value = _summarize(name, sorted(predictions), predictions, truths, scores, aggregate)
    return Result(name, protocol, info, predictions, truths, scores, value, aggregate)
