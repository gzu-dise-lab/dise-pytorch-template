"""按稳定样本 ID 配对，保留各方法的原始成绩。"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import asdict, fields
from typing import Any

from .evaluation import Protocol, Result, _finite, _same_target

Disagreement = Callable[[Any, Any], bool]
OUTCOMES = {
    (1, 1): "both_correct",
    (1, 0): "baseline_only",
    (0, 1): "candidate_only",
    (0, 0): "both_wrong",
}


def _pair(
    a: Result, b: Result, common: list[str] | None, differs: Disagreement | None,
) -> dict[str, Any]:
    issues = []
    for f in fields(Protocol):
        left, right = getattr(a.protocol, f.name), getattr(b.protocol, f.name)
        if left != right:
            issues.append(f"protocol.{f.name}: {left!r} != {right!r}")
    if common is None:
        ids = sorted(a.predictions)
        if a.predictions.keys() != b.predictions.keys():
            issues.append("样本 ID 不一致，指定 intersection 才能比较共同样本")
    else:
        ids = common
        if not ids:
            issues.append("没有共同样本")

    labeled = a.targets is not None and b.targets is not None
    if not issues and labeled:
        conflicts = [key for key in ids if not _same_target(a.protocol, a.targets[key], b.targets[key])]
        if conflicts:
            issues.append(f"真值冲突: {conflicts}")
    rows = []
    pair = {
        "baseline": a.name, "candidate": b.name, "scope": "blocked",
        "count": 0, "issues": issues, "rows": rows,
    }
    if issues:
        return pair

    subset = common is not None
    pair.update(scope="intersection" if subset else "full", count=len(ids))
    if labeled:
        av = a.subset_value(ids) if subset else a.value
        bv = b.subset_value(ids) if subset else b.value
        pair.update(baseline_value=av, candidate_value=bv, delta=_finite(bv - av, "delta"))
        if a.protocol.metric == "accuracy":
            pair["outcomes"] = dict.fromkeys(OUTCOMES.values(), 0)

    for key in ids:
        left, right = a.predictions[key], b.predictions[key]
        disagree = left != right if differs is None else differs(deepcopy(left), deepcopy(right))
        if not isinstance(disagree, bool):
            raise ValueError(f"样本 {key!r} 的 disagreement 必须返回 bool")
        row = {
            "id": key, "baseline_prediction": left, "candidate_prediction": right,
            "disagree": disagree,
        }
        if labeled:
            x, y = a.scores[key], b.scores[key]
            row.update(target=a.targets[key], baseline_score=x, candidate_score=y,
                       delta=_finite(y - x, f"delta {key!r}"))
            if "outcomes" in pair:
                row["outcome"] = OUTCOMES[x, y]
                pair["outcomes"][row["outcome"]] += 1
        rows.append(row)
    pair["disagreements"] = sum(row["disagree"] for row in rows)
    return pair


def compare(
    results: Iterable[Result], *, intersection: bool = False,
    disagreement: Disagreement | None = None,
) -> dict[str, Any]:
    """逐项比较候选方法与首个方法。差值为候选减基线。

    intersection=True 时使用所有方法共有的样本。任一方缺少标注时只统计分歧。
    自定义 disagreement 接收同一样本的两份预测，返回是否有分歧。
    """
    runs = list(results)
    if len(runs) < 2:
        raise ValueError("对比至少需要两组结果")
    if len({r.name for r in runs}) != len(runs):
        raise ValueError("实验重名，请为每组结果指定不同名称")
    if not isinstance(intersection, bool):
        raise ValueError("intersection 必须为 bool")
    id_sets = [r.predictions.keys() for r in runs]
    all_ids = set().union(*id_sets)
    common = None
    if intersection and any(ids != all_ids for ids in id_sets):
        common = sorted(all_ids.intersection(*id_sets))
    return {
        "runs": [
            {
                "name": r.name, "protocol": asdict(r.protocol), "metadata": r.metadata,
                "count": len(r.predictions), "value": r.value,
                "missing_ids": sorted(all_ids - r.predictions.keys()),
            }
            for r in runs
        ],
        "pairs": [_pair(runs[0], r, common, disagreement) for r in runs[1:]],
    }
