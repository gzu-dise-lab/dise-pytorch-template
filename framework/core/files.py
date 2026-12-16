"""读入已有预测，将可复查的结果保存到新位置。"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .evaluation import Aggregate, Protocol, Result, Score, Values, _same_target, _text, evaluate


def _unique(pairs: list[tuple[str, Any]]) -> dict:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"重复的 JSON 键: {key!r}")
        obj[key] = value
    return obj


def _cell(text: str) -> Any:
    # CSV 按 JSON 值或普通类别名解析。样本 ID 保留原文，包括前导零。
    try:
        return json.loads(text, object_pairs_hook=_unique)
    except json.JSONDecodeError:
        if text.strip().lower().lstrip("+-") in {"nan", "inf", "infinity"}:
            return float(text)
        return text


def _external(
    path: Path, id_column: str, prediction_column: str, target_column: str | None,
) -> tuple[dict, dict | None]:
    columns = [id_column, prediction_column]
    if target_column is not None:
        columns.append(target_column)
    if len(set(columns)) != len(columns):
        raise ValueError("ID、预测和真值须来自不同列")
    predictions = {}
    targets = {} if target_column is not None else None
    with path.open(encoding="utf-8-sig", newline="") as source:
        is_csv = path.suffix.lower() == ".csv"
        if is_csv:
            rows = csv.DictReader(source, strict=True)
            header = rows.fieldnames or []
            if len(set(header)) != len(header):
                raise ValueError(f"{path}: CSV 列名重复")
        else:
            rows = (json.loads(line, object_pairs_hook=_unique) for line in source)
        for index, row in enumerate(rows, 2 if is_csv else 1):
            where = f"{path} row {index}"
            if not isinstance(row, dict) or None in row:
                raise ValueError(f"{where}: 记录格式错误")
            for column in columns:
                if row.get(column) is None:
                    raise ValueError(f"{where}: 缺少 {column!r} 列或对应值")
            key = row[id_column]
            if type(key) is int:
                key = str(key)
            _text(key, f"{where} ID")
            if key in predictions:
                raise ValueError(f"{where}: 重复的样本 ID {key!r}")
            pred = row[prediction_column]
            predictions[key] = _cell(pred) if is_csv else pred
            if targets is not None:
                target = row[target_column]
                targets[key] = _cell(target) if is_csv else target
    return predictions, targets


def read_predictions(
    path: str | Path, *, name: str | None = None, protocol: Protocol | None = None,
    targets: Values | None = None, metadata: Values | None = None,
    id_column: str = "id", prediction_column: str = "prediction",
    target_column: str | None = None, score: Score | None = None,
    aggregate: Aggregate | None = None,
) -> Result:
    """读取带协议的 JSON，或为已有 CSV 和 JSONL 指定协议。

    外部表格默认无标注，可指定真值列或传入标注映射。重载时根据原始预测
    重新评分，请提供原有的自定义指标函数。已保存的协议不能改写。
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        if (id_column, prediction_column, target_column) != ("id", "prediction", None):
            raise ValueError("列名参数只适用于 CSV 和 JSONL")
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
        try:
            stored = Protocol(**data["protocol"])
            predictions = data["predictions"]
            labels = data["targets"]
            if name is None:
                name = data["name"]
            if metadata is not None:
                raise ValueError("不能改写已保存的 metadata")
            metadata = data["metadata"]
            if not isinstance(metadata, dict):
                raise ValueError(f"{path}: metadata 应为 JSON 对象")
        except (KeyError, TypeError) as exc:
            raise ValueError(f"{path}: 预测文件格式错误: {exc}") from exc
        if protocol is not None and stored != protocol:
            raise ValueError(f"{path}: 协议与文件中的协议不一致")
        protocol = stored
    elif suffix in {".csv", ".jsonl"}:
        if protocol is None:
            raise ValueError("读取 CSV 和 JSONL 需要提供 protocol")
        predictions, labels = _external(path, id_column, prediction_column, target_column)
        if name is None:
            name = path.stem
        metadata = {**(metadata or {}), "source": str(path)}
    else:
        raise ValueError("仅支持 .json、.csv 和 .jsonl")
    if not isinstance(predictions, dict) or labels is not None and not isinstance(labels, dict):
        raise ValueError(f"{path}: 预测和标注应以 ID 为键")
    if targets is not None and labels is not None:
        if targets.keys() != labels.keys():
            raise ValueError(f"{path}: 两份真值的样本 ID 不一致")
        for key, value in labels.items():
            if not _same_target(protocol, value, targets[key]):
                raise ValueError(f"{path}: 样本 {key!r} 真值冲突")
    return evaluate(
        name, lambda value: value, predictions.items(), protocol=protocol,
        targets=labels if labels is not None else targets,
        metadata=metadata, score=score, aggregate=aggregate,
    )


def _write_json(path: Path, obj: dict) -> None:
    payload = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")


def write_predictions(result: Result, path: str | Path) -> Path:
    """保存单组实验的原始预测、真值与评分。"""
    path = Path(path)
    if path.suffix.lower() != ".json":
        raise ValueError("请为可复用的预测指定 .json 文件")
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, {
        "name": result.name, "protocol": asdict(result.protocol), "metadata": result.metadata,
        "predictions": result.predictions, "targets": result.targets,
        "scores": result.scores, "value": result.value,
    })
    return path


def write_report(report: dict, directory: str | Path) -> Path:
    """在新目录中保存 JSON 报告和每个配对样本一行的 CSV。"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    _write_json(directory / "report.json", report)
    columns = ["baseline", "candidate", "scope", "id", "baseline_prediction",
               "candidate_prediction", "disagree"]
    if any("delta" in pair for pair in report["pairs"]):
        columns += ["target", "baseline_score", "candidate_score", "delta"]
    if any("outcomes" in pair for pair in report["pairs"]):
        columns.append("outcome")
    with (directory / "differences.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for pair in report["pairs"]:
            prefix = {key: pair[key] for key in ("baseline", "candidate", "scope")}
            for row in pair["rows"]:
                record = {**prefix, **row}
                for key in ("baseline_prediction", "candidate_prediction", "target"):
                    if key in record:
                        record[key] = json.dumps(record[key], ensure_ascii=False, allow_nan=False)
                writer.writerow(record)
    return directory
