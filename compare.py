"""以首个文件为基线，按样本标识配对已有预测。无需 PyTorch。"""

import argparse
import csv
from pathlib import Path

from framework.api import Protocol, Result, compare, input_path, read_predictions, reporter, write_report


def _read(args: argparse.Namespace) -> list[Result]:
    if len(args.files) < 2:
        raise ValueError("至少需要两份预测文件")
    if args.names and len(args.names) != len(args.files):
        raise ValueError("--names 应为每份文件提供一个名称")
    external = any(path.suffix.lower() != ".json" for path in args.files)
    if external:
        if not all((args.dataset, args.version, args.split, args.task)):
            raise ValueError("CSV 和 JSONL 需要 --dataset、--version、--split 和 --task")
        protocol = Protocol(
            args.dataset, args.split, args.task, version=args.version,
            labels=tuple(args.labels or ()), threshold=args.threshold,
        )
    elif any(value is not None for value in (
        args.dataset, args.version, args.split, args.task, args.id_column,
        args.prediction_column, args.target_column, args.labels, args.threshold,
    )):
        raise ValueError("JSON 自带协议和字段，不能通过命令行改写")

    results = []
    for i, path in enumerate(args.files):
        name = args.names[i] if args.names else None
        if path.suffix.lower() == ".json":
            results.append(read_predictions(path, name=name))
        else:
            results.append(read_predictions(
                path, name=name, protocol=protocol, id_column=args.id_column or "id",
                prediction_column=args.prediction_column or "prediction",
                target_column=args.target_column,
            ))
    return results


def main(argv: list[str] | None = None) -> int:
    """返回 0 表示所有比较成立，1 表示报告中有无法配对的结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=input_path, nargs="+", help="依次给出基线和候选预测文件，支持 @data/ 前缀")
    parser.add_argument("--out", required=True, type=Path, help="新建报告目录")
    parser.add_argument("--intersection", action="store_true", help="只比较所有文件共有的样本")
    parser.add_argument("--names", nargs="+", help="按文件顺序指定不同名称")
    group = parser.add_argument_group("仅应用于 CSV 和 JSONL，须提供以下四项协议")
    for field in ("dataset", "version", "split", "task"):
        group.add_argument(f"--{field}")
    group.add_argument("--labels", nargs="+", help="按编号顺序提供类别名，放在文件列表后")
    group.add_argument("--threshold", type=float, help="记录预测时使用的阈值，不再对预测做转换")
    group.add_argument("--id-column", help="默认 id")
    group.add_argument("--prediction-column", help="默认 prediction")
    group.add_argument("--target-column", help="省略时只比较预测分歧")
    args = parser.parse_args(argv)
    try:
        report = compare(_read(args), intersection=args.intersection)
        write_report(report, args.out)
        # 新目录写入成功后再记录，保留已有目录的内容。
        with reporter(args.out).task("comparison") as task:
            task.update("comparing", report=args.out / "report.json", metrics={
                "comparison.pairs": len(report["pairs"]),
                "comparison.blocked": sum(bool(pair["issues"]) for pair in report["pairs"]),
            })
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))

    for run in report["runs"]:
        score = "" if run["value"] is None else f'，准确率 {run["value"]:.4%}'
        print(f'{run["name"]} 共 {run["count"]} 个样本{score}')
    blocked = False
    for pair in report["pairs"]:
        title = f'{pair["candidate"]} 相对 {pair["baseline"]}'
        if pair["issues"]:
            blocked = True
            print(title, "无法比较，" + "，".join(pair["issues"]))
            continue
        scope = "共同子集" if pair["scope"] == "intersection" else "全量"
        delta = f'，准确率差 {pair["delta"] * 100:+.4f} 个百分点' if "delta" in pair else ""
        print(f'{title}，{scope} {pair["count"]} 个样本，分歧 {pair["disagreements"]} 个{delta}')
    print("报告目录", args.out)
    return int(blocked)


if __name__ == "__main__":
    raise SystemExit(main())
