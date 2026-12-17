"""默认离线训练并对比两个模型。运行 python run.py --help 查看其他用法。"""

import argparse
from pathlib import Path

from examples.experiment import MODELS, run


def _weights(value: str) -> tuple[str, str]:
    model, _, path = value.partition("=")
    if model not in MODELS or not path:
        raise argparse.ArgumentTypeError("请指定模型名和权重路径，例如 cnn=weights.pt")
    return model, path


def main(argv: list[str] | None = None) -> Path:
    """解析命令行，返回实际运行目录。"""
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="权重和续训路径默认相对工作目录，@data/ 表示输入目录。"
    )
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda:0")
    parser.add_argument("--precision", choices=("auto", "float32", "bf16", "fp16"), default="auto")
    parser.add_argument("--workers", type=int, help="训练数据加载进程数，0 为主进程加载")
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--non-blocking", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--data", type=Path, help="图片根目录，未提供输入时使用合成数据")
    parser.add_argument("--synthetic", action="store_true",
                        help="使用合成样本，仍可从 @data/ 读取权重和检查点")
    parser.add_argument("--dataset-id", help="外部数据集名，默认使用绝对路径")
    parser.add_argument("--data-version", help="外部数据集版本，默认 unversioned")
    parser.add_argument("--out", type=Path, help="输出根目录")
    parser.add_argument("--epochs", type=int, default=3, help="训练目标总轮数，默认 3")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", choices=MODELS, help="单独训练一个模型")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--weights", type=_weights, action="append", metavar="MODEL=PATH",
                      help="加载已有权重或检查点复评，可重复指定")
    mode.add_argument("--resume", help="从指定模型的检查点续训")
    parser.add_argument("--predict", action="store_true", help="使用 --weights 做无标签预测")
    args = parser.parse_args(argv)
    if args.synthetic and (args.dataset_id or args.data_version):
        parser.error("--synthetic 使用固定的合成数据标识，不能指定外部数据集名称或版本")
    if args.weights and args.model:
        parser.error("--weights 已包含模型名，请移除 --model")
    if args.resume == "":
        parser.error("--resume 需要非空检查点路径")
    if args.resume and not args.model:
        parser.error("--resume 需要 --model")
    if args.predict and not args.weights:
        parser.error("--predict 需要 --weights")
    if args.epochs < 1 or not 0 <= args.seed < 2**31:
        parser.error("轮数必须为正，种子应在 [0, 2^31) 内")
    return run(args)


if __name__ == "__main__":
    main()
