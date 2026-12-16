"""实验公共接口。纯 Python 评估和对比无需安装 PyTorch。"""

from typing import TYPE_CHECKING

from .adapters import Runtime, input_path, runtime
from .core import Protocol, Result, compare, evaluate, read_predictions, write_predictions, write_report

if TYPE_CHECKING:
    from .training import fit, load_weights, save_weights

__all__ = [
    "Runtime", "input_path", "runtime", "Protocol", "Result", "compare", "evaluate",
    "read_predictions", "write_predictions", "write_report",
    "fit", "load_weights", "save_weights",
]


def __getattr__(name: str):
    if name in ("fit", "load_weights", "save_weights"):
        from . import training

        return getattr(training, name)
    raise AttributeError(name)
