"""可独立使用的预测、评分与对照接口，仅依赖 Python 标准库。"""

from .comparison import compare
from .evaluation import Protocol, Result, evaluate
from .files import read_predictions, write_predictions, write_report

__all__ = [
    "Protocol", "Result", "evaluate", "compare",
    "read_predictions", "write_predictions", "write_report",
]
