"""基线模型直接读取所有像素。"""

from torch import nn


def build_model() -> nn.Module:
    """输入 [N, 1, 16, 16] 灰度图，输出 [N, 2] 原始分类得分。"""
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(16 * 16, 32),
        nn.ReLU(),
        nn.Linear(32, 2),
    )
