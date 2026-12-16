"""卷积模型在各个位置共用同一组局部特征。"""

from torch import nn


def build_model() -> nn.Module:
    """输入 [N, 1, 16, 16] 灰度图，输出 [N, 2] 原始分类得分。"""
    return nn.Sequential(
        nn.Conv2d(1, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 2),
    )
