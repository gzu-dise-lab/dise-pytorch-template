"""用两张展平的二值掩码比较前景 F1。运行 python -S -B -m examples.segmentation。"""
from collections.abc import Mapping
from statistics import mean

from framework.api import Protocol, Result, compare, evaluate

PROTOCOL = Protocol("toy_masks", "test", "segmentation", labels=("背景", "前景"),
                    metric="foreground_f1_empty_zero", aggregation="pooled_pixels")
TARGETS = {"small": [1, 0], "large": [1, 1, 1, 1, 0, 0]}
A = {"small": [1, 0], "large": [1, 0, 0, 0, 0, 0]}
B = {"large": [1, 1, 1, 1, 0, 0], "small": [0, 0]}  # 刻意逆序


def counts(pred: list[int], truth: list[int]) -> tuple[int, int]:
    """返回两倍交集像素数，以及预测与真值的前景像素数之和。"""
    for mask in (pred, truth):
        if not isinstance(mask, list) or not mask:
            raise ValueError("掩码应为非空列表")
        if any(type(x) is not int or x not in (0, 1) for x in mask):
            raise ValueError("掩码应为非空的一维整数列表，元素只能是 0 或 1")
    if len(pred) != len(truth):
        raise ValueError("预测与真值的像素数不同")
    return 2 * sum(x * y for x, y in zip(pred, truth)), sum(pred) + sum(truth)


def score(pred: list[int], truth: list[int]) -> float:
    """双方均无前景时，约定前景 F1 为 0。"""
    numerator, denominator = counts(pred, truth)
    return numerator / denominator if denominator else 0.0


def aggregate(
    predictions: Mapping[str, list[int]], targets: Mapping[str, list[int]]
) -> float:
    """先按 ID 配对并累加像素计数，再算一次 F1。"""
    numerator = denominator = 0
    for key, pred in predictions.items():
        n, d = counts(pred, targets[key])
        numerator += n
        denominator += d
    return numerator / denominator if denominator else 0.0


def run(name: str, masks: Mapping[str, list[int]]) -> Result:
    # 已有预测直接送入评估，真值只参与评分。
    return evaluate(name, lambda mask: mask, masks.items(), protocol=PROTOCOL,
                    targets=TARGETS, score=score, aggregate=aggregate)


if __name__ == "__main__":
    a, b = run("A", A), run("B", B)
    pair = compare([a, b])["pairs"][0]
    ma, mb = mean(a.scores.values()), mean(b.scores.values())
    print(f"逐图平均 F1  A {ma:.4f}  B {mb:.4f}  B−A {mb-ma:+.4f}")
    print(f"汇总像素 F1  A {a.value:.4f}  B {b.value:.4f}  B−A {pair['delta']:+.4f}")
