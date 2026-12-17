"""离线演示用的噪声灰度图。正样本有一条随机游走的深色细线。"""

import torch
from torch.utils.data import DataLoader, TensorDataset


def _images(count: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = torch.Generator().manual_seed(seed)
    images = torch.randn(count, 1, 16, 16, generator=rng) * 0.12
    labels = torch.arange(count) % 2
    x = torch.randint(2, 14, (count // 2,), generator=rng)
    for y in range(16):
        x = (x + torch.randint(-1, 2, x.shape, generator=rng)).clamp(0, 15)
        images[1::2, 0, y, :].scatter_(1, x[:, None], -1.0)
    return images.clamp(-1, 1), labels


def training_loader(seed: int, **options: int | bool) -> DataLoader:
    """每个模型按相同顺序读取同一批样本，固定批次便于演示续训。"""
    images, labels = _images(256, 2 * seed)
    return DataLoader(TensorDataset(images, labels), batch_size=32, **options)


def test_samples(seed: int) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    """生成独立的测试集，按样本 ID 分开保存图像和真值。"""
    images, labels = _images(64, 2 * seed + 1)
    ids = [f"test-{index:03d}" for index in range(len(images))]
    return dict(zip(ids, images)), dict(zip(ids, labels.tolist()))
