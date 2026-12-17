"""可选的图片目录输入。只读取当前操作用到的划分。"""

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


def _files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"缺少图片目录 {directory}")
    files = sorted(p for p in directory.rglob("*")
                   if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        raise ValueError(f"{directory} 下没有 JPG 或 PNG 图片")
    return files


def _read_image(path: Path) -> torch.Tensor:
    with Image.open(path) as source:
        image = source.convert("L").resize((16, 16), Image.Resampling.BILINEAR)
        pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    return pixels.reshape(1, 16, 16).float() / 127.5 - 1


class LabeledImages(Dataset):
    def __init__(self, directory: Path) -> None:
        self.samples = [(path, label) for label in (0, 1)
                        for path in _files(directory / str(label))]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        return _read_image(path), label


def training_loader(root: Path, seed: int, **options: int | bool) -> DataLoader:
    """按种子打乱训练集，防止批次只包含同一类别。"""
    return DataLoader(LabeledImages(root / "train"), batch_size=32, shuffle=True,
                      generator=torch.Generator().manual_seed(seed), **options)


def samples(root: Path, predict: bool) -> tuple[dict[str, torch.Tensor], dict[str, int] | None]:
    """用相对路径标识样本，预测模式不读取标签目录。"""
    if predict:
        directory = root / "predict"
        return {p.relative_to(directory).as_posix(): _read_image(p) for p in _files(directory)}, None
    directory = root / "test"
    images = {}
    targets = {}
    for path, label in LabeledImages(directory).samples:
        key = path.relative_to(directory).as_posix()
        images[key] = _read_image(path)
        targets[key] = label
    return images, targets
