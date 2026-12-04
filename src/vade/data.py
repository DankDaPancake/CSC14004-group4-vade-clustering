"""Loaders MNIST / Fashion-MNIST theo giao thức docs/mnist_protocol.md (VADE-01, §1–2).

- ``smoke``: 2.000 ảnh lấy ngẫu nhiên không hoàn lại từ tập train (60.000), theo ``seed``.
- ``full``: 70.000 ảnh (gộp train + test).

``X`` trả về là ``float32`` shape ``(N, 784)`` trong ``[0, 1]``; ``y`` là ``int64`` shape ``(N,)``
và chỉ được dùng ở bước đánh giá.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

Mode = Literal["smoke", "full"]
SMOKE_SIZE = 2000


def _load(dataset_cls, mode: Mode, data_dir: str, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    if mode not in ("smoke", "full"):
        raise ValueError(f"mode phải là 'smoke' hoặc 'full', nhận được {mode!r}")
    train = dataset_cls(data_dir, train=True, download=True)
    if mode == "smoke":
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(train.data), generator=g)[:SMOKE_SIZE]
        images, labels = train.data[idx], train.targets[idx]
    else:
        test = dataset_cls(data_dir, train=False, download=True)
        images = torch.cat([train.data, test.data])
        labels = torch.cat([train.targets, test.targets])
    X = images.reshape(len(images), -1).to(torch.float32) / 255.0
    return X, labels.to(torch.int64)


def load_mnist(
    mode: Mode, data_dir: str = "data", seed: int = 42
) -> tuple[torch.Tensor, torch.Tensor]:
    """Nạp MNIST, trả về ``(X, y)``."""
    return _load(datasets.MNIST, mode, data_dir, seed)


def load_fashion_mnist(
    mode: Mode, data_dir: str = "data", seed: int = 42
) -> tuple[torch.Tensor, torch.Tensor]:
    """Nạp Fashion-MNIST, trả về ``(X, y)``."""
    return _load(datasets.FashionMNIST, mode, data_dir, seed)


def make_dataloader(
    X: torch.Tensor, batch_size: int = 100, shuffle: bool = True, seed: int = 42
) -> DataLoader:
    """DataLoader chỉ chứa ảnh ``X`` (không có nhãn); mỗi batch là tuple ``(x,)``."""
    g = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(X), batch_size=batch_size, shuffle=shuffle, generator=g)
