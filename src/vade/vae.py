"""Baseline AE+GMM và VAE+GMM cho Bảng 2 (VADE-07).

Kiến trúc theo docs/mnist_protocol.md §2.2: encoder ``784-500-500-2000-10``, decoder
``10-2000-500-500-784`` (ReLU, Sigmoid ở lớp cuối — Bernoulli). VAE dùng prior ``N(0, I)``.
Sau huấn luyện, GMM được fit trên embedding xác định (AE: ``z``; VAE: ``mu``).
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HIDDEN = (500, 500, 2000)


def _mlp(dims: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for a, b in pairwise(dims):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers)


class AutoEncoder(nn.Module):
    """AE đối xứng; ``encode`` trả embedding ``(B, latent_dim)``."""

    def __init__(self, input_dim: int = 784, latent_dim: int = 10):
        super().__init__()
        self.encoder = nn.Sequential(_mlp([input_dim, *HIDDEN]), nn.Linear(HIDDEN[-1], latent_dim))
        self.decoder = nn.Sequential(
            _mlp([latent_dim, *HIDDEN[::-1]]), nn.Linear(HIDDEN[0], input_dim), nn.Sigmoid()
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def loss(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        recon = F.binary_cross_entropy(self.decoder(self.encode(x)), x, reduction="none").sum(1)
        return {"loss": recon.mean(), "recon_loss": recon.mean()}


class VAE(nn.Module):
    """VAE chuẩn, prior ``N(0, I)``; ``encode`` trả ``mu`` (dùng cho GMM và đánh giá)."""

    def __init__(self, input_dim: int = 784, latent_dim: int = 10):
        super().__init__()
        self.body = _mlp([input_dim, *HIDDEN])
        self.mu = nn.Linear(HIDDEN[-1], latent_dim)
        self.logvar = nn.Linear(HIDDEN[-1], latent_dim)
        self.decoder = nn.Sequential(
            _mlp([latent_dim, *HIDDEN[::-1]]), nn.Linear(HIDDEN[0], input_dim), nn.Sigmoid()
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.mu(self.body(x))

    def loss(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.body(x)
        mu, logvar = self.mu(h), self.logvar(h).clamp(-10.0, 10.0)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        x_hat = self.decoder(z).clamp(1e-6, 1 - 1e-6)
        recon = F.binary_cross_entropy(x_hat, x, reduction="none").sum(1)
        kl = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).sum(1)
        return {"loss": (recon + kl).mean(), "recon_loss": recon.mean(), "kl_loss": kl.mean()}


def train(
    model: nn.Module,
    X: torch.Tensor,
    epochs: int,
    lr: float = 1e-3,
    batch_size: int = 100,
    seed: int = 42,
    device: str = "cpu",
    on_epoch: Callable[[int, dict[str, float]], None] | None = None,
) -> nn.Module:
    """Huấn luyện không giám sát (chỉ dùng ``X``) bằng Adam; ``on_epoch(epoch, metrics)`` để log.

    Dữ liệu được đưa cả lên ``device`` và chia batch thủ công (nhanh hơn DataLoader cho MLP nhỏ).
    """
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model.to(device).train()
    X = X.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(1, epochs + 1):
        sums: dict[str, float] = {}
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), batch_size):
            out = model.loss(X[perm[i : i + batch_size]])
            opt.zero_grad()
            out["loss"].backward()
            opt.step()
            for k, v in out.items():
                sums[k] = sums.get(k, 0.0) + v.item()
        n_batches = -(-len(X) // batch_size)
        metrics = {k: v / n_batches for k, v in sums.items()}
        if not np.isfinite(metrics["loss"]):
            raise FloatingPointError(f"loss không hữu hạn ở epoch {epoch}")
        if on_epoch is not None:
            on_epoch(epoch, metrics)
    return model


@torch.no_grad()
def embed(model: nn.Module, X: torch.Tensor, batch_size: int = 1000) -> np.ndarray:
    """Embedding xác định của toàn bộ ``X`` dưới dạng ``float64`` numpy ``(N, latent_dim)``."""
    model.eval()
    device = next(model.parameters()).device
    out = [
        model.encode(X[i : i + batch_size].to(device)).cpu() for i in range(0, len(X), batch_size)
    ]
    return torch.cat(out).double().numpy()
