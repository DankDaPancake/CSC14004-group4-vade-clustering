import numpy as np
import torch

from vade.vae import VAE, embed, train


def test_train_reduces_loss_and_embeds():
    torch.manual_seed(0)
    X = (torch.rand(300, 784) > 0.7).float()
    history = []
    model = train(VAE(), X, epochs=3, batch_size=50, on_epoch=lambda e, m: history.append(m))
    assert history[-1]["loss"] < history[0]["loss"]
    Z = embed(model, X)
    assert Z.shape == (300, 10) and np.isfinite(Z).all()
    assert np.array_equal(Z, embed(model, X))  # embedding xác định (VAE dùng mu)


def test_vae_reports_kl():
    out = VAE().loss(torch.rand(8, 784))
    assert {"loss", "recon_loss", "kl_loss"} <= out.keys()
    assert out["kl_loss"].item() >= 0
