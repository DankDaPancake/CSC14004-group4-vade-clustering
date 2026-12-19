"""Autoencoder pretraining and variational deep embedding for grayscale images."""

from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F


def _hidden_layers(widths):
    return nn.Sequential(
        *(layer for left, right in pairwise(widths) for layer in (nn.Linear(left, right), nn.ReLU()))
    )


class Autoencoder(nn.Module):
    """Encode flattened images and decode latent vectors into pixel logits."""

    def __init__(self, input_dim: int = 784, latent_dim: int = 10):
        super().__init__()
        self.encoder = _hidden_layers((input_dim, 500, 500, 2000))
        self.mean = nn.Linear(2000, latent_dim)
        self.decoder = nn.Sequential(
            _hidden_layers((latent_dim, 2000, 500, 500)), nn.Linear(500, input_dim)
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return one deterministic embedding per input image."""
        return self.mean(self.encoder(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct a batch as pixel logits for BCE with logits."""
        return self.decoder(self.encode(x))


class VaDE(Autoencoder):
    """Extend the autoencoder with a variational posterior and diagonal GMM prior."""

    def __init__(self, input_dim: int = 784, latent_dim: int = 10, n_clusters: int = 10):
        super().__init__(input_dim, latent_dim)
        self.log_variance = nn.Linear(2000, latent_dim)
        nn.init.zeros_(self.log_variance.weight)
        nn.init.zeros_(self.log_variance.bias)
        self.cluster_logits = nn.Parameter(torch.zeros(n_clusters))
        self.cluster_means = nn.Parameter(torch.randn(n_clusters, latent_dim))
        self.cluster_logvars = nn.Parameter(torch.zeros(n_clusters, latent_dim))

    def _log_responsibilities(self, z: torch.Tensor) -> torch.Tensor:
        logvars = self.cluster_logvars.clamp(-10, 10)
        squared = (z[:, None, :] - self.cluster_means).square()
        log_density = -0.5 * (logvars + squared * (-logvars).exp()).sum(dim=-1)
        return F.log_softmax(log_density + self.cluster_logits.log_softmax(dim=0), dim=1)

    def _sample(self, x, generator=None):
        hidden = self.encoder(x)
        mean = self.mean(hidden)
        logvar = self.log_variance(hidden).clamp(-10, 10)
        noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
        z = mean + (0.5 * logvar).exp() * noise
        return self.decoder(z), mean, logvar, self._log_responsibilities(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return sampled reconstruction probabilities, posterior moments and responsibilities."""
        logits, mean, logvar, log_gamma = self._sample(x)
        return logits.sigmoid(), mean, logvar, log_gamma.exp()

    def loss(self, x: torch.Tensor, generator=None) -> dict[str, torch.Tensor]:
        """Return batch means of the negative ELBO, reconstruction NLL and joint KL.

        x contains flattened images in [0, 1]. The optional device-local generator
        drives the reparameterization noise for repeatable checkpoint evaluation."""
        logits, mean, logvar, log_gamma = self._sample(x, generator)
        recon = F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(dim=1)
        prior_logvar = self.cluster_logvars.clamp(-10, 10)
        squared = (mean[:, None, :] - self.cluster_means).square()
        gaussian_kl = 0.5 * (
            prior_logvar - logvar[:, None, :] - 1
            + (logvar.exp()[:, None, :] + squared) * (-prior_logvar).exp()
        ).sum(dim=2)
        kl = (
            log_gamma.exp()
            * (gaussian_kl + log_gamma - self.cluster_logits.log_softmax(dim=0))
        ).sum(dim=1)
        return {"loss": (recon + kl).mean(), "recon_loss": recon.mean(), "kl_loss": kl.mean()}

    @torch.no_grad()
    def cluster_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return B × K cluster probabilities evaluated at posterior means."""
        return self._log_responsibilities(self.encode(x)).exp()

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return one cluster ID per flattened image in the input batch x."""
        return self.cluster_proba(x).argmax(dim=1)
