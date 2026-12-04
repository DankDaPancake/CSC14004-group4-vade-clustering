"""Baseline GMM (Bảng 2: GMM trên pixel gốc; AE+GMM / VAE+GMM dùng lại trên latent)."""

from __future__ import annotations

import numpy as np
from sklearn.mixture import GaussianMixture


def run_gmm_baseline(
    X,
    n_clusters: int = 10,
    covariance_type: str = "diag",
    n_init: int = 3,
    seed: int = 42,
) -> tuple[np.ndarray, GaussianMixture]:
    """Fit GMM không giám sát trên ``X`` (tensor hoặc array ``(N, D)``), trả ``(y_pred, gmm)``."""
    if hasattr(X, "detach"):
        X = X.detach().cpu().numpy()
    X = np.asarray(X, dtype=np.float64)
    gmm = GaussianMixture(
        n_components=n_clusters,
        covariance_type=covariance_type,
        n_init=n_init,
        random_state=seed,
    )
    y_pred = gmm.fit_predict(X)
    return y_pred.astype(np.int64), gmm
