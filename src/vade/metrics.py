"""Độ đo phân cụm theo docs/mnist_protocol.md §3.1: ACC (Hungarian), NMI, ARI."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def _to_numpy(a) -> np.ndarray:
    if hasattr(a, "detach"):  # torch.Tensor
        a = a.detach().cpu().numpy()
    return np.asarray(a).astype(np.int64).ravel()


def clustering_accuracy(y_true, y_pred) -> float:
    """ACC với ánh xạ cụm→nhãn một-một tối ưu (Kuhn–Munkres). Trả về trong ``[0, 1]``.

    Hỗ trợ số cụm khác số lớp (ma trận chi phí chữ nhật); cụm không được ghép tính là sai.
    """
    y_true, y_pred = _to_numpy(y_true), _to_numpy(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape khác nhau: {y_true.shape} vs {y_pred.shape}")
    _, t = np.unique(y_true, return_inverse=True)
    _, p = np.unique(y_pred, return_inverse=True)
    w = np.zeros((p.max() + 1, t.max() + 1), dtype=np.int64)
    np.add.at(w, (p, t), 1)
    rows, cols = linear_sum_assignment(-w)
    return float(w[rows, cols].sum() / y_true.size)


def evaluate_clustering(y_true, y_pred) -> dict[str, float]:
    """Trả về ``{"acc", "nmi", "ari"}``."""
    t, p = _to_numpy(y_true), _to_numpy(y_pred)
    return {
        "acc": clustering_accuracy(t, p),
        "nmi": float(normalized_mutual_info_score(t, p)),
        "ari": float(adjusted_rand_score(t, p)),
    }


def relative_error_pct(measured: float, reference: float) -> float:
    """``|measured - reference| / reference * 100`` (cùng đơn vị, ví dụ cùng là % hoặc tỉ lệ)."""
    if reference == 0:
        raise ValueError("reference phải khác 0")
    return abs(measured - reference) / abs(reference) * 100.0


def count_active_clusters(y_pred) -> int:
    """Số cụm có ít nhất một mẫu."""
    return int(np.unique(_to_numpy(y_pred)).size)
