import numpy as np
import pytest
import torch

from vade.baselines import run_gmm_baseline
from vade.data import load_fashion_mnist, load_mnist, make_dataloader
from vade.metrics import (
    clustering_accuracy,
    count_active_clusters,
    evaluate_clustering,
    relative_error_pct,
)

# --- metrics -----------------------------------------------------------------


def test_acc_invariant_to_cluster_permutation():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 10, size=1000)
    y_pred = np.where(rng.random(1000) < 0.7, y_true, rng.integers(0, 10, size=1000))
    base = clustering_accuracy(y_true, y_pred)
    for _ in range(5):
        perm = rng.permutation(10)
        assert clustering_accuracy(y_true, perm[y_pred]) == pytest.approx(base)


def test_acc_known_values():
    assert clustering_accuracy([0, 0, 1, 1], [1, 1, 0, 0]) == 1.0
    assert clustering_accuracy([0, 0, 1, 1], [0, 0, 0, 0]) == 0.5
    # nhiều cụm hơn số lớp: cụm thừa không được ghép
    assert clustering_accuracy([0, 0, 1, 1], [0, 1, 2, 3]) == 0.5
    assert clustering_accuracy(torch.tensor([0, 1, 2]), torch.tensor([2, 0, 1])) == 1.0


def test_evaluate_and_helpers():
    m = evaluate_clustering([0, 0, 1, 1], [1, 1, 0, 0])
    assert m == pytest.approx({"acc": 1.0, "nmi": 1.0, "ari": 1.0})
    assert relative_error_pct(90.0, 100.0) == pytest.approx(10.0)
    assert relative_error_pct(0.9446, 0.9446) == 0.0
    assert count_active_clusters([0, 0, 3, 7]) == 3
    with pytest.raises(ValueError):
        relative_error_pct(1.0, 0.0)


# --- data (tải torchvision vào data/ ở lần chạy đầu) -------------------------


@pytest.fixture(scope="module")
def smoke():
    return load_mnist("smoke")


def test_load_mnist_smoke_contract(smoke):
    X, y = smoke
    assert X.shape == (2000, 784) and X.dtype == torch.float32
    assert y.shape == (2000,) and y.dtype == torch.int64
    assert X.min() >= 0.0 and X.max() <= 1.0
    X2, y2 = load_mnist("smoke", seed=42)
    assert torch.equal(X, X2) and torch.equal(y, y2)
    X3, _ = load_mnist("smoke", seed=123)
    assert not torch.equal(X, X3)


def test_load_full_shapes():
    X, y = load_mnist("full")
    assert X.shape == (70000, 784) and y.shape == (70000,)
    Xf, yf = load_fashion_mnist("smoke")
    assert Xf.shape == (2000, 784) and yf.max() <= 9


def test_load_rejects_bad_mode():
    with pytest.raises(ValueError):
        load_mnist("tiny")


def test_dataloader_yields_images_only(smoke):
    X, _ = smoke
    batches = list(make_dataloader(X, batch_size=100))
    assert len(batches) == 20
    assert len(batches[0]) == 1 and batches[0][0].shape == (100, 784)
    a = next(iter(make_dataloader(X, seed=7)))[0]
    b = next(iter(make_dataloader(X, seed=7)))[0]
    assert torch.equal(a, b)


def test_gmm_baseline_on_smoke(smoke):
    X, y = smoke
    y_pred, gmm = run_gmm_baseline(X, n_clusters=10, n_init=1)
    assert y_pred.shape == (2000,) and gmm.n_components == 10
    m = evaluate_clustering(y, y_pred)
    assert all(np.isfinite(v) for v in m.values())
    assert 0.1 < m["acc"] <= 1.0
    assert 1 <= count_active_clusters(y_pred) <= 10
