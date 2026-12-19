import marimo

__generated_with = "0.13.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import os

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    from vade.baselines import run_gmm_baseline
    from vade.data import load_mnist
    from vade.metrics import count_active_clusters, evaluate_clustering, relative_error_pct
    from vade.tracking import init_wandb_run, log_final_metrics

    return (
        count_active_clusters,
        evaluate_clustering,
        init_wandb_run,
        load_mnist,
        log_final_metrics,
        mo,
        np,
        os,
        plt,
        relative_error_pct,
        run_gmm_baseline,
        torch,
    )


@app.cell
def _(mo):
    mo.md(
        """
        # 00 — Notebook mẫu (smoke test)

        Pipeline mẫu cho mọi notebook của nhóm: `load_mnist("smoke")` → GMM trên pixel gốc →
        ACC/NMI/ARI → log W&B. Cấu hình theo `docs/mnist_protocol.md` §2.1.

        Chế độ W&B lấy từ biến môi trường `WANDB_MODE` (mặc định `offline` trong notebook này;
        đặt `WANDB_MODE=online` sau khi `wandb login` để đẩy run công khai).
        """
    )


@app.cell
def _(os, torch):
    SEED = 42
    K = 10
    PAPER_GMM_ACC = 53.73  # Bảng 2, GMM trên pixel gốc (%)
    WANDB_MODE = os.environ.get("WANDB_MODE", "offline")
    config = {
        "experiment": "00_smoke_template",
        "dataset": "mnist",
        "mode": "smoke",
        "model": "gmm",
        "k_clusters": K,
        "latent_dim": 784,  # GMM chạy thẳng trên pixel
        "seed": SEED,
        "batch_size": 100,
        "pretrain_epochs": 0,
        "vade_epochs": 0,
        "lr": 0.0,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "covariance_type": "diag",
        "n_init": 3,
    }
    return K, PAPER_GMM_ACC, SEED, WANDB_MODE, config


@app.cell
def _(SEED, load_mnist):
    X, y = load_mnist("smoke", seed=SEED)
    return X, y


@app.cell
def _(K, SEED, X, config, count_active_clusters, evaluate_clustering, run_gmm_baseline, y):
    y_pred, _gmm = run_gmm_baseline(
        X, n_clusters=K, covariance_type=config["covariance_type"], n_init=config["n_init"], seed=SEED
    )
    metrics = evaluate_clustering(y, y_pred)
    active = count_active_clusters(y_pred)
    return active, metrics, y_pred


@app.cell
def _(PAPER_GMM_ACC, active, metrics, mo, relative_error_pct):
    acc_pct = metrics["acc"] * 100
    mo.md(
        f"""
        | Phương pháp | ACC (%) | NMI | ARI | Cụm active | ACC paper (%) | Sai lệch tương đối (%) |
        | --- | ---: | ---: | ---: | ---: | ---: | ---: |
        | GMM (smoke, 2.000 ảnh) | {acc_pct:.2f} | {metrics["nmi"]:.4f} | {metrics["ari"]:.4f} | {active} | {PAPER_GMM_ACC:.2f} | {relative_error_pct(acc_pct, PAPER_GMM_ACC):.2f} |

        *Smoke test chỉ có 2.000 ảnh nên không so sánh được trực tiếp với Bảng 2 (70.000 ảnh).*
        """
    )


@app.cell
def _(K, X, np, plt, y_pred):
    n_show = 10
    fig, axes = plt.subplots(K, n_show, figsize=(n_show * 0.8, K * 0.8))
    _rng = np.random.default_rng(0)
    for c in range(K):
        idx = np.flatnonzero(y_pred == c)
        pick = _rng.choice(idx, size=min(n_show, idx.size), replace=False) if idx.size else []
        for j in range(n_show):
            ax = axes[c, j]
            ax.axis("off")
            if j < len(pick):
                ax.imshow(X[pick[j]].reshape(28, 28).numpy(), cmap="gray")
        axes[c, 0].set_title(f"c{c} (n={idx.size})", fontsize=7, loc="left")
    fig.suptitle("Mẫu ảnh theo cụm GMM (smoke)")
    fig.tight_layout()
    fig  # noqa: B018 - marimo displays the last expression
    return (fig,)


@app.cell
def _(WANDB_MODE, active, config, fig, init_wandb_run, log_final_metrics, metrics):
    import wandb

    run = init_wandb_run(config, mode=WANDB_MODE, name="00_smoke_gmm_seed42", tags=["smoke", "gmm"])
    log_final_metrics(run, {**metrics, "final_elbo": None, "active_clusters": active})
    run.log({"cluster_samples": wandb.Image(fig)})
    run_url = run.url if WANDB_MODE == "online" else f"(W&B {WANDB_MODE}, không có URL)"
    run.finish()
    print("W&B run:", run_url)


if __name__ == "__main__":
    app.run()
