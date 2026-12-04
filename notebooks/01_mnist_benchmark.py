import marimo

__generated_with = "0.13.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import os
    import time
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import torch

    from vade.baselines import run_gmm_baseline
    from vade.data import load_mnist
    from vade.metrics import count_active_clusters, evaluate_clustering, relative_error_pct
    from vade.tracking import init_wandb_run, log_epoch_metrics, log_final_metrics
    from vade.vae import VAE, AutoEncoder, embed, train

    return (
        VAE,
        AutoEncoder,
        Path,
        count_active_clusters,
        embed,
        evaluate_clustering,
        init_wandb_run,
        json,
        load_mnist,
        log_epoch_metrics,
        log_final_metrics,
        mo,
        np,
        os,
        relative_error_pct,
        run_gmm_baseline,
        time,
        torch,
        train,
    )


@app.cell
def _(mo):
    mo.md(
        r"""
        # 01 — Benchmark MNIST: tái hiện Bảng 2 (VADE-07)

        Đánh giá **GMM**, **AE+GMM**, **VAE+GMM** và **VaDE** trên **70.000 ảnh MNIST**
        (train + test), $K = 10$, theo `docs/mnist_protocol.md` §2.2 và §3.

        **Giao thức.** Nhãn thật chỉ được dùng ở bước tính ACC/NMI/ARI. Mỗi phương pháp chạy với
        các seed `42, 123, 2026` và báo `mean ± std`. Sai lệch tương đối
        $\delta_{rel} = |ACC_{nhóm} - ACC_{paper}| / ACC_{paper} \times 100$ tính trên ACC trung bình.

        | Phương pháp | Cách làm |
        | --- | --- |
        | GMM | `GaussianMixture(K, diag)` trực tiếp trên 784 pixel |
        | AE+GMM | AE `784-500-500-2000-10` (BCE, Adam `1e-3`) → GMM `diag, n_init=20` trên latent |
        | VAE+GMM | VAE cùng kiến trúc, prior $\mathcal{N}(0, I)$, Bernoulli decoder → GMM trên $\tilde{\mu}$ |
        | VaDE | Mô hình và checkpoint `K=10` từ `#6` (Đăng) |

        **Cấu hình chạy** qua biến môi trường: `VADE_BENCH_MODE` (`full` mặc định | `smoke`),
        `VADE_SEEDS` (mặc định `42,123,2026`), `WANDB_MODE` (`offline` mặc định | `online`).
        Kết quả từng (phương pháp, seed) được lưu ở `outputs/01_mnist_benchmark/<mode>/` nên chạy
        lại notebook không phải huấn luyện lại; xoá thư mục đó để chạy mới.
        """
    )
    return


@app.cell
def _(Path, os, torch):
    MODE = os.environ.get("VADE_BENCH_MODE", "full")
    SEEDS = [int(s) for s in os.environ.get("VADE_SEEDS", "42,123,2026").split(",")]
    WANDB_MODE = os.environ.get("WANDB_MODE", "offline")
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    K = 10
    LATENT = 10
    BATCH = 100
    PRETRAIN_EPOCHS = 50 if MODE == "full" else 2
    LR = 1e-3
    GMM_PIXEL_N_INIT = 3 if MODE == "full" else 1
    GMM_LATENT_N_INIT = 20 if MODE == "full" else 3
    OUT_DIR = Path("outputs/01_mnist_benchmark") / MODE
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    Path("checkpoints").mkdir(exist_ok=True)
    PAPER_ACC = {"GMM": 53.73, "AE+GMM": 82.18, "VAE+GMM": 72.94, "VaDE": 94.46}
    print(f"mode={MODE} seeds={SEEDS} device={DEVICE} wandb={WANDB_MODE}")
    return (
        BATCH,
        DEVICE,
        GMM_LATENT_N_INIT,
        GMM_PIXEL_N_INIT,
        K,
        LATENT,
        LR,
        MODE,
        OUT_DIR,
        PAPER_ACC,
        PRETRAIN_EPOCHS,
        SEEDS,
        WANDB_MODE,
    )


@app.cell
def _(MODE, load_mnist):
    X, y = load_mnist(MODE)
    print(X.shape, y.shape)
    return X, y


@app.cell
def _(
    BATCH,
    DEVICE,
    GMM_LATENT_N_INIT,
    GMM_PIXEL_N_INIT,
    K,
    LATENT,
    LR,
    MODE,
    OUT_DIR,
    PRETRAIN_EPOCHS,
    VAE,
    WANDB_MODE,
    AutoEncoder,
    X,
    count_active_clusters,
    embed,
    evaluate_clustering,
    init_wandb_run,
    json,
    log_epoch_metrics,
    log_final_metrics,
    run_gmm_baseline,
    time,
    torch,
    train,
    y,
):
    def run_method(method: str, seed: int) -> dict:
        """Chạy một (phương pháp, seed), log W&B và cache kết quả ra JSON."""
        cache = OUT_DIR / f"{method.replace('+', '_').lower()}_seed{seed}.json"
        if cache.exists():
            return json.loads(cache.read_text())
        is_deep = method != "GMM"
        config = {
            "experiment": "01_mnist_benchmark",
            "dataset": "mnist",
            "mode": MODE,
            "model": method.replace("+", "_").lower(),
            "k_clusters": K,
            "latent_dim": LATENT if is_deep else 784,
            "seed": seed,
            "batch_size": BATCH,
            "pretrain_epochs": PRETRAIN_EPOCHS if is_deep else 0,
            "vade_epochs": 0,
            "lr": LR if is_deep else 0.0,
            "device": DEVICE,
            "gmm_n_init": GMM_LATENT_N_INIT if is_deep else GMM_PIXEL_N_INIT,
        }
        run = init_wandb_run(
            config, mode=WANDB_MODE, name=f"01_{config['model']}_seed{seed}", tags=["table2", MODE]
        )
        t0 = time.time()
        if is_deep:
            model = AutoEncoder(latent_dim=LATENT) if method == "AE+GMM" else VAE(latent_dim=LATENT)
            train(
                model, X, PRETRAIN_EPOCHS, lr=LR, batch_size=BATCH, seed=seed, device=DEVICE,
                on_epoch=lambda e, m: log_epoch_metrics(run, e, **m),
            )
            torch.save(
                {"model_state_dict": model.state_dict(), "config": config},
                f"checkpoints/mnist_{config['model'].split('_')[0]}_seed{seed}.pt",
            )
            feats = embed(model, X)
        else:
            feats = X
        y_pred, _ = run_gmm_baseline(feats, n_clusters=K, n_init=config["gmm_n_init"], seed=seed)
        result = {
            "method": method,
            "seed": seed,
            **evaluate_clustering(y, y_pred),
            "active_clusters": count_active_clusters(y_pred),
            "seconds": round(time.time() - t0, 1),
            "wandb_url": run.url if WANDB_MODE == "online" else None,
        }
        log_final_metrics(
            run, {k: result[k] for k in ("acc", "nmi", "ari", "active_clusters")} | {"final_elbo": None}
        )
        run.finish()
        cache.write_text(json.dumps(result, indent=2))
        return result

    return (run_method,)


@app.cell
def _(SEEDS, run_method):
    results = [run_method(m, s) for m in ("GMM", "AE+GMM", "VAE+GMM") for s in SEEDS]
    return (results,)


@app.cell
def _(mo):
    mo.md(
        r"""
        ## VaDE (chờ `#6`)

        Mô hình VaDE và checkpoint `checkpoints/mnist_vade_k10_seed<seed>.pt` do Đăng bàn giao ở
        `#6` chưa có trên `main`. Khi `#6` merge, thêm VaDE vào `run_method` bằng API
        `fit_vade(...)` / `predict(x)` (đánh giá với $z = \tilde{\mu}$, chọn checkpoint theo ELBO cao
        nhất) và log `final_elbo`. Đến lúc đó, hàng VaDE trong bảng dưới để trống.
        """
    )
    return


@app.cell
def _(PAPER_ACC, SEEDS, mo, np, relative_error_pct, results):
    def _fmt(vals, scale=1.0, nd=2):
        a = np.asarray(vals) * scale
        return f"{a.mean():.{nd}f} ± {a.std():.{nd}f}" if len(a) > 1 else f"{a.mean():.{nd}f}"

    _rows = []
    for _m in ("GMM", "AE+GMM", "VAE+GMM", "VaDE"):
        _rs = [r for r in results if r["method"] == _m]
        if not _rs:
            _rows.append(f"| {_m} | — | — | — | {PAPER_ACC[_m]:.2f} | — | chờ `#6` |")
            continue
        _acc = np.mean([r["acc"] for r in _rs]) * 100
        _links = ", ".join(
            f"[s{r['seed']}]({r['wandb_url']})" if r["wandb_url"] else f"s{r['seed']} (offline)"
            for r in _rs
        )
        _rows.append(
            f"| {_m} | {_fmt([r['acc'] for r in _rs], 100)} | {_fmt([r['nmi'] for r in _rs], nd=4)} "
            f"| {_fmt([r['ari'] for r in _rs], nd=4)} | {PAPER_ACC[_m]:.2f} "
            f"| {relative_error_pct(_acc, PAPER_ACC[_m]):.2f} | {_links} |"
        )
    table_md = "\n".join(
        [
            f"## Bảng 2 — MNIST, $K = 10$ ({len(SEEDS)} seed: {', '.join(map(str, SEEDS))})",
            "",
            "| Phương pháp | ACC nhóm (%) | NMI | ARI | ACC paper (%) | Sai lệch tương đối (%) | W&B |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
            *_rows,
            "| DEC | — | — | — | 84.30† | — | chỉ trích dẫn |",
            "| AAE | — | — | — | 83.48 | — | chỉ trích dẫn |",
            "| LDMGI | — | — | — | 84.09† | — | chỉ trích dẫn |",
            "",
            "*† Theo Bảng 2 của paper (lấy từ Xie et al., 2016). DEC/AAE/LDMGI chỉ trích dẫn, nhóm "
            "không tự chạy. NMI/ARI không có trong Bảng 2 nên chỉ báo cho phương pháp nhóm chạy.*",
        ]
    )
    mo.md(table_md)
    return (table_md,)


@app.cell
def _(mo, results):
    mo.ui.table(results, label="Kết quả chi tiết từng seed")
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## Phân tích sai lệch so với paper

        - **Số lần khởi tạo và cách chọn kết quả.** Paper chạy 10 lần khởi tạo ngẫu nhiên và báo
          lần có hàm mục tiêu tốt nhất (§4.3); nhóm báo `mean ± std` trên 3 seed, nên con số của
          nhóm thường thấp hơn và có phương sai.
        - **GMM trên pixel.** GMM `diag` trên 784 chiều rất nhạy với khởi tạo và các pixel gần như
          hằng số ở viền ảnh (phương sai chỉ còn `reg_covar`); paper không nêu cấu hình GMM.
        - **AE+GMM.** Paper dùng Stacked AE pretrain kiểu DEC; nhóm huấn luyện AE end-to-end
          50 epoch với BCE. Chất lượng latent phụ thuộc mạnh vào bước pretrain này.
        - **VAE+GMM.** Prior $\mathcal{N}(0, I)$ ép các cụm chồng lên nhau trong latent nên GMM
          tách cụm kém hơn AE+GMM — đúng xu hướng của paper (72,94% < 82,18%).
        - **VaDE.** Đối chiếu với 94,46% sẽ được bổ sung khi `#6` hoàn tất.

        ## Đối chiếu mã tác giả ([slim1017/VaDE](https://github.com/slim1017/VaDE))

        Mã tác giả viết bằng Python 2 + Theano + một bản Keras 1.x tùy biến
        (`compile(..., add_trainable_weights=..., add_optimizer=...)` không có trong Keras chính thức),
        đồng thời gọi `sklearn.mixture.GMM` và `sklearn.utils.linear_assignment_` — cả hai đã bị
        gỡ khỏi scikit-learn từ bản 0.20/0.23. Vì vậy nhóm **không chạy lại được** trong môi trường
        hiện đại và đối chiếu bằng cách đọc mã (`VaDE.py`):

        | Hạng mục | Mã tác giả (MNIST) | Nhóm |
        | --- | --- | --- |
        | Dữ liệu | 70.000 ảnh (train + test), chia 255 | Giống |
        | Kiến trúc | `784-500-500-2000-10`, ReLU, Sigmoid đầu ra | Giống |
        | Pretrain AE | Nạp trọng số có sẵn `pretrain_weights/ae_mnist_weights.h5` | Tự huấn luyện AE end-to-end 50 epoch |
        | Khởi tạo GMM | `mixture.GMM(diag)` mặc định (1 lần khởi tạo); chỉ gán $\mu_c, \sigma_c^2$, giữ $\pi$ đều | `GaussianMixture(diag, n_init=20)`, gán cả $\pi$ |
        | Tham số $\pi$ | Học trực tiếp (không qua softmax) | `pi_logits` + softmax |
        | Optimizer | Adam `lr=0.002`, `epsilon=1e-4` cho mạng và GMM | Adam `lr=2e-3` |
        | Giảm lr | ×0,9 mỗi 10 epoch, sàn `0.0002` | `StepLR(10, 0.9)` (không có sàn) |
        | Số epoch VaDE | **3000** | 100–300 |
        | Theo dõi | In ACC dùng nhãn thật mỗi epoch | ACC chỉ để theo dõi, chọn checkpoint theo ELBO |

        Hai khác biệt dễ ảnh hưởng nhất đến ACC là **AE pretrain có sẵn** (chất lượng khởi tạo) và
        **ngân sách 3000 epoch** so với 100–300 epoch của nhóm.
        """
    )
    return


if __name__ == "__main__":
    app.run()
