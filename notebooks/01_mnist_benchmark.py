import marimo

__generated_with = "0.13.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import os
    import subprocess
    import time
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import torch

    from vade.baselines import run_gmm_baseline
    from vade.data import load_mnist
    from vade.metrics import count_active_clusters, evaluate_clustering, relative_error_pct
    from vade.tracking import init_wandb_run, log_epoch_metrics, log_final_metrics
    from vade.training import fit_vade, save_checkpoint
    from vade.vae import VAE, embed, train

    return (
        VAE,
        Path,
        count_active_clusters,
        embed,
        evaluate_clustering,
        fit_vade,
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
        save_checkpoint,
        subprocess,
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
        các seed `42, 123, 2026` và báo `trung bình ± độ lệch chuẩn mẫu`. Sai lệch tương đối
        $\delta_{rel} = |ACC_{nhóm} - ACC_{paper}| / ACC_{paper} \times 100$ tính trên ACC trung bình.

        | Phương pháp | Cách làm |
        | --- | --- |
        | GMM | `GaussianMixture(K, diag)` trực tiếp trên 784 pixel |
        | AE+GMM | AE pretrain của chính `fit_vade` (#6) → GMM `diag, n_init=20` trên latent (cùng AE mà VaDE dùng để khởi tạo) |
        | VAE+GMM | VAE cùng kiến trúc, prior $\mathcal{N}(0, I)$, Bernoulli decoder → GMM trên $\tilde{\mu}$ |
        | VaDE | `vade.training.fit_vade` (#6), cấu hình `configs/mnist_vade_<mode>.json`, chọn checkpoint theo ELBO, đánh giá với $z = \tilde{\mu}$ |

        **Cấu hình chạy** qua biến môi trường: `VADE_BENCH_MODE` (`full` mặc định | `smoke`),
        `VADE_SEEDS` (mặc định `42,123,2026`), `WANDB_MODE` (`offline` mặc định | `online`).
        Kết quả từng (phương pháp, seed) được lưu dạng JSON (kèm link W&B): bản `full` ở
        `results/01_mnist_benchmark/full/` (có trong repo, nên Run All hiển thị ngay bảng đã công bố),
        bản `smoke` ở `outputs/01_mnist_benchmark/smoke/`. Đặt `VADE_BENCH_OUTPUT` thành một thư mục mới để huấn luyện lại.
        """
    )


@app.cell
def _(Path, json, os, torch):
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
    OUT_DIR = Path("results" if MODE == "full" else "outputs") / "01_mnist_benchmark" / MODE
    OUT_DIR = Path(os.environ.get("VADE_BENCH_OUTPUT", OUT_DIR))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    Path("checkpoints").mkdir(exist_ok=True)
    PAPER_ACC = {"GMM": 53.73, "AE+GMM": 82.18, "VAE+GMM": 72.94, "VaDE": 94.46}
    # Dùng chung cấu hình VaDE với #6; chỉ ghi đè seed và device theo từng run.
    VADE_CONFIG = json.loads(Path(f"configs/mnist_vade_{MODE}.json").read_text(encoding="utf-8"))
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
        VADE_CONFIG,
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
    VADE_CONFIG,
    VAE,
    WANDB_MODE,
    X,
    count_active_clusters,
    embed,
    evaluate_clustering,
    fit_vade,
    init_wandb_run,
    json,
    log_epoch_metrics,
    log_final_metrics,
    run_gmm_baseline,
    save_checkpoint,
    subprocess,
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
            torch.manual_seed(seed)
            model = VAE(latent_dim=LATENT)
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

    def _cache(method: str, seed: int):
        return OUT_DIR / f"{method.replace('+', '_').lower()}_seed{seed}.json"

    def _result(method, seed, y_pred, t0, run, **extra) -> dict:
        result = {
            "method": method,
            "seed": seed,
            **evaluate_clustering(y, y_pred),
            "active_clusters": count_active_clusters(y_pred),
            "seconds": round(time.time() - t0, 1),
            "wandb_url": run.url if WANDB_MODE == "online" else None,
            **extra,
        }
        log_final_metrics(
            run,
            {k: result[k] for k in ("acc", "nmi", "ari", "active_clusters")}
            | {"final_elbo": extra.get("final_elbo")},
        )
        run.finish()
        _cache(method, seed).write_text(json.dumps(result, indent=2))
        return result

    def run_vade(seed: int) -> list[dict]:
        """Một lần ``fit_vade`` cho ra cả VaDE và AE+GMM (GMM trên chính AE đã pretrain)."""
        caches = [_cache(m, seed) for m in ("AE+GMM", "VaDE")]
        if all(c.exists() for c in caches):
            return [json.loads(c.read_text()) for c in caches]
        cfg = {**VADE_CONFIG, "seed": seed, "device": DEVICE, "experiment": "01_mnist_benchmark"}
        tags = ["table2", MODE]
        t0 = time.time()
        run = init_wandb_run(
            {**cfg, "k_clusters": cfg["n_clusters"]},
            mode=WANDB_MODE,
            name=f"01_vade_seed{seed}",
            tags=tags,
        )
        model, ae, summary = fit_vade(X, cfg, on_epoch=lambda e, **m: log_epoch_metrics(run, e, **m))
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        ckpt_dir = f"checkpoints/{MODE}"
        save_checkpoint(
            f"{ckpt_dir}/mnist_vade_k{cfg['n_clusters']}_seed{seed}.pt",
            model,
            cfg,
            summary["best_elbo"],
            commit,
        )
        save_checkpoint(f"{ckpt_dir}/mnist_ae_seed{seed}.pt", ae, cfg, None, commit)
        batches = X.split(cfg["batch_size"])
        with torch.no_grad():
            vade_pred = torch.cat([model.predict(x.to(DEVICE)).cpu() for x in batches])
            Z = torch.cat([ae.encode(x.to(DEVICE)).cpu() for x in batches])
        vade = _result("VaDE", seed, vade_pred, t0, run, final_elbo=summary["best_elbo"])

        t1 = time.time()
        ae_cfg = {
            **cfg,
            "model": "ae_gmm",
            "k_clusters": cfg["n_clusters"],
            "vade_epochs": 0,
            "lr": cfg["pretrain_lr"],
            "ae_from": f"01_vade_seed{seed}",
        }
        ae_run = init_wandb_run(ae_cfg, mode=WANDB_MODE, name=f"01_ae_gmm_seed{seed}", tags=tags)
        ae_pred, _ = run_gmm_baseline(Z, n_clusters=cfg["n_clusters"], n_init=cfg["gmm_n_init"], seed=seed)
        return [_result("AE+GMM", seed, ae_pred, t1, ae_run), vade]

    return run_method, run_vade


@app.cell
def _(SEEDS, run_method, run_vade):
    results = [run_method(m, s) for m in ("GMM", "VAE+GMM") for s in SEEDS]
    results += [r for s in SEEDS for r in run_vade(s)]
    return (results,)


@app.cell
def _(PAPER_ACC, SEEDS, mo, np, relative_error_pct, results):
    def _fmt(vals, scale=1.0, nd=2):
        a = np.asarray(vals) * scale
        return f"{a.mean():.{nd}f} ± {a.std(ddof=1):.{nd}f}" if len(a) > 1 else f"{a.mean():.{nd}f}"

    _rows = []
    for _m in ("GMM", "AE+GMM", "VAE+GMM", "VaDE"):
        _rs = [r for r in results if r["method"] == _m]
        if not _rs:
            _rows.append(f"| {_m} | — | — | — | {PAPER_ACC[_m]:.2f} | — | chưa chạy |")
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
            ("*† Theo Bảng 2 của paper (lấy từ Xie et al., 2016). DEC/AAE/LDMGI chỉ trích dẫn, nhóm "
            "không tự chạy. NMI/ARI không có trong Bảng 2 nên chỉ báo cho phương pháp nhóm chạy.*"),
        ]
    )
    mo.md(table_md)
    return (table_md,)


@app.cell
def _(mo, results):
    # Giao thức paper (§4.3): chọn lần chạy có hàm mục tiêu tốt nhất, không nhìn nhãn.
    _vade = [r for r in results if r["method"] == "VaDE"]
    _best = max(_vade, key=lambda r: r["final_elbo"]) if _vade else None
    mo.md(
        f"**Chọn theo ELBO trong ba seed:** seed `{_best['seed']}` có ELBO tốt nhất "
        f"({_best['final_elbo']:.2f}) → ACC {_best['acc'] * 100:.2f}%. "
        "ELBO giữa các seed chênh rất ít nên chọn theo ELBO không bảo đảm ACC cao nhất."
        if _best
        else ""
    )


@app.cell
def _(mo, results):
    mo.ui.table(results, label="Kết quả chi tiết từng seed")


@app.cell
def _(mo):
    mo.md(
        r"""
        ## Phân tích các lượt full đã công bố so với bài báo

        - **Số lần khởi tạo và cách chọn kết quả.** Paper chạy 10 lần khởi tạo ngẫu nhiên và báo
          lần có hàm mục tiêu tốt nhất (§4.3); nhóm báo `trung bình ± độ lệch chuẩn mẫu` trên 3 seed, nên con số của
          nhóm thường thấp hơn và có phương sai.
        - **GMM trên pixel.** GMM `diag` trên 784 chiều rất nhạy với khởi tạo và các pixel gần như
          hằng số ở viền ảnh (phương sai chỉ còn `reg_covar`); paper không nêu cấu hình GMM.
        - **AE+GMM.** Paper dùng Stacked AE pretrain kiểu DEC; nhóm huấn luyện AE end-to-end
          50 epoch với BCE. AE+GMM dùng cùng AE với VaDE. Hai phép fit GMM có thể
          khác nhau vì cách chuyển kiểu số của embedding.
        - **VAE+GMM.** Prior chuẩn đơn có thể làm các lớp chồng lấn. Thứ hạng thấp hơn
          AE+GMM trên ba seed phù hợp với Bảng 2 nhưng chưa đủ để quy nguyên nhân cho prior.
          Bản chạy gốc đặt seed trong hàm train, sau khi tạo VAE. Bản chạy lại đặt seed
          trước cả bước tạo trọng số. JSON và run đã công bố vẫn được giữ nguyên.
        - **VaDE.** Đánh giá sau khi chọn checkpoint theo ELBO. Trung bình trên ba seed
          đạt 82,02%, thấp hơn 12,44 điểm phần trăm so với 94,46% của bài báo.

        ## Đối chiếu mã tác giả ([slim1017/VaDE](https://github.com/slim1017/VaDE))

        Bản gốc phụ thuộc Theano, Keras 1.1.0 có sửa đổi và API scikit-learn cũ.
        Nhóm tự viết phép suy luận độc lập trong `scripts/check_author_weights.py`
        để kiểm tra trọng số công bố. Trên 70.000 ảnh, kết quả là 66.123 ảnh khớp nhãn
        (94,46%). Đây là kiểm tra checkpoint, chưa huấn luyện lại môi trường gốc.
        Trọng số tác giả không tham gia bất cứ lượt huấn luyện nào của nhóm.

        | Hạng mục | Mã tác giả (MNIST) | Nhóm |
        | --- | --- | --- |
        | Dữ liệu | 70.000 ảnh (train + test), chia 255 | Giống |
        | Kiến trúc | `784-500-500-2000-10`, ReLU, Sigmoid đầu ra | Giống |
        | Pretrain AE | Nạp trọng số có sẵn `pretrain_weights/ae_mnist_weights.h5` | Tự huấn luyện AE end-to-end 50 epoch |
        | Khởi tạo GMM | `mixture.GMM(diag)` mặc định (1 lần khởi tạo); chỉ gán $\mu_c, \sigma_c^2$, giữ $\pi$ đều | `GaussianMixture(diag, n_init=20)`, gán cả $\pi$ |
        | Tham số $\pi$ | Học trực tiếp (không qua softmax) | `pi_logits` + softmax |
        | Optimizer | Adam `lr=0.002`, `epsilon=1e-4` cho mạng và GMM | Adam `lr=2e-3` |
        | Giảm lr | ×0,9 mỗi 10 epoch, sàn `0.0002` | `StepLR(10, 0.9)` (không có sàn) |
        | Số epoch VaDE | **3000** | 100 |
        | Theo dõi | In ACC dùng nhãn thật mỗi epoch | Chọn theo ELBO, chỉ chấm ACC sau huấn luyện |

        Hai giả thuyết cần kiểm chứng riêng là **AE pretrain có sẵn** (chất lượng khởi tạo) và
        **ngân sách 3000 epoch** so với 100 epoch của nhóm.
        """
    )


if __name__ == "__main__":
    app.run()
