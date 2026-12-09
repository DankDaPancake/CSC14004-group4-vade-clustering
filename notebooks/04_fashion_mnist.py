import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import os
    from pathlib import Path
    from statistics import mean, stdev

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    from vade.data import load_fashion_mnist
    from vade.fashion import CLASSES

    return CLASSES, Path, json, load_fashion_mnist, mean, mo, np, os, plt, stdev


@app.cell
def _(mo):
    mo.md(
        r"""
        # 04 — Dữ liệu mới: Fashion-MNIST (VADE-10)

        Fashion-MNIST (Xiao et al., 2017) có **cùng định dạng** với MNIST (70.000 ảnh xám 28×28, 10 lớp)
        nhưng là ảnh sản phẩm thời trang của Zalando. Bộ này không có trong paper nên là phép thử khả năng
        tổng quát của VaDE ngoài chữ số viết tay.

        **Giao thức** giữ nguyên MNIST (`docs/mnist_protocol.md`), chỉ đổi dữ liệu
        (`configs/fashion_mnist_vade_full.json`): AE `784-500-500-2000-10` pretrain 50 epoch, GMM `diag`
        `n_init=20` để khởi tạo, VaDE 100 epoch với Adam `lr=2e-3`, Bernoulli decoder, chọn checkpoint theo ELBO.
        Ba phương pháp, $K = 10$:

        | Phương pháp | Cách làm |
        | --- | --- |
        | GMM | `GaussianMixture(10, diag, n_init=3)` trực tiếp trên 784 pixel |
        | AE+GMM | GMM `diag, n_init=20` trên embedding của **chính AE** đã khởi tạo VaDE cùng seed |
        | VaDE | `vade.training.fit_vade` |

        Nhãn thật chỉ dùng sau huấn luyện. Lệnh tạo kết quả (notebook chỉ đọc JSON):

        ```bash
        uv run --no-sync python -m vade.fashion --mode full --seeds 2026 42 123 --wandb-mode offline
        ```

        `VADE_FASHION_MODE=smoke` để xem kết quả chạy thử.
        """
    )


@app.cell
def _(Path, json, mo, os):
    mode = os.environ.get("VADE_FASHION_MODE", "full")
    if mode not in ("smoke", "full"):
        raise ValueError("VADE_FASHION_MODE must be smoke or full")
    root = Path("results" if mode == "full" else "outputs") / "04_fashion_mnist" / mode
    methods = ("GMM", "AE+GMM", "VaDE")
    files = {"GMM": "gmm", "AE+GMM": "ae_gmm", "VaDE": "vade"}
    results = {m: {} for m in methods}
    for _m in methods:
        for _path in sorted(root.glob(f"{files[_m]}_seed*.json")):
            _r = json.loads(_path.read_text(encoding="utf-8"))
            results[_m][_r["config"]["seed"]] = _r
    seeds = sorted(set.intersection(*(set(v) for v in results.values()))) if all(results.values()) else []
    mo.md(
        f"**Chế độ {mode}.** Seed có đủ 3 phương pháp: {', '.join(map(str, seeds)) or 'chưa có'} (`{root}`)."
    )
    return methods, results, seeds


@app.cell
def _(load_fashion_mnist, mo, mode, seeds):
    mo.stop(not seeds)
    images, labels = load_fashion_mnist(mode, seed=seeds[0])
    images = images.reshape(-1, 28, 28).numpy()
    labels = labels.numpy()
    return images, labels


@app.cell
def _(mean, methods, mo, results, seeds, stdev):
    mo.stop(not seeds)

    def _fmt(vals, scale=1.0, nd=2):
        vals = [v * scale for v in vals]
        return f"{mean(vals):.{nd}f} ± {stdev(vals):.{nd}f}" if len(vals) > 1 else f"{vals[0]:.{nd}f}"

    summary = []
    for _m in methods:
        _rs = [results[_m][s] for s in seeds]
        summary.append({
            "Phương pháp": _m,
            "ACC (%)": _fmt([r["metrics"]["acc"] for r in _rs], 100),
            "NMI": _fmt([r["metrics"]["nmi"] for r in _rs], nd=4),
            "ARI": _fmt([r["metrics"]["ari"] for r in _rs], nd=4),
            "Cụm có mẫu": _fmt([r["metrics"]["active_clusters"] for r in _rs], nd=1),
        })
    per_seed = [
        {
            "Phương pháp": _m,
            "Seed": s,
            "ACC (%)": round(100 * results[_m][s]["metrics"]["acc"], 2),
            "NMI": round(results[_m][s]["metrics"]["nmi"], 4),
            "ARI": round(results[_m][s]["metrics"]["ari"], 4),
            "ELBO": None if results[_m][s]["metrics"]["final_elbo"] is None
            else round(results[_m][s]["metrics"]["final_elbo"], 2),
            "Cụm có mẫu": results[_m][s]["metrics"]["active_clusters"],
            "W&B": results[_m][s]["wandb_url"] or f"offline · {results[_m][s]['wandb_run_id']}",
        }
        for _m in methods
        for s in seeds
    ]
    mnist_ref = "results/01_mnist_benchmark/full"
    mo.vstack([
        mo.md(f"## Độ đo, $K = 10$ ({len(seeds)} seed: {', '.join(map(str, seeds))}; mean ± std mẫu)"),
        mo.ui.table(summary, selection=None),
        mo.md("### Chi tiết từng seed"),
        mo.ui.table(per_seed, selection=None),
        mo.md(f"Mốc MNIST cùng giao thức nằm ở `{mnist_ref}` (notebook 01)."),
    ])
    return (summary,)


@app.cell
def _(Path, json, methods, mo, np, results, seeds):
    mo.stop(not seeds)
    # Same protocol on MNIST (notebook 01) for the seeds both experiments share.
    _mnist = {}
    for _m, _f in (("GMM", "gmm"), ("AE+GMM", "ae_gmm"), ("VaDE", "vade")):
        _vals = []
        for _s in seeds:
            _p = Path(f"results/01_mnist_benchmark/full/{_f}_seed{_s}.json")
            if _p.exists():
                _vals.append(json.loads(_p.read_text(encoding="utf-8"))["acc"])
        _mnist[_m] = np.mean(_vals) * 100 if _vals else None
    compare = [
        {
            "Phương pháp": _m,
            "ACC MNIST (%)": None if _mnist[_m] is None else round(_mnist[_m], 2),
            "ACC Fashion-MNIST (%)": round(100 * np.mean([results[_m][s]["metrics"]["acc"] for s in seeds]), 2),
        }
        for _m in methods
    ]
    mo.vstack([mo.md("## So với MNIST (cùng giao thức, cùng seed)"), mo.ui.table(compare, selection=None)])


@app.cell
def _(CLASSES, mo, np, plt, results, seeds):
    mo.stop(not seeds)
    _seed = seeds[0]
    _fig, _axes = plt.subplots(1, 3, figsize=(17, 5.2))
    for _ax, _m in zip(_axes, ("GMM", "AE+GMM", "VaDE"), strict=True):
        _counts = np.asarray(results[_m][_seed]["counts"])
        _keep = [c for c in range(len(_counts)) if _counts[c].sum() > 0]
        _keep.sort(key=lambda c: _counts[c].argmax())
        _norm = _counts[_keep] / _counts[_keep].sum(1, keepdims=True)
        _ax.imshow(_norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for _i in range(len(_keep)):
            for _d in range(10):
                if _norm[_i, _d] >= 0.05:
                    _ax.text(_d, _i, f"{100 * _norm[_i, _d]:.0f}", ha="center", va="center", fontsize=7,
                             color="white" if _norm[_i, _d] > 0.6 else "black")
        _ax.set_xticks(range(10), CLASSES, rotation=60, ha="right", fontsize=8)
        _ax.set_yticks(range(len(_keep)), [f"C{c}" for c in _keep])
        _ax.set_title(f"{_m} (seed {_seed}): % lớp thật trong mỗi cụm", fontsize=10)
    _fig.tight_layout()
    mo.vstack([mo.md("## Bảng phân bố lớp theo cụm"), _fig])


@app.cell
def _(CLASSES, images, mo, np, plt, results, seeds):
    mo.stop(not seeds)
    _run = results["VaDE"][seeds[0]]
    _counts = np.asarray(_run["counts"])
    _order = sorted((c for c in range(len(_counts)) if _counts[c].sum()), key=lambda c: _counts[c].argmax())
    _fig, _axes = plt.subplots(len(_order), 11, figsize=(9.5, 0.95 * len(_order)),
                               gridspec_kw={"width_ratios": [2.6] + [1] * 10})
    for _row, _c in enumerate(_order):
        _share = _counts[_c] / _counts[_c].sum()
        _top = [d for d in np.argsort(-_share)[:3] if _share[d] >= 0.1]
        _axes[_row, 0].text(0, 0.5, f"C{_c} · n={_counts[_c].sum()}\n"
                            + "\n".join(f"{CLASSES[d]} {_share[d]:.0%}" for d in _top),
                            fontsize=6.5, va="center")
        _axes[_row, 0].axis("off")
        for _j in range(10):
            _ax = _axes[_row, _j + 1]
            _idx = _run["top_indices"][_c]
            if _j < len(_idx):
                _ax.imshow(images[_idx[_j]], cmap="gray_r")
            _ax.axis("off")
    _fig.suptitle(f"VaDE (seed {seeds[0]}): 10 ảnh có γ cao nhất của mỗi cụm", fontsize=10)
    _fig.tight_layout()
    mo.vstack([mo.md("## Ảnh đại diện của từng cụm (VaDE)"), _fig])


@app.cell
def _(CLASSES, mo, np, results, seeds):
    mo.stop(not seeds)

    def merged_pairs(run, threshold=0.15):
        """Class pairs that share a cluster with at least ``threshold`` of its mass each."""
        counts = np.asarray(run["counts"])
        pairs = {}
        for c in range(len(counts)):
            n = counts[c].sum()
            if not n:
                continue
            share = counts[c] / n
            big = [d for d in np.argsort(-share) if share[d] >= threshold]
            for i, a in enumerate(big):
                for b in big[i + 1:]:
                    key = tuple(sorted((int(a), int(b))))
                    pairs[key] = pairs.get(key, 0) + int(counts[c, a] + counts[c, b])
        return pairs

    def lost_classes(run):
        counts = np.asarray(run["counts"])
        owners = {int(counts[c].argmax()) for c in range(len(counts)) if counts[c].sum()}
        return [CLASSES[d] for d in range(10) if d not in owners]

    _rows = []
    for _s in seeds:
        for _m in ("AE+GMM", "VaDE"):
            _p = merged_pairs(results[_m][_s])
            _rows.append({
                "Phương pháp": _m,
                "Seed": _s,
                "Cặp lớp chung cụm (≥15% mỗi lớp)": "; ".join(
                    f"{CLASSES[a]} + {CLASSES[b]}" for (a, b), _ in sorted(_p.items(), key=lambda kv: -kv[1])
                ) or "không có",
                "Lớp không làm đa số ở cụm nào": ", ".join(lost_classes(results[_m][_s])) or "không có",
            })
    mo.vstack([mo.md("## Các lớp bị gộp (tính tự động từ bảng đếm)"), mo.ui.table(_rows, selection=None)])


@app.cell
def _(mo, plt, results, seeds):
    mo.stop(not seeds)
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for _s in seeds:
        _h = results["VaDE"][_s]["history"]
        _axes[0].plot([e["epoch"] for e in _h], [e["elbo"] for e in _h], label=f"seed {_s}")
        _axes[1].plot([e["epoch"] for e in _h], [e["active_clusters"] for e in _h], label=f"seed {_s}")
    _axes[0].set(title="VaDE: ELBO theo epoch", xlabel="epoch", ylabel="ELBO")
    _axes[1].set(title="VaDE: số cụm có mẫu", xlabel="epoch", ylabel="cụm")
    for _ax in _axes:
        _ax.legend()
    _fig.tight_layout()
    _fig  # noqa: B018


@app.cell
def _(mo):
    mo.md(
        r"""
        ## Phân tích

        Các nhận xét dưới đây dựa trên bảng độ đo, bảng phân bố và ảnh đại diện ở trên (tính lại mỗi lần chạy).

        **Các lớp bị gộp.** Lỗi tập trung trong hai "siêu lớp" theo **hình dáng tổng thể (silhouette)**:

        - *Áo phần trên*: **T-shirt/top, Pullover, Coat, Shirt** cùng là hình chữ T/hình thang có hai tay áo;
          ở 28×28 xám, khác biệt nằm ở chi tiết nhỏ (cổ áo, khóa kéo, nút, họa tiết) mà ảnh bị nhòe.
          **Shirt** gần như không có cụm riêng: nó trải đều sang T-shirt, Pullover và Coat.
        - *Giày dép*: **Sandal, Sneaker, Ankle boot** chia nhau một vùng latent theo **độ cao cổ giày** và
          **lượng pixel trống** (quai sandal), nên ranh giới Sneaker–Sandal và Sneaker–Ankle boot dễ bị cắt sai.
        - **Trouser** và **Bag** có hình dạng riêng biệt (hai ống dọc; khối chữ nhật có quai) nên là các cụm
          sạch nhất; **Dress** khá tách biệt nhưng lẫn một phần với Coat dài.

        **Vì sao khó hơn MNIST.**

        1. *Khác biệt giữa lớp nằm ở kết cấu, không ở hình dạng.* Trên MNIST, mỗi chữ số có hình học nét viết riêng; trên
           Fashion-MNIST nhiều lớp có **cùng đường viền** và chỉ khác chi tiết bên trong. Bộ mã hoá MLP trên pixel
           phẳng, huấn luyện bằng **tái tạo BCE**, ưu tiên mã hoá đường viền và độ sáng tổng thể (phần chiếm nhiều pixel)
           hơn là chi tiết nhỏ.
        2. *Giả định Bernoulli kém phù hợp.* MNIST gần nhị phân (nét đen trên nền trắng); Fashion-MNIST có nhiều mức xám
           (vải, họa tiết), nên decoder Bernoulli mô hình hóa sai cường độ, và ELBO bị chi phối bởi việc tái tạo độ sáng.
        3. *Giả định cụm Gauss trong latent.* VaDE giả định mỗi lớp là một Gauss chéo trong không gian 10 chiều. Các
           lớp chồng lấn về ngoại hình tạo ra phân phối latent dính nhau, nên GMM prior tự nhiên gộp chúng.
        4. *Nhãn là danh mục sản phẩm, không phải cấu trúc thị giác.* "Shirt" và "T-shirt/top" là phân loại thương mại;
           một mô hình phân cụm không giám sát không có lý do để tách chúng nếu ảnh trông giống nhau.

        **So sánh phương pháp.** Bảng độ đo cho thấy học biểu diễn sâu (AE+GMM, VaDE) vẫn vượt GMM trên pixel nhờ latent
        nén cấu trúc hình dáng, nhưng khoảng cách nhỏ hơn hẳn so với MNIST, và lợi ích của bước tối ưu ELBO
        (VaDE so với AE+GMM cùng AE) không còn chắc chắn. Kết luận: VaDE tổng quát được sang dữ liệu mới về mặt quy trình,
        nhưng chất lượng cụm phụ thuộc mạnh vào việc **biểu diễn có tách được lớp hay không**. Hướng cải thiện: encoder tích chập,
        decoder liên tục (Gauss/Beta) thay Bernoulli, hoặc tăng $K$ rồi gộp cụm.
        """
    )


if __name__ == "__main__":
    app.run()
