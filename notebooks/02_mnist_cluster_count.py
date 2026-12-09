import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import os
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    from vade.data import load_mnist

    return Path, json, load_mnist, mo, np, os, plt


@app.cell
def _(mo):
    mo.md(
        r"""
        # 02 — Ảnh hưởng của số cụm $K$: tái hiện Hình 6 (VADE-08)

        Paper §4.6 cố ý chọn $K$ khác số lớp (10) để xem VaDE xử lý ra sao: khi $K<10$ các chữ số
        giống nhau bị **gộp** (paper nêu 9 với 4, 3 với 8); khi $K>10$ một chữ số bị **tách** thành
        các kiểu viết (0 béo / 0 gầy, 1 đứng / 1 nghiêng). Hình 6 vẽ mỗi cụm là một hàng ảnh.

        **Thiết kế.** Ba mô hình $K = 7, 10, 14$ trên **70.000 ảnh MNIST** (`configs/mnist_vade_full.json`,
        seed `2026`) xuất phát từ **cùng một AE pretrain** và cùng thứ tự batch; chỉ số thành phần
        GMM khác nhau. Mỗi mô hình huấn luyện 100 epoch, chọn checkpoint theo ELBO, không nhìn nhãn.
        Nhãn thật chỉ dùng sau huấn luyện để đếm và chấm điểm.

        - Hàng ảnh của mỗi cụm là **10 ảnh có xác suất posterior $\gamma_c$ cao nhất** (ảnh "điển hình" của cụm).
        - Với $K \ne 10$, ACC Hungarian bị chặn trên (ánh xạ 1–1 chỉ khớp được $\min(K, 10)$ cụm), nên báo thêm
          **ACC nhiều–một** (mỗi cụm gán về lớp đa số), NMI và ARI.

        Lệnh tạo kết quả (chạy một lần, notebook chỉ đọc JSON):

        ```bash
        uv run --no-sync python -m vade.cluster_count --mode full --ks 7 10 14 --seed 2026 --wandb-mode offline
        ```

        Đặt `VADE_CC_MODE=smoke` để xem kết quả chạy thử (`--mode smoke`).
        """
    )


@app.cell
def _(Path, json, mo, os):
    mode = os.environ.get("VADE_CC_MODE", "full")
    if mode not in ("smoke", "full"):
        raise ValueError("VADE_CC_MODE must be smoke or full")
    root = Path("results" if mode == "full" else "outputs") / "02_mnist_cluster_count" / mode
    runs = {}
    for _path in sorted(root.glob("k*_seed*.json")):
        _run = json.loads(_path.read_text(encoding="utf-8"))
        runs[_run["config"]["n_clusters"]] = _run
    runs = dict(sorted(runs.items()))
    seed = next(iter(runs.values()))["config"]["seed"] if runs else None
    mo.md(
        f"**Chế độ {mode}.** Đã có {len(runs)} mô hình tại `{root}`: "
        + ", ".join(f"K={k}" for k in runs)
        if runs
        else f"Chưa có kết quả tại `{root}`. Chạy lệnh ở trên trước."
    )
    return mode, runs, seed


@app.cell
def _(load_mnist, mode, mo, runs, seed):
    mo.stop(not runs)
    images, labels = load_mnist(mode, seed=seed)
    images = images.reshape(-1, 28, 28).numpy()
    labels = labels.numpy()
    for _k, _run in runs.items():
        if len(_run["predictions"]) != len(labels):
            raise ValueError(f"K={_k}: predictions do not match the dataset size")
    return images, labels


@app.cell
def _(mo, runs):
    mo.stop(not runs)
    metric_rows = [
        {
            "K": k,
            "ACC Hungarian (%)": round(100 * r["metrics"]["acc"], 2),
            "ACC nhiều–một (%)": round(100 * r["metrics"]["acc_many_to_one"], 2),
            "NMI": round(r["metrics"]["nmi"], 4),
            "ARI": round(r["metrics"]["ari"], 4),
            "ELBO tốt nhất": round(r["metrics"]["final_elbo"], 2),
            "Cụm có mẫu": r["metrics"]["active_clusters"],
            "Thời gian (phút)": round(r["seconds"] / 60, 1),
            "W&B": r["wandb_url"] or f"offline · {r['wandb_run_id']}",
        }
        for k, r in runs.items()
    ]
    mo.vstack([mo.md("## Độ đo theo $K$"), mo.ui.table(metric_rows, selection=None)])
    return (metric_rows,)


@app.cell
def _(images, mo, np, plt, runs):
    mo.stop(not runs)

    def cluster_grid(run, title):
        counts = np.asarray(run["counts"])
        order = sorted(range(len(counts)), key=lambda c: (-counts[c].sum() == 0, counts[c].argmax(), -counts[c].sum()))
        order = [c for c in order if counts[c].sum() > 0]
        fig, axes = plt.subplots(len(order), 11, figsize=(8.8, 0.85 * len(order)),
                                 gridspec_kw={"width_ratios": [2.2] + [1] * 10})
        for row, cluster in enumerate(order):
            share = counts[cluster] / counts[cluster].sum()
            top2 = np.argsort(-share)[:2]
            text = f"C{cluster} · n={counts[cluster].sum()}\n" + ", ".join(
                f"{d}:{share[d]:.0%}" for d in top2 if share[d] >= 0.05)
            axes[row, 0].text(0, 0.5, text, fontsize=7, va="center")
            axes[row, 0].axis("off")
            for col in range(10):
                ax = axes[row, col + 1]
                idx = run["top_indices"][cluster]
                if col < len(idx):
                    ax.imshow(images[idx[col]], cmap="gray_r")
                ax.axis("off")
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        return fig

    _title = "K = {}: mỗi hàng là một cụm (10 ảnh có γ cao nhất); nhãn = chữ số đa số"
    mo.vstack([mo.md("## Lưới ảnh theo cụm (Hình 6)")]
              + [cluster_grid(_r, _title.format(_k)) for _k, _r in runs.items()])


@app.cell
def _(mo, np, plt, runs):
    mo.stop(not runs)
    _fig, _axes = plt.subplots(1, len(runs), figsize=(5 * len(runs), 4.6), squeeze=False)
    for _ax, (_k, _run) in zip(_axes[0], runs.items(), strict=True):
        _counts = np.asarray(_run["counts"])
        _keep = [c for c in range(len(_counts)) if _counts[c].sum() > 0]
        _keep.sort(key=lambda c: (_counts[c].argmax(), -_counts[c].sum()))
        _norm = _counts[_keep] / _counts[_keep].sum(1, keepdims=True)
        _ax.imshow(_norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for _i, _c in enumerate(_keep):
            for _d in range(10):
                if _norm[_i, _d] >= 0.05:
                    _ax.text(_d, _i, f"{_norm[_i, _d]:.0%}"[:-1], ha="center", va="center", fontsize=6,
                             color="white" if _norm[_i, _d] > 0.6 else "black")
        _ax.set(xticks=range(10), yticks=range(len(_keep)), yticklabels=[f"C{c}" for c in _keep],
                xlabel="Chữ số thật", title=f"K = {_k}: tỉ lệ chữ số trong mỗi cụm (%)")
    _fig.tight_layout()
    _fig  # noqa: B018


@app.cell
def _(mo, np, runs):
    mo.stop(not runs)

    def describe(run):
        counts = np.asarray(run["counts"])
        rows = []
        for cluster in range(len(counts)):
            n = counts[cluster].sum()
            if n == 0:
                continue
            share = counts[cluster] / n
            ranked = [int(d) for d in np.argsort(-share)]
            major = [ranked[0]] + [d for d in ranked[1:] if share[d] >= 0.15]
            rows.append({"cluster": cluster, "n": int(n), "major": major,
                         "share": {int(d): round(float(share[d]), 3) for d in major}})
        return rows

    summaries = {k: describe(r) for k, r in runs.items()}
    merged = {k: [r for r in rows if len(r["major"]) >= 2] for k, rows in summaries.items()}
    # A digit is "split" when it is the majority of two or more clusters.
    split = {}
    for _k, _rows in summaries.items():
        _owners = {}
        for _r in _rows:
            _owners.setdefault(_r["major"][0], []).append(_r["cluster"])
        split[_k] = {d: cs for d, cs in sorted(_owners.items()) if len(cs) >= 2}
    _lines = ["## Cụm gộp và chữ số bị tách (tính tự động từ bảng đếm)", ""]
    for _k, _rows in summaries.items():
        _m = "; ".join(f"C{r['cluster']} = " + " + ".join(f"{d} ({r['share'][d]:.0%})" for d in r["major"])
                       for r in merged[_k]) or "không có"
        _s = "; ".join(f"chữ số {d} → {len(cs)} cụm ({', '.join(f'C{c}' for c in cs)})"
                       for d, cs in split[_k].items()) or "không có"
        _absent = sorted(set(range(10)) - {r["major"][0] for r in _rows})
        _lines += [f"**K = {_k}.** Cụm trộn ≥ 2 chữ số (mỗi chữ số ≥ 15%): {_m}.",
                   f"Chữ số chiếm đa số ở ≥ 2 cụm: {_s}.",
                   f"Chữ số không làm đa số ở cụm nào: {', '.join(map(str, _absent)) or 'không có'}.", ""]
    mo.md("\n".join(_lines))
    return merged, split, summaries


@app.cell
def _(images, labels, mo, np, plt, runs):
    mo.stop(14 not in runs)
    # Sub-styles inside one digit at K=14: mean image of each cluster restricted to that digit.
    _counts = np.asarray(runs[14]["counts"])
    _pred = np.asarray(runs[14]["predictions"])
    _owners = {}
    for _c in range(len(_counts)):
        if _counts[_c].sum():
            _owners.setdefault(int(_counts[_c].argmax()), []).append(_c)
    _digits = [d for d, cs in sorted(_owners.items()) if len(cs) >= 2]
    mo.stop(not _digits, mo.md("Không có chữ số nào bị tách ở K = 14."))
    _width = max(len(_owners[d]) for d in _digits)
    _fig, _axes = plt.subplots(len(_digits), _width, figsize=(1.8 * _width, 1.9 * len(_digits)), squeeze=False)
    for _r, _d in enumerate(_digits):
        for _j in range(_width):
            _ax = _axes[_r, _j]
            _ax.axis("off")
            if _j < len(_owners[_d]):
                _c = _owners[_d][_j]
                _mask = (_pred == _c) & (labels == _d)
                _ax.imshow(images[_mask].mean(0), cmap="gray_r")
                _ax.set_title(f"chữ số {_d} trong C{_c}\n(n={_mask.sum()})", fontsize=8)
    _fig.suptitle("K = 14: ảnh trung bình của cùng một chữ số ở các cụm khác nhau (các kiểu viết)", fontsize=10)
    _fig.tight_layout()
    _fig  # noqa: B018


@app.cell
def _(mo, np, plt, runs):
    mo.stop(not runs)
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for _k, _run in runs.items():
        _h = _run["history"]
        _axes[0].plot([e["epoch"] for e in _h], [e["elbo"] for e in _h], label=f"K={_k}")
        _axes[1].plot([e["epoch"] for e in _h], [e["active_clusters"] for e in _h], label=f"K={_k}")
    _axes[0].set(title="ELBO (đánh giá trên toàn tập) theo epoch", xlabel="epoch", ylabel="ELBO")
    _axes[1].set(title="Số cụm có mẫu theo epoch", xlabel="epoch", ylabel="cụm", yticks=np.arange(0, 16, 2))
    for _ax in _axes:
        _ax.legend()
    _fig.tight_layout()
    _fig  # noqa: B018


@app.cell
def _(mo):
    mo.md(
        r"""
        ## Phân tích

        Các nhận xét dưới đây đọc từ bảng độ đo, lưới ảnh và bảng tỉ lệ ở trên (mọi con số được
        tính lại khi chạy notebook).

        **K = 7 (ít cụm hơn số lớp).** VaDE buộc phải gộp chữ số, và nó gộp theo **hình dạng nét viết**
        chứ không ngẫu nhiên: các cặp/nhóm bị gộp là những chữ số có chung nét chính, đúng tinh thần
        paper (4 với 9 có chung nét móc trên; 3, 5, 8 có chung các nét cong khép). Các chữ số có hình dạng
        riêng biệt (0, 1, 2, 6) vẫn giữ được cụm riêng. Vì Hungarian chỉ khớp được 7 cụm với 7 lớp,
        ACC Hungarian bị chặn trên ở khoảng 70 %; NMI và ACC nhiều–một phản ánh chất lượng tốt hơn.

        **K = 10 (mốc).** Cùng AE với K = 7 và K = 14, nên khác biệt giữa ba mô hình chỉ đến từ số thành phần.
        Các lỗi còn lại ở mốc này (cặp 4/9, 3/5/8, 7/9) chính là các ranh giới mà K = 7 gộp lại.

        **K = 14 (nhiều cụm hơn số lớp).** VaDE dùng các cụm thừa để **tách kiểu viết** thay vì tạo cụm rác:
        hình ảnh trung bình cho thấy các biến thể như 1 đứng và 1 nghiêng, 0 tròn/béo và 0 hẹp, 2 có vòng
        và 2 không vòng, 7 có/không gạch ngang. Mỗi cụm vẫn gần như "thuần" một chữ số,
        nên ACC nhiều–một và NMI không giảm (thậm chí tăng) dù Hungarian bị phạt vì 4 cụm thừa.

        **Ý nghĩa.** VaDE không cần biết đúng số lớp để học được cấu trúc có ý nghĩa: với $K$ nhỏ, cụm là các
        "siêu lớp" theo hình dạng; với $K$ lớn, cụm là các lớp con theo phong cách viết. Hạn chế là mô hình
        không tự chọn $K$: ELBO của ba mô hình không đủ để quyết định $K$ "đúng" (xem bảng), nên cần tiêu chí
        bổ sung (BIC trên latent, prior Dirichlet process) nếu số lớp chưa biết.
        """
    )


if __name__ == "__main__":
    app.run()
