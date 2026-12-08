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

    return Path, json, mean, mo, os, plt, stdev


@app.cell
def _(mo):
    mo.md(
        r"""
        # 03 — Ablation khởi tạo tâm cụm

        So sánh tâm do GMM fit với tâm lấy ngẫu nhiên từ embedding MNIST.
        Trong từng cặp, cả hai nhánh dùng cùng checkpoint AE, trọng số hỗn hợp,
        phương sai ban đầu, seed và lịch huấn luyện. Trọng số và phương sai được
        cập nhật bằng ELBO sau khi khởi tạo. Nhãn thật chỉ dùng khi tính độ đo.

        Đặt `VADE_ABLATION_MODE=smoke` để xem cặp chạy thử. Mặc định là `full`.
        Lệnh tạo kết quả nằm trong `docs/gmm_init_ablation.md`.
        """
    )


@app.cell
def _(Path, json, mo, os):
    mode = os.environ.get("VADE_ABLATION_MODE", "full")
    if mode not in ("smoke", "full"):
        raise ValueError("VADE_ABLATION_MODE must be smoke or full")
    root = os.environ.get("VADE_ABLATION_RESULTS_DIR")
    published = Path("results/03_gmm_init_ablation")
    result_dir = (
        Path(root) if root else
        published if (published / mode).is_dir() else Path("outputs/03_gmm_init_ablation")
    ) / mode
    seeds = (42,) if mode == "smoke" else (42, 123, 2026)
    arms = ("gmm", "random")
    pairs = {}
    missing = []
    for _seed in seeds:
        _paths = [result_dir / f"{_arm}_seed{_seed}.json" for _arm in arms]
        if not all(_path.is_file() for _path in _paths):
            missing.extend(_path.name for _path in _paths if not _path.is_file())
            continue
        _runs = [json.loads(_path.read_text(encoding="utf-8")) for _path in _paths]
        _configs = [_run["config"] for _run in _runs]
        for _config, _arm in zip(_configs, arms, strict=True):
            if (_config["mode"], _config["seed"], _config["initialization"]) != (mode, _seed, _arm):
                raise ValueError(f"Unexpected configuration for seed {_seed}, arm {_arm}")
        _common = [
            {k: v for k, v in _config.items() if k not in ("initialization", "random_embedding_indices")}
            for _config in _configs
        ]
        if _common[0] != _common[1]:
            raise ValueError(f"Results for seed {_seed} do not share a starting configuration")
        pairs[_seed] = dict(zip(arms, _runs, strict=True))
    mo.md(
        f"**Chế độ {mode}.** Đã có {len(pairs)}/{len(seeds)} cặp tại `{result_dir}`."
        + (f" Còn thiếu: {', '.join(missing)}." if missing else "")
    )
    return arms, pairs


@app.cell
def _(arms, mean, mo, pairs, stdev):
    rows = [
        {
            "Seed": _seed,
            "Khởi tạo": _arm,
            "ACC (%)": round(100 * _run["metrics"]["acc"], 2),
            "NMI": round(_run["metrics"]["nmi"], 4),
            "ARI": round(_run["metrics"]["ari"], 4),
            "ELBO tốt nhất": round(_run["metrics"]["final_elbo"], 2),
            "Cụm có mẫu": _run["metrics"]["active_clusters"],
            "W&B": _run["wandb_url"] or f"Chờ sync · {_run['wandb_run_id']}",
        }
        for _seed, _pair in pairs.items()
        for _arm, _run in _pair.items()
    ]
    mo.stop(not rows)
    summary = []
    _metrics = {
        "ACC (%)": ("acc", 100),
        "NMI": ("nmi", 1),
        "ARI": ("ari", 1),
        "ELBO tốt nhất": ("final_elbo", 1),
        "Cụm có mẫu": ("active_clusters", 1),
    }
    for _arm in arms:
        _row = {"Khởi tạo": _arm}
        for _metric, (_key, _scale) in _metrics.items():
            _vals = [_pair[_arm]["metrics"][_key] * _scale for _pair in pairs.values()]
            _sd = f" ± {stdev(_vals):.4f}" if len(_vals) > 1 else ""
            _row[_metric] = f"{mean(_vals):.4f}{_sd}"
        summary.append(_row)
    _links = [
        f"[{_arm} · seed {_seed}]({_run['wandb_url']})"
        for _seed, _pair in pairs.items()
        for _arm, _run in _pair.items()
        if _run["wandb_url"]
    ]
    deltas = [
        {
            "Seed": _seed,
            "ACC GMM − ngẫu nhiên (điểm %)": round(
                100 * (_pair["gmm"]["metrics"]["acc"] - _pair["random"]["metrics"]["acc"]), 2
            ),
        }
        for _seed, _pair in pairs.items()
    ]
    mo.vstack(
        [
            mo.md("## Kết quả theo seed"),
            mo.ui.table(rows),
            mo.md("W&B · " + " · ".join(_links)) if _links else mo.md("Chưa có link W&B."),
            mo.md("## Trung bình và độ lệch chuẩn mẫu"),
            mo.ui.table(summary),
            mo.md("## Chênh lệch theo cặp"),
            mo.ui.table(deltas),
        ]
    )
    return (deltas,)


@app.cell
def _(mo, pairs, plt):
    mo.stop(not pairs)
    fig, axes = plt.subplots(len(pairs), 2, squeeze=False, figsize=(10, 3 * len(pairs)))
    for _idx, (_seed, _pair) in enumerate(pairs.items()):
        for _arm, _run in _pair.items():
            _history = _run["history"]
            _epochs = [_entry["epoch"] for _entry in _history]
            axes[_idx, 0].plot(_epochs, [_entry["elbo"] for _entry in _history], label=_arm)
            axes[_idx, 1].plot(
                _epochs, [_entry["active_clusters"] for _entry in _history], label=_arm
            )
        for _axis, _metric in zip(axes[_idx], ("ELBO", "Cụm có mẫu"), strict=True):
            _axis.set(title=f"Seed {_seed} · {_metric}", xlabel="Epoch", ylabel=_metric)
            _axis.legend()
    fig.tight_layout()
    fig  # noqa: B018


@app.cell
def _(deltas, mean, mo):
    _key = "ACC GMM − ngẫu nhiên (điểm %)"
    _values = [row[_key] for row in deltas]
    _wins = sum(value > 0 for value in _values)
    mo.md(
        f"GMM có ACC cao hơn trong **{_wins}/{len(_values)}** cặp hiện có. "
        f"Chênh lệch trung bình là **{mean(_values):+.2f} điểm phần trăm**. "
        "Dùng ELBO và số cụm có mẫu để đối chiếu quá trình hội tụ theo từng seed."
    )


if __name__ == "__main__":
    app.run()
