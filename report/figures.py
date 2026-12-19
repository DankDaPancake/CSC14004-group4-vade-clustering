"""Rebuild the report plots from the published JSON files and the two original datasets."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vade.data import load_fashion_mnist, load_mnist
from vade.metrics import evaluate_clustering

OUT = Path("report/figures")
SEEDS = (42, 123, 2026)
BLUE, ORANGE, GREEN = "#145588", "#b33e13", "#06736b"
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#8293a5"})


def read(number, stem):
    """Read a single full result by notebook number and file stem."""
    path = next(Path("results").glob(f"{number:02d}_*/full/{stem}.json"))
    return json.loads(path.read_text(encoding="utf8"))


def save(fig, name):
    """Write a vector plot, with embedded rasters for dataset samples only."""
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04,
                metadata={"CreationDate": None})
    plt.close(fig)


def profiles(number, stems, names, loader, filename):
    """Align representative images and per-cluster label frequencies for each model."""
    data, labels = loader("full")
    images = data.numpy().reshape(-1, 28, 28)
    rows = [read(number, stem) for stem in stems]
    heights = [len(r["counts"]) for r in rows]
    fig, axes = plt.subplots(len(rows), 2, squeeze=False, figsize=(6.9, sum(heights) * .245 + .52*len(rows)),
                             gridspec_kw={"height_ratios": heights, "wspace": .14, "hspace": .31})
    for (left, right), r, name, k in zip(axes, rows, names, heights, strict=True):
        counts = np.asarray(r["counts"])
        assert counts.sum() == len(labels) and counts.shape == (k, 10)
        if "predictions" in r:
            truth = labels.numpy()
            pred = np.asarray(r["predictions"])
            rebuilt = np.zeros_like(counts)
            np.add.at(rebuilt, (pred, truth), 1)
            np.testing.assert_array_equal(counts, rebuilt)
            assert np.all(pred[np.array(r["top_indices"])] == np.arange(k)[:, None])
        else:
            pred, truth = np.indices(counts.shape)
            pred, truth = [np.repeat(a.ravel(), counts.ravel()) for a in (pred, truth)]

        for key, value in evaluate_clustering(truth, pred).items():
            np.testing.assert_allclose(value, r["metrics"][key], atol=1e-9)
        patches = images[np.asarray(r["top_indices"])]
        grid = np.pad(patches, ((0, 0), (0, 0), (1, 1), (1, 1)), constant_values=1)
        grid = grid.transpose(0, 2, 1, 3).reshape(k * 30, 300)
        left.imshow(grid, cmap="gray", interpolation="none", aspect="auto")
        left.set_yticks(14.5 + 30*np.arange(k), [f"C{i}" for i in range(k)])
        left.set_xticks([])
        left.set_title(name, loc="left", weight="bold", color=BLUE, fontsize=9)
        proportions = counts / counts.sum(1, keepdims=True)
        right.imshow(proportions, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        right.set_yticks(np.arange(k), [f"C{i}" for i in range(k)])
        right.set_xticks(np.arange(10))
        right.xaxis.tick_top()
        for i, j in zip(*np.where(proportions >= .05), strict=True):
            p = proportions[i, j]
            right.text(j, i, f"{100*p:.0f}", ha="center", va="center",
                       color="white" if p >= .55 else "#0b2948", fontsize=7)
        for ax in (left, right):
            ax.tick_params(length=0, labelsize=7)
            for spine in ax.spines.values():
                spine.set_visible(False)
    save(fig, filename)


def paired():
    """Plot seed-matched ACC changes on each dataset, using equal y scales."""
    fig, axes = plt.subplots(1, 2, figsize=(6.65, 2.45), sharey=True)
    for ax, number, title in zip(axes, [1, 4], ["MNIST", "Fashion-MNIST"], strict=True):
        ax.set_title(title, loc="left", weight="bold", fontsize=9)
        ax.set_xticks([0, 1], ["AE+GMM", "VaDE"])
        ax.set(xlim=(-.15, 1.15), ylim=(45, 90))
        ax.grid(axis="y", alpha=.25)
        for s, c, marker in zip(SEEDS, [BLUE, GREEN, ORANGE], ["o", "s", "^"], strict=True):
            records = [read(number, f"{model}_seed{s}") for model in ("ae_gmm", "vade")]
            values = [100*r.get("metrics", r)["acc"] for r in records]
            ax.plot([0, 1], values, marker=marker, label=str(s), color=c, lw=1.5, ms=5)
    axes[0].set_ylabel("ACC Hungarian (%)")
    axes[1].legend(title="Seed", ncols=3, loc="upper center", frameon=False, fontsize=7)
    save(fig, "paired")


def traces():
    """Draw per-seed optimization traces, omitting pre-training epoch zero."""
    fig, axes = plt.subplots(1, 3, figsize=(6.85, 1.95), sharey=True)
    for ax, seed in zip(axes, SEEDS, strict=True):
        for arm, name, color, ls in [("gmm", "GMM", BLUE, "-"), ("random", "Ngẫu nhiên", ORANGE, "--")]:
            history = read(3, f"{arm}_seed{seed}")["history"][1:]
            ax.plot([h["epoch"] for h in history], [h["elbo"] for h in history],
                    color=color, label=name, lw=1.05, ls=ls)
        ax.grid(alpha=.22)
        ax.set(xlabel="Epoch", xticks=[1, 25, 50, 75, 100], ylim=(-101.5, -90))
        ax.set_title(f"Seed {seed}", fontsize=9, weight="bold", loc="left")
    axes[0].set_ylabel("ELBO (nat/ảnh)")
    axes[-1].legend(loc="lower right", frameon=False, fontsize=7)
    save(fig, "traces")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    profiles(2, ["k7_seed2026", "baseline_k10_seed2026", "k14_seed2026"],
             ["K = 7", "K = 10 · mốc từ thực nghiệm 01", "K = 14"], load_mnist, "digits")
    profiles(4, ["vade_seed42"], ["Fashion-MNIST · VaDE · seed 42"], load_fashion_mnist, "fashion")
    paired()
    traces()
