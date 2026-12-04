"""Helper W&B dùng chung cho mọi notebook (schema theo docs/mnist_protocol.md §4.1).

Chế độ chạy lấy từ tham số ``mode`` hoặc biến môi trường ``WANDB_MODE``
(``"online"`` | ``"offline"`` | ``"disabled"``); mặc định ``"online"``.
"""

from __future__ import annotations

import os
from pathlib import Path

import wandb

PROJECT = "csc14004-group4-vade"

REQUIRED_CONFIG_KEYS = (
    "experiment",
    "dataset",
    "mode",
    "model",
    "k_clusters",
    "latent_dim",
    "seed",
    "batch_size",
    "pretrain_epochs",
    "vade_epochs",
    "lr",
    "device",
)
REQUIRED_FINAL_KEYS = ("acc", "nmi", "ari", "final_elbo")


def init_wandb_run(
    config: dict,
    mode: str | None = None,
    project: str = PROJECT,
    entity: str | None = None,
    name: str | None = None,
    tags: list[str] | None = None,
    dir: str = ".",
):
    """Khởi tạo run W&B; báo lỗi nếu ``config`` thiếu khóa bắt buộc của schema nhóm."""
    missing = [k for k in REQUIRED_CONFIG_KEYS if k not in config]
    if missing:
        raise ValueError(f"config thiếu khóa bắt buộc: {missing}")
    mode = mode or os.environ.get("WANDB_MODE", "online")
    return wandb.init(
        project=project,
        entity=entity or os.environ.get("WANDB_ENTITY"),
        name=name,
        tags=tags,
        config=config,
        mode=mode,
        dir=dir,
        reinit=True,
    )


def log_epoch_metrics(run, epoch: int, **metrics: float) -> None:
    """Log một điểm của đường cong huấn luyện.

    Khóa chuẩn: ``elbo``, ``recon_loss``, ``kl_loss``, ``active_clusters`` và ``eval_acc``
    (``eval_acc`` chỉ để theo dõi kiểu Hình 2, không dùng chọn checkpoint).
    """
    run.log({"epoch": epoch, **metrics})


def log_final_metrics(run, metrics: dict) -> None:
    """Ghi metrics cuối vào summary. Baseline không có ELBO thì truyền ``final_elbo=None``."""
    missing = [k for k in REQUIRED_FINAL_KEYS if k not in metrics]
    if missing:
        raise ValueError(f"metrics cuối thiếu khóa: {missing}")
    run.summary.update({k: v for k, v in metrics.items() if v is not None})


def log_checkpoint_artifact(run, path: str | Path, name: str, metadata: dict | None = None):
    """Upload checkpoint ``.pt`` thành Artifact ``type="model"`` (bỏ qua khi run bị disabled)."""
    if run.disabled:
        return None
    artifact = wandb.Artifact(name, type="model", metadata=metadata or {})
    artifact.add_file(str(path))
    return run.log_artifact(artifact)


def download_checkpoint_artifact(ref: str, root: str = "checkpoints", run=None) -> Path:
    """Tải Artifact (``"entity/project/name:alias"`` hoặc ``"name:alias"`` khi có ``run``).

    Trả về đường dẫn file đầu tiên trong artifact. Có ``run`` thì lineage được ghi lại.
    """
    artifact = run.use_artifact(ref) if run is not None else wandb.Api().artifact(ref)
    out = Path(artifact.download(root=root))
    files = sorted(p for p in out.iterdir() if p.is_file())
    if not files:
        raise FileNotFoundError(f"artifact {ref} không có file")
    return files[0]
