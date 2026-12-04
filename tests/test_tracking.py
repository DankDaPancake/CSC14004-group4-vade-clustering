import pytest

from vade.tracking import (
    REQUIRED_CONFIG_KEYS,
    init_wandb_run,
    log_checkpoint_artifact,
    log_epoch_metrics,
    log_final_metrics,
)

CONFIG = {k: 0 for k in REQUIRED_CONFIG_KEYS}


def test_init_rejects_incomplete_config():
    with pytest.raises(ValueError, match="experiment"):
        init_wandb_run({"dataset": "mnist"}, mode="disabled")


def test_disabled_run_end_to_end(tmp_path):
    run = init_wandb_run(CONFIG, mode="disabled", dir=str(tmp_path))
    log_epoch_metrics(run, 1, elbo=-100.0, recon_loss=90.0, kl_loss=10.0, active_clusters=10)
    log_final_metrics(run, {"acc": 0.9, "nmi": 0.8, "ari": 0.7, "final_elbo": None})
    with pytest.raises(ValueError, match="final_elbo"):
        log_final_metrics(run, {"acc": 0.9, "nmi": 0.8, "ari": 0.7})
    ckpt = tmp_path / "x.pt"
    ckpt.write_bytes(b"0")
    assert log_checkpoint_artifact(run, ckpt, "mnist_vade_k10_seed42") is None
    run.finish()
