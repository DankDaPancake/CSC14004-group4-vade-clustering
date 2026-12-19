"""Pretrain, initialize, train and reload VaDE without training on labels."""

import argparse
import copy
import json
import subprocess
from pathlib import Path

import torch
from sklearn.mixture import GaussianMixture
from torch.nn import functional as F

from vade.data import load_fashion_mnist, load_mnist, make_dataloader
from vade.metrics import count_active_clusters, evaluate_clustering
from vade.model import Autoencoder, VaDE
from vade.tracking import (
    init_wandb_run,
    log_checkpoint_artifact,
    log_epoch_metrics,
    log_final_metrics,
)


def save_checkpoint(path, model, config, best_elbo, git_commit):
    """Save model weights and the agreed configuration/provenance fields to path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "best_elbo": best_elbo,
            "git_commit": git_commit,
        },
        path,
    )


def load_vade_checkpoint(path, device="cpu"):
    """Rebuild VaDE from a local checkpoint on the requested device."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = checkpoint["config"]
    model = VaDE(config["input_dim"], config["latent_dim"], config["n_clusters"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


def _train_epoch(model, batches, optimizer, device, loss_fn):
    totals = {}
    count = 0
    for (x,) in batches:
        x = x.to(device)
        optimizer.zero_grad(set_to_none=True)
        losses = loss_fn(x)
        if not torch.stack(list(losses.values())).isfinite().all():
            raise FloatingPointError("Non-finite training loss")
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
        optimizer.step()
        for name, value in losses.items():
            totals[name] = totals.get(name, 0.0) + value.item() * len(x)
        count += len(x)
    return {name: total / count for name, total in totals.items()}


@torch.no_grad()
def _evaluate(model, images, batch_size, seed):
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    total_loss = 0.0
    predictions = []
    for batch in images.split(batch_size):
        batch = batch.to(device)
        total_loss += model.loss(batch, generator)["loss"].item() * len(batch)
        gamma = model.cluster_proba(batch)
        torch.testing.assert_close(gamma.sum(1), torch.ones_like(gamma[:, 0]), atol=1e-5, rtol=0)
        predictions.append(gamma.argmax(dim=1).cpu())
    return -total_loss / len(images), torch.cat(predictions)


def pretrain_autoencoder(batches, config):
    """Train the shared autoencoder on image-only batches.

    config supplies dimensions, device, pretrain_lr and pretrain_epochs.
    Return the fitted AE in evaluation mode and one mean BCE value per epoch."""
    device = config["device"]
    ae = Autoencoder(config["input_dim"], config["latent_dim"]).to(device)
    optimizer = torch.optim.Adam(ae.parameters(), lr=config["pretrain_lr"])

    def reconstruction_loss(x):
        return {"loss": F.binary_cross_entropy_with_logits(ae(x), x, reduction="sum") / len(x)}

    pretrain_losses = []
    for _ in range(config["pretrain_epochs"]):
        pretrain_losses.append(_train_epoch(ae, batches, optimizer, device, reconstruction_loss)["loss"])
    return ae.eval(), pretrain_losses


def initialize_vade(ae, images, config):
    """Copy the fitted ae into a VaDE network and fit a diagonal mixture.

    images is an N × D tensor. config sets K, seed, GMM restarts and network sizes.
    Return the initialized model and the N × J CPU embedding tensor."""
    if not 0 < config["n_clusters"] <= len(images):
        raise ValueError("n_clusters must be between 1 and the number of images")
    device = config["device"]
    dims = (config["input_dim"], config["latent_dim"])
    model = VaDE(*dims, n_clusters=config["n_clusters"]).to(device)
    model.encoder.load_state_dict(ae.encoder.state_dict())
    model.mean.load_state_dict(ae.mean.state_dict())
    model.decoder.load_state_dict(ae.decoder.state_dict())
    with torch.no_grad():
        embeddings = torch.cat(
            [ae.encode(x.to(device)).cpu() for x in images.split(config["batch_size"])]
        )
        gmm = GaussianMixture(
            n_components=config["n_clusters"],
            covariance_type="diag",
            n_init=config["gmm_n_init"],
            random_state=config["seed"],
        ).fit(embeddings.numpy())
        model.cluster_logits.copy_(torch.as_tensor(gmm.weights_).log())
        model.cluster_means.copy_(torch.as_tensor(gmm.means_))
        model.cluster_logvars.copy_(torch.as_tensor(gmm.covariances_).log())
    return model, embeddings


def optimize_vade(model, images, batches, config, *, on_epoch=None):
    """Optimize model on shuffled batches and score each epoch on unshuffled images.

    config sets the Adam rate, seed, batch size and epochs. Optional on_epoch
    receives the epoch and named metrics. Return the best model and ELBO summary."""
    if config["vade_epochs"] < 1:
        raise ValueError("VaDE training requires at least one epoch")
    device = config["device"]
    batch_size = config["batch_size"]
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.9)
    initial_elbo, initial_labels = _evaluate(model, images, batch_size, config["seed"])
    best_elbo = float("-inf")
    best_state = None
    for epoch in range(1, config["vade_epochs"] + 1):
        metrics = _train_epoch(model, batches, optimizer, device, model.loss)
        scheduler.step()
        elbo, labels = _evaluate(model, images, batch_size, config["seed"])
        if elbo > best_elbo:
            best_elbo = elbo
            best_state = copy.deepcopy(model.state_dict())
        if on_epoch is not None:
            on_epoch(
                epoch,
                elbo=elbo,
                recon_loss=metrics["recon_loss"],
                kl_loss=metrics["kl_loss"],
                active_clusters=count_active_clusters(labels),
            )
    model.load_state_dict(best_state)
    return model.eval(), {
        "initial_elbo": initial_elbo,
        "initial_active_clusters": count_active_clusters(initial_labels),
        "best_elbo": best_elbo,
    }


def fit_vade(images, config, *, on_epoch=None):
    """Fit VaDE to normalized N × D images without labels.

    config is the dataset JSON plus device. on_epoch receives diagnostics from
    each VaDE epoch. Return the highest-ELBO model, pretrained AE and loss summary."""
    if not 0 < config["n_clusters"] <= len(images):
        raise ValueError("n_clusters must be between 1 and the number of images")
    if min(config["pretrain_epochs"], config["vade_epochs"]) < 1:
        raise ValueError("Both training stages require at least one epoch")
    torch.manual_seed(config["seed"])
    batches = make_dataloader(images, config["batch_size"], seed=config["seed"])
    ae, pretrain_losses = pretrain_autoencoder(batches, config)
    model, _ = initialize_vade(ae, images, config)
    model, summary = optimize_vade(model, images, batches, config, on_epoch=on_epoch)
    return model, ae, {"pretrain_losses": pretrain_losses, **summary}


def main():
    """Train a configured run, score it, and verify the persisted model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    config["device"] = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    loader = {"mnist": load_mnist, "fashion_mnist": load_fashion_mnist}[config["dataset"]]
    images, labels = loader(config["mode"], seed=config["seed"])
    run = init_wandb_run({**config, "k_clusters": config["n_clusters"]}, mode=args.wandb_mode)
    try:
        def report(epoch, **metrics):
            log_epoch_metrics(run, epoch, **metrics)
            print(f"epoch={epoch} {metrics}", flush=True)

        model, ae, summary = fit_vade(images, config, on_epoch=report)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        directory = Path("checkpoints") / config["mode"]
        prefix = config["dataset"]
        suffix = f"seed{config['seed']}"
        path = directory / f"{prefix}_vade_k{config['n_clusters']}_{suffix}.pt"
        ae_path = directory / f"{prefix}_ae_{suffix}.pt"
        save_checkpoint(path, model, config, summary["best_elbo"], commit)
        save_checkpoint(ae_path, ae, config, None, commit)
        loaded = load_vade_checkpoint(path, config["device"])
        batches = images.split(config["batch_size"])
        expected = torch.cat([model.predict(x.to(config["device"])).cpu() for x in batches])
        actual = torch.cat([loaded.predict(x.to(config["device"])).cpu() for x in batches])
        if not torch.equal(expected, actual):
            raise RuntimeError("Checkpoint reload changed cluster labels")
        metrics = evaluate_clustering(labels, actual)
        log_final_metrics(run, {**metrics, "final_elbo": summary["best_elbo"]})
        log_checkpoint_artifact(run, path, path.stem)
        log_checkpoint_artifact(run, ae_path, ae_path.stem)
        print(json.dumps({**summary, **metrics, "checkpoint": str(path), "reload_match": True}))
    finally:
        run.finish()


if __name__ == "__main__":
    main()
