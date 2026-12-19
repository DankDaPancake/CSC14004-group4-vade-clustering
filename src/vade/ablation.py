"""Run a paired MNIST ablation of the initial VaDE cluster means."""

import argparse
import copy
import hashlib
import json
import subprocess
import time
from pathlib import Path

import torch

from vade.data import load_mnist, make_dataloader
from vade.metrics import count_active_clusters, evaluate_clustering
from vade.model import Autoencoder
from vade.tracking import init_wandb_run, log_epoch_metrics, log_final_metrics
from vade.training import (
    initialize_vade,
    optimize_vade,
    pretrain_autoencoder,
    save_checkpoint,
)


def initialize_pair(ae, images, config):
    """Build two models from one fitted ae and the same image tensor.

    config specifies the VaDE dimensions, seed and number of components. Return
    the GMM arm, the arm with replaced means, and the selected image indices."""
    gmm_model, embeddings = initialize_vade(ae, images, config)
    random_model = copy.deepcopy(gmm_model)
    generator = torch.Generator().manual_seed(config["seed"])
    indices = torch.randperm(len(embeddings), generator=generator)[:config["n_clusters"]]
    with torch.no_grad():
        random_model.cluster_means.copy_(embeddings[indices])
    for name, parameter in gmm_model.state_dict().items():
        if name != "cluster_means" and not torch.equal(parameter, random_model.state_dict()[name]):
            raise RuntimeError(f"Unexpected difference in paired initialization: {name}")
    return gmm_model, random_model, indices.tolist()


def _load_ae(images, config, path):
    if config["mode"] == "smoke":
        batches = make_dataloader(images, config["batch_size"], seed=config["seed"])
        model, _ = pretrain_autoencoder(batches, config)
        return model, {"pretrained_in_pair": True}
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    expected = ("dataset", "mode", "input_dim", "latent_dim", "seed", "pretrain_epochs", "pretrain_lr")
    if any(checkpoint["config"].get(key) != config[key] for key in expected):
        raise ValueError(f"AE checkpoint configuration mismatch: {path}")
    model = Autoencoder(config["input_dim"], config["latent_dim"])
    model.load_state_dict(checkpoint["model_state_dict"])
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return model.to(config["device"]).eval(), {
        "file": str(path),
        "sha256": digest.hexdigest(),
        "git_commit": checkpoint["git_commit"],
    }


def _state_hash(model):
    digest = hashlib.sha256()
    for parameter in model.state_dict().values():
        digest.update(parameter.cpu().numpy().tobytes())
    return digest.hexdigest()


def _run_arm(model, images, labels, config, checkpoint, tracking_mode):
    arm = config["initialization"]
    name = f"03_{config['mode']}_{arm}_seed{config['seed']}"
    history = []
    run = init_wandb_run(config, mode=tracking_mode, name=name, tags=["gmm-init-ablation"])
    started = time.perf_counter()
    try:
        def on_epoch(epoch, **metrics):
            history.append({"epoch": epoch, **metrics})
            log_epoch_metrics(run, epoch, **metrics)
            print(f"{name} epoch={epoch} ELBO={metrics['elbo']:.4f}", flush=True)

        torch.manual_seed(config["seed"])
        batches = make_dataloader(images, config["batch_size"], seed=config["seed"])
        model, summary = optimize_vade(model, images, batches, config, on_epoch=on_epoch)
        predicted = torch.cat(
            [model.predict(x.to(config["device"])).cpu() for x in images.split(config["batch_size"])]
        )
        metrics = {
            **evaluate_clustering(labels, predicted),
            "active_clusters": count_active_clusters(predicted),
            "final_elbo": summary["best_elbo"],
        }
        save_checkpoint(checkpoint, model, config, summary["best_elbo"], config["git_commit"])
        log_final_metrics(run, metrics)
        return {
            "config": config,
            "metrics": metrics,
            "history": [
                {
                    "epoch": 0,
                    "elbo": summary["initial_elbo"],
                    "active_clusters": summary["initial_active_clusters"],
                },
                *history,
            ],
            "seconds": time.perf_counter() - started,
            "checkpoint": str(checkpoint),
            "wandb_run_id": run.id,
            "wandb_offline_dir": str(Path(run.dir).parent) if tracking_mode == "offline" else None,
            "wandb_url": run.url if tracking_mode == "online" else None,
        }
    finally:
        run.finish()


def run_pair(config, ae_dir, output_dir, tracking_mode):
    """Run both arms for the dataset, mode and seed in config.

    Load full checkpoints from ae_dir, save each JSON under output_dir and use
    tracking_mode for W&B. Results are written to disk, with no return value."""
    seed = config["seed"]
    images, labels = load_mnist(config["mode"], seed=seed)
    torch.manual_seed(seed)
    ae, provenance = _load_ae(images, config, ae_dir / f"mnist_ae_seed{seed}.pt")
    gmm, random, indices = initialize_pair(ae, images, config)
    pair_id = _state_hash(gmm)
    mode_dir = output_dir / config["mode"]
    mode_dir.mkdir(parents=True, exist_ok=True)
    for arm, model in (("gmm", gmm), ("random", random)):
        name = f"{arm}_seed{seed}"
        result_path = mode_dir / f"{name}.json"
        checkpoint = Path("checkpoints/ablation") / config["mode"] / f"{name}.pt"
        arm_config = {
            **config,
            "ae_checkpoint": provenance,
            "pair_id": pair_id,
            "initialization": arm,
            "random_embedding_indices": indices if arm == "random" else [],
            "tracking_mode": tracking_mode,
        }
        if result_path.exists() and checkpoint.exists():
            saved = json.loads(result_path.read_text(encoding="utf-8"))
            if saved["config"] == arm_config:
                print(f"Using completed result: {result_path}", flush=True)
                continue
        result = _run_arm(model, images, labels, arm_config, checkpoint, tracking_mode)
        temp = result_path.with_suffix(".tmp")
        temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(result_path)
        print(f"{name}: {result['metrics']} · {result_path}", flush=True)


def main():
    """Run a configured ablation for one or more seeds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--ae-dir", type=Path, default=Path("checkpoints/full"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/03_gmm_init_ablation"))
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--wandb-mode", choices=("offline", "online", "disabled"), default="offline")
    args = parser.parse_args()
    path = args.config or Path(f"configs/mnist_vade_{args.mode}.json")
    config = json.loads(path.read_text(encoding="utf-8"))
    if (config["dataset"], config["mode"]) != ("mnist", args.mode):
        parser.error("Config must match the requested MNIST mode")
    config.update(
        experiment="03_gmm_init_ablation",
        k_clusters=config["n_clusters"],
        device=args.device or ("cuda" if torch.cuda.is_available() else "cpu"),
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    for seed in args.seeds:
        run_pair({**config, "seed": seed}, args.ae_dir, args.output_dir, args.wandb_mode)


if __name__ == "__main__":
    main()
