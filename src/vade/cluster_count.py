"""Train VaDE on MNIST with several cluster counts from one shared autoencoder (Figure 6, #8).

Every K starts from the same pretrained AE (same seed, same data order), so the runs differ only
in the number of mixture components. Labels are used only after training, to score and to build
the label-by-cluster table stored next to the predictions.
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from vade.data import load_mnist, make_dataloader
from vade.metrics import clustering_accuracy, count_active_clusters, evaluate_clustering
from vade.model import Autoencoder
from vade.tracking import init_wandb_run, log_epoch_metrics, log_final_metrics
from vade.training import initialize_vade, optimize_vade, pretrain_autoencoder, save_checkpoint

TOP_PER_CLUSTER = 10


def cluster_summary(labels, predicted, confidence, n_clusters, n_classes=10, top=TOP_PER_CLUSTER):
    """Return the class-by-cluster count table and the most confident image indices per cluster.

    ``counts[c][d]`` is the number of images of true class ``d`` assigned to cluster ``c``.
    ``top_indices[c]`` lists up to ``top`` image indices of cluster ``c`` ordered by decreasing
    posterior probability of that cluster.
    """
    labels = np.asarray(labels)
    predicted = np.asarray(predicted)
    confidence = np.asarray(confidence)
    counts = np.zeros((n_clusters, n_classes), dtype=np.int64)
    np.add.at(counts, (predicted, labels), 1)
    top_indices = []
    for cluster in range(n_clusters):
        members = np.flatnonzero(predicted == cluster)
        order = members[np.argsort(-confidence[members], kind="stable")]
        top_indices.append(order[:top].tolist())
    return counts.tolist(), top_indices


def many_to_one_accuracy(labels, predicted):
    """Accuracy when every cluster is mapped to its majority class (valid for K != classes)."""
    labels = np.asarray(labels)
    predicted = np.asarray(predicted)
    correct = 0
    for cluster in np.unique(predicted):
        correct += np.bincount(labels[predicted == cluster]).max()
    return float(correct / len(labels))


def _pretrained_ae(images, config, path):
    """Load the shared AE when its configuration matches, otherwise pretrain and save it."""
    keys = ("dataset", "mode", "input_dim", "latent_dim", "seed", "pretrain_epochs", "pretrain_lr",
            "batch_size")
    if path.exists():
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if all(checkpoint["config"].get(k) == config[k] for k in keys):
            ae = Autoencoder(config["input_dim"], config["latent_dim"])
            ae.load_state_dict(checkpoint["model_state_dict"])
            print(f"Using pretrained AE: {path}", flush=True)
            return ae.to(config["device"]).eval(), None
    torch.manual_seed(config["seed"])
    batches = make_dataloader(images, config["batch_size"], seed=config["seed"])
    ae, losses = pretrain_autoencoder(batches, config)
    save_checkpoint(path, ae, {k: config[k] for k in keys}, None, config["git_commit"])
    return ae, losses


def run_k(ae, images, labels, config, out_dir, tracking_mode):
    """Initialize VaDE with ``config['n_clusters']`` components, train it and persist results."""
    k = config["n_clusters"]
    name = f"02_{config['mode']}_k{k}_seed{config['seed']}"
    result_path = out_dir / f"k{k}_seed{config['seed']}.json"
    run = init_wandb_run(config, mode=tracking_mode, name=name, tags=["cluster-count", config["mode"]])
    started = time.perf_counter()
    history = []
    try:
        def on_epoch(epoch, **metrics):
            history.append({"epoch": epoch, **metrics})
            log_epoch_metrics(run, epoch, **metrics)
            print(f"{name} epoch={epoch} ELBO={metrics['elbo']:.3f} "
                  f"active={metrics['active_clusters']}", flush=True)

        torch.manual_seed(config["seed"])
        model, _ = initialize_vade(ae, images, config)
        batches = make_dataloader(images, config["batch_size"], seed=config["seed"])
        model, summary = optimize_vade(model, images, batches, config, on_epoch=on_epoch)
        with torch.no_grad():
            gamma = torch.cat([model.cluster_proba(x.to(config["device"])).cpu()
                               for x in images.split(config["batch_size"])])
        predicted = gamma.argmax(1).numpy()
        confidence = gamma.max(1).values.numpy()
        counts, top_indices = cluster_summary(labels.numpy(), predicted, confidence, k)
        metrics = {
            **evaluate_clustering(labels, predicted),
            "acc_hungarian": clustering_accuracy(labels, predicted),
            "acc_many_to_one": float(many_to_one_accuracy(labels.numpy(), predicted)),
            "active_clusters": count_active_clusters(predicted),
            "final_elbo": summary["best_elbo"],
        }
        checkpoint = Path("checkpoints/cluster_count") / config["mode"] / f"mnist_vade_k{k}_seed{config['seed']}.pt"
        save_checkpoint(checkpoint, model, config, summary["best_elbo"], config["git_commit"])
        log_final_metrics(run, metrics)
        result = {
            "config": config,
            "metrics": metrics,
            "counts": counts,
            "top_indices": top_indices,
            "predictions": predicted.tolist(),
            "history": [{"epoch": 0, "elbo": summary["initial_elbo"],
                         "active_clusters": summary["initial_active_clusters"]}, *history],
            "seconds": round(time.perf_counter() - started, 1),
            "checkpoint": str(checkpoint),
            "wandb_run_id": run.id,
            "wandb_offline_dir": str(Path(run.dir).parent) if tracking_mode == "offline" else None,
            "wandb_url": run.url if tracking_mode == "online" else None,
        }
    finally:
        run.finish()
    temp = result_path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(result_path)
    print(f"{name}: {metrics} -> {result_path}", flush=True)
    return result


def main():
    """Train the requested cluster counts for one seed, reusing finished runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--ks", type=int, nargs="+", default=[7, 10, 14])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--threads", type=int)
    parser.add_argument("--wandb-mode", choices=("offline", "online", "disabled"), default="offline")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    config = json.loads(Path(f"configs/mnist_vade_{args.mode}.json").read_text(encoding="utf-8"))
    config.update(
        experiment="02_mnist_cluster_count",
        seed=args.seed,
        device=args.device or ("cuda" if torch.cuda.is_available() else "cpu"),
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    default_root = Path("results" if args.mode == "full" else "outputs")
    out_dir = (args.output_dir or default_root / "02_mnist_cluster_count") / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    images, labels = load_mnist(args.mode, seed=args.seed)
    ae_path = Path("checkpoints/cluster_count") / args.mode / f"mnist_ae_seed{args.seed}.pt"
    ae, _ = _pretrained_ae(images, config, ae_path)
    for k in args.ks:
        k_config = {**config, "n_clusters": k, "k_clusters": k, "tracking_mode": args.wandb_mode}
        result_path = out_dir / f"k{k}_seed{args.seed}.json"
        if result_path.exists():
            saved = json.loads(result_path.read_text(encoding="utf-8"))
            if {**saved["config"], "git_commit": None} == {**k_config, "git_commit": None}:
                print(f"Using completed result: {result_path}", flush=True)
                continue
        run_k(ae, images, labels, k_config, out_dir, args.wandb_mode)


if __name__ == "__main__":
    main()
