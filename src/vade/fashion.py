"""Fashion-MNIST experiment (#10): VaDE, AE+GMM and pixel GMM with K=10 under the MNIST protocol.

For each seed one ``fit_vade`` call yields both VaDE and AE+GMM (GMM on the embeddings of the
same pretrained AE that initialized VaDE), as in notebook 01. Pixel GMM is fitted separately.
Labels are only used after training to score and to build the class-by-cluster tables.
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from vade.baselines import run_gmm_baseline
from vade.data import load_fashion_mnist
from vade.metrics import count_active_clusters, evaluate_clustering
from vade.tracking import init_wandb_run, log_epoch_metrics, log_final_metrics
from vade.training import fit_vade, save_checkpoint

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
TOP_PER_CLUSTER = 10


def contingency(labels, predicted, n_clusters, n_classes=10):
    """Return ``counts[c][d]``: number of images of class ``d`` assigned to cluster ``c``."""
    counts = np.zeros((n_clusters, n_classes), dtype=np.int64)
    np.add.at(counts, (np.asarray(predicted), np.asarray(labels)), 1)
    return counts.tolist()


def top_indices(predicted, confidence, n_clusters, top=TOP_PER_CLUSTER):
    """Up to ``top`` image indices per cluster, most confident first."""
    predicted, confidence = np.asarray(predicted), np.asarray(confidence)
    out = []
    for cluster in range(n_clusters):
        members = np.flatnonzero(predicted == cluster)
        out.append(members[np.argsort(-confidence[members], kind="stable")][:top].tolist())
    return out


def _write(path, result):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _tracking_mode(result):
    """Tracking mode a saved result was produced with (offline runs keep their local directory)."""
    if result.get("wandb_offline_dir"):
        return "offline"
    return "online" if result.get("wandb_url") else "disabled"


def _reusable(path, config, mode):
    """Return the saved result at ``path`` if it was produced with ``config`` and tracking ``mode``.

    ``git_commit`` is ignored so that documentation-only commits do not force retraining.
    """
    if not path.exists():
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))
    same_config = {**saved["config"], "git_commit": None} == {**config, "git_commit": None}
    if same_config and _tracking_mode(saved) == mode:
        print(f"Using completed result: {path}", flush=True)
        return saved
    print(f"Ignoring {path}: config or tracking mode differs from this request", flush=True)
    return None


def _result(method, config, labels, predicted, confidence, started, run, mode, **extra):
    k = config["n_clusters"]
    metrics = {**evaluate_clustering(labels, predicted),
               "active_clusters": count_active_clusters(predicted),
               "final_elbo": extra.pop("final_elbo", None)}
    log_final_metrics(run, metrics)
    result = {
        "method": method,
        "config": config,
        "metrics": metrics,
        "counts": contingency(labels, predicted, k),
        "top_indices": top_indices(predicted, confidence, k),
        "seconds": round(time.perf_counter() - started, 1),
        "wandb_run_id": run.id,
        "wandb_offline_dir": str(Path(run.dir).parent) if mode == "offline" else None,
        "wandb_url": run.url if mode == "online" else None,
        **extra,
    }
    run.finish()
    return result


def run_pixel_gmm(images, labels, config, out_dir, mode):
    """GMM with diagonal covariances directly on the 784 pixels."""
    path = out_dir / f"gmm_seed{config['seed']}.json"
    cfg = {**config, "model": "gmm", "latent_dim": 784, "pretrain_epochs": 0, "vade_epochs": 0,
           "lr": 0.0, "gmm_n_init": config["gmm_pixel_n_init"]}
    saved = _reusable(path, cfg, mode)
    if saved is not None:
        return saved
    run = init_wandb_run(cfg, mode=mode, name=f"04_{cfg['mode']}_gmm_seed{cfg['seed']}",
                         tags=["fashion-mnist", cfg["mode"]])
    started = time.perf_counter()
    predicted, gmm = run_gmm_baseline(images, n_clusters=cfg["n_clusters"],
                                      n_init=cfg["gmm_n_init"], seed=cfg["seed"])
    confidence = gmm.predict_proba(images.numpy().astype(np.float64)).max(1)
    result = _result("GMM", cfg, labels, predicted, confidence, started, run, mode)
    _write(path, result)
    return result


def run_vade_and_ae(images, labels, config, out_dir, mode):
    """Train on images with config, scoring only the final predictions with labels.

    mode controls W&B. Write JSON under out_dir and return [AE+GMM, VaDE]
    records, reusing both together when the cached settings match."""
    seed = config["seed"]
    paths = [out_dir / f"{m}_seed{seed}.json" for m in ("ae_gmm", "vade")]
    tags = ["fashion-mnist", config["mode"]]
    cfg = {**config, "model": "vade"}
    ae_cfg = {**config, "model": "ae_gmm", "vade_epochs": 0, "lr": config["pretrain_lr"],
              "ae_from": f"04_{cfg['mode']}_vade_seed{seed}"}
    # Both results come from one AE, so they are reused only together.
    saved = [_reusable(paths[0], ae_cfg, mode), _reusable(paths[1], cfg, mode)]
    if all(r is not None for r in saved):
        return saved
    run = init_wandb_run(cfg, mode=mode, name=f"04_{cfg['mode']}_vade_seed{seed}", tags=tags)
    started = time.perf_counter()
    history = []

    def on_epoch(epoch, **metrics):
        history.append({"epoch": epoch, **metrics})
        log_epoch_metrics(run, epoch, **metrics)
        print(f"04 vade seed={seed} epoch={epoch} ELBO={metrics['elbo']:.3f} "
              f"active={metrics['active_clusters']}", flush=True)

    model, ae, summary = fit_vade(images, cfg, on_epoch=on_epoch)
    ckpt_dir = Path("checkpoints/fashion") / cfg["mode"]
    save_checkpoint(ckpt_dir / f"fashion_mnist_vade_k{cfg['n_clusters']}_seed{seed}.pt", model, cfg,
                    summary["best_elbo"], cfg["git_commit"])
    save_checkpoint(ckpt_dir / f"fashion_mnist_ae_seed{seed}.pt", ae, cfg, None, cfg["git_commit"])
    batches = images.split(cfg["batch_size"])
    with torch.no_grad():
        gamma = torch.cat([model.cluster_proba(x.to(cfg["device"])).cpu() for x in batches])
        embeddings = torch.cat([ae.encode(x.to(cfg["device"])).cpu() for x in batches])
    vade = _result("VaDE", cfg, labels, gamma.argmax(1).numpy(), gamma.max(1).values.numpy(),
                   started, run, mode, final_elbo=summary["best_elbo"],
                   history=[{"epoch": 0, "elbo": summary["initial_elbo"],
                             "active_clusters": summary["initial_active_clusters"]}, *history],
                   pretrain_losses=summary["pretrain_losses"])

    ae_run = init_wandb_run(ae_cfg, mode=mode, name=f"04_{cfg['mode']}_ae_gmm_seed{seed}", tags=tags)
    started = time.perf_counter()
    predicted, gmm = run_gmm_baseline(embeddings, n_clusters=cfg["n_clusters"],
                                      n_init=cfg["gmm_n_init"], seed=seed)
    confidence = gmm.predict_proba(embeddings.numpy().astype(np.float64)).max(1)
    ae_gmm = _result("AE+GMM", ae_cfg, labels, predicted, confidence, started, ae_run, mode)
    _write(paths[0], ae_gmm)
    _write(paths[1], vade)
    return [ae_gmm, vade]


def main():
    """Run the three methods for the requested seeds, skipping finished results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--methods", nargs="+", choices=("gmm", "vade"), default=["gmm", "vade"])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--threads", type=int)
    parser.add_argument("--wandb-mode", choices=("offline", "online", "disabled"), default="offline")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    config = json.loads(Path(f"configs/fashion_mnist_vade_{args.mode}.json").read_text(encoding="utf-8"))
    config.update(
        experiment="04_fashion_mnist",
        k_clusters=config["n_clusters"],
        device=args.device or ("cuda" if torch.cuda.is_available() else "cpu"),
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    root = args.output_dir or Path("results" if args.mode == "full" else "outputs") / "04_fashion_mnist"
    out_dir = root / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        images, labels = load_fashion_mnist(args.mode, seed=seed)
        cfg = {**config, "seed": seed}
        if "gmm" in args.methods:
            r = run_pixel_gmm(images, labels, cfg, out_dir, args.wandb_mode)
            print(f"GMM seed={seed}: {r['metrics']}", flush=True)
        if "vade" in args.methods:
            for r in run_vade_and_ae(images, labels, cfg, out_dir, args.wandb_mode):
                print(f"{r['method']} seed={seed}: {r['metrics']}", flush=True)


if __name__ == "__main__":
    main()
