"""Sync offline W&B runs referenced by result JSON files and record their public URLs.

Usage (from the repo root, after ``wandb login``)::

    WANDB_BASE_URL=https://api.forge.coreweave.com \
    uv run --no-sync python scripts/sync_wandb_results.py results/02_mnist_cluster_count/full

Every ``*.json`` in the given directories that has ``wandb_offline_dir`` but no ``wandb_url`` is
synced to the team project, then ``wandb_url`` is written back (other fields are untouched).
"""

import json
import subprocess
import sys
from pathlib import Path

ENTITY = "tmtien2418-i-h-c-qu-c-gia-tp-hcm"
PROJECT = "csc14004-group4-vade"
BASE = f"https://forge.coreweave.com/wandb/{ENTITY}/{PROJECT}/runs"


def main(directories):
    for directory in directories:
        for path in sorted(Path(directory).glob("*.json")):
            result = json.loads(path.read_text(encoding="utf-8"))
            offline = result.get("wandb_offline_dir")
            if result.get("wandb_url") or not offline:
                continue
            if not Path(offline).is_dir():
                print(f"skip {path}: missing {offline}")
                continue
            subprocess.run([sys.executable, "-m", "wandb", "sync", "--entity", ENTITY, "--project", PROJECT,
                            offline], check=True)
            result["wandb_url"] = f"{BASE}/{result['wandb_run_id']}"
            compact = path.read_text(encoding="utf-8").lstrip().startswith("{") and "\n  " not in path.read_text(
                encoding="utf-8")
            text = json.dumps(result, separators=(",", ":")) if compact else json.dumps(result, indent=2)
            path.write_text(text + "\n", encoding="utf-8")
            print(f"{path.name}: {result['wandb_url']}")


if __name__ == "__main__":
    main(sys.argv[1:])
