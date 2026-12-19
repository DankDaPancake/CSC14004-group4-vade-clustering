"""Independent inference check only. Never load these weights into a group training run.

Run after notebook 01 has fetched MNIST. h5py reads the authors' HDF5 file only.
"""

import hashlib
from pathlib import Path
from urllib.request import urlopen

import h5py
import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment

REV = "eca52b4b57e32a68f578de7a54eda5d39907b0fe"
BASE = f"https://raw.githubusercontent.com/slim1017/VaDE/{REV}/trained_model_weights/"
FILES = {
    "mnist_weights_nn.h5": "7ad4e8463fec2e6cd1506de8c5676d1b378704b8c79039bb5daf53c0194b26b1",
    "mnist_weights_gmm.mat": "16666dba04950538f901d75cfebbd6b15bab1af4446f4111189846b3b15f8f83",
}


def fetch(name):
    """Download one pinned numeric checkpoint file, verify SHA-256 and return its path."""
    path = Path("outputs") / name
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with urlopen(BASE + name, timeout=60) as response:
            path.write_bytes(response.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[name]:
        raise ValueError(f"Unexpected file contents: {path}")
    return path


def read_idx(suffix, header):
    """Concatenate raw train and test MNIST bytes, skipping the IDX header."""
    return np.concatenate([
        np.fromfile(Path("data/MNIST/raw") / f"{part}-{suffix}", dtype=np.uint8, offset=header)
        for part in ("train", "t10k")
    ])


def main():
    """Compare posterior-mean assignments from the released encoder to 70,000 labels."""
    images = read_idx("images-idx3-ubyte", 16).reshape(70000, 784)
    labels = read_idx("labels-idx1-ubyte", 8)
    gmm = loadmat(fetch("mnist_weights_gmm.mat"))
    with h5py.File(fetch("mnist_weights_nn.h5"), "r") as weights:
        layers = []
        for i in range(406, 410):
            key = f"dense_{i}/dense_{i}"
            layers.append((weights[key + "_W"][:], weights[key + "_b"][:]))
    counts = np.zeros((10, 10), dtype=int)
    for start in range(0, len(images), 1000):
        batch = slice(start, start + 1000)
        z = images[batch].astype(np.float32) / 255
        for w, b in layers[:-1]:
            z = np.maximum(z @ w + b, 0)
        z = z @ layers[-1][0] + layers[-1][1]
        # Their test score sums log(theta) over latent dimensions. Keep this
        # convention for this check only. The group's VaDE uses log(pi) once.
        var = gmm["lambda"]
        dist = (z[:, :, None] - gmm["u"]) ** 2 / var
        score = z.shape[1] * np.log(gmm["theta"]) - 0.5 * (dist + np.log(var)).sum(axis=1)
        np.add.at(counts, (score.argmax(axis=1), labels[batch]), 1)
    rows, cols = linear_sum_assignment(-counts)
    matched = counts[rows, cols].sum()
    print(f"Author checkpoint, MNIST: {matched}/{counts.sum()} = {matched/counts.sum():.4%}")


if __name__ == "__main__":
    main()
