import numpy as np

from vade.fashion import CLASSES, contingency, top_indices


def test_contingency_rows_are_clusters():
    counts = contingency([0, 1, 1, 9], [2, 2, 0, 2], n_clusters=3)
    assert len(counts) == 3 and len(counts[0]) == len(CLASSES)
    assert counts[2][0] == 1 and counts[2][1] == 1 and counts[2][9] == 1 and counts[0][1] == 1
    assert sum(map(sum, counts)) == 4


def test_top_indices_sorted_by_confidence():
    predicted = np.array([0, 0, 1, 0])
    confidence = np.array([0.2, 0.9, 0.5, 0.6])
    assert top_indices(predicted, confidence, n_clusters=3, top=2) == [[1, 3], [2], []]


def test_reusable_requires_same_config_and_tracking_mode(tmp_path):
    import json

    from vade.fashion import _reusable

    config = {"n_clusters": 10, "seed": 42, "git_commit": "a"}
    path = tmp_path / "vade_seed42.json"
    path.write_text(json.dumps({"config": config, "wandb_offline_dir": "wandb/offline-run-x",
                                "wandb_url": None}), encoding="utf-8")
    assert _reusable(path, {**config, "git_commit": "b"}, "offline") is not None
    assert _reusable(path, {**config, "n_clusters": 7}, "offline") is None
    assert _reusable(path, config, "online") is None
    assert _reusable(tmp_path / "missing.json", config, "offline") is None
