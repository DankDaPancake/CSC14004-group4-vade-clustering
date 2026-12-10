import numpy as np

from vade.cluster_count import cluster_summary, many_to_one_accuracy


def test_cluster_summary_counts_and_top_indices():
    labels = np.array([0, 0, 1, 1, 2, 2])
    predicted = np.array([1, 1, 0, 0, 0, 2])
    confidence = np.array([0.9, 0.8, 0.5, 0.7, 0.6, 0.99])
    counts, top = cluster_summary(labels, predicted, confidence, n_clusters=4, n_classes=3, top=2)
    assert counts == [[0, 2, 1], [2, 0, 0], [0, 0, 1], [0, 0, 0]]
    assert top == [[3, 4], [0, 1], [5], []]
    assert sum(map(sum, counts)) == len(labels)


def test_many_to_one_accuracy_allows_split_clusters():
    labels = np.array([0, 0, 0, 0, 1, 1])
    split = np.array([3, 3, 5, 5, 4, 4])
    assert many_to_one_accuracy(labels, split) == 1.0
    merged = np.array([0, 0, 0, 0, 0, 0])
    assert many_to_one_accuracy(labels, merged) == 4 / 6
