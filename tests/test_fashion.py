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
