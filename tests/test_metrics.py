import numpy as np
import pytest
from scipy import sparse

from movierec.metrics import (
    bootstrap_difference,
    coverage,
    genre_overlap,
    per_case_metrics,
    top_k,
)


def test_top_k_orders_excludes_and_pads():
    scores = np.array([[0.1, 0.9, 0.5, 0.0, 0.7]])
    exclude = sparse.csr_matrix(np.array([[0, 1, 0, 0, 0]]))
    allowed = np.array([True, True, True, True, False])
    assert top_k(scores, 3).tolist() == [[1, 4, 2]]
    assert top_k(scores, 4, exclude=exclude, allowed=allowed).tolist() == [[2, 0, -1, -1]]
    assert top_k(scores, 7).shape == (1, 7)


def test_precision_recall_and_ndcg_by_hand():
    recommended = np.array([[0, 1, 2, -1]])
    relevant = sparse.csr_matrix(np.array([[1, 0, 1, 1, 0]]))  # items 0, 2 and 3
    values = per_case_metrics(recommended, relevant)
    assert values["precision"][0] == pytest.approx(2 / 4)
    assert values["recall"][0] == pytest.approx(2 / 3)
    gain = 1 / np.log2(2) + 1 / np.log2(4)  # hits in positions 1 and 3
    ideal = 1 / np.log2(2) + 1 / np.log2(3) + 1 / np.log2(4)
    assert values["ndcg"][0] == pytest.approx(gain / ideal)


def test_a_perfect_list_scores_one():
    relevant = sparse.csr_matrix(np.array([[1, 1, 0]]))
    values = per_case_metrics(np.array([[1, 0]]), relevant)
    assert {name: v[0] for name, v in values.items()} == {
        "precision": 1.0,
        "recall": 1.0,
        "ndcg": 1.0,
    }


def test_cases_without_relevant_items_are_rejected():
    with pytest.raises(ValueError):
        per_case_metrics(np.array([[0]]), sparse.csr_matrix((1, 3)))


def test_genre_overlap_averages_jaccard_over_filled_slots():
    genres = np.array([[1, 1, 0], [1, 1, 0], [1, 0, 1], [0, 0, 0]], dtype=bool)
    recommended = np.array([[1, 2], [2, -1], [-1, -1]])
    overlap = genre_overlap(recommended, np.array([0, 0, 0]), genres)
    assert overlap.tolist() == pytest.approx([(1 + 1 / 3) / 2, 1 / 3, 0.0])


def test_coverage_ignores_empty_slots():
    assert coverage(np.array([[0, 1], [1, -1]]), catalogue_size=4) == 0.5


def test_bootstrap_difference_detects_a_clear_gap():
    rng = np.random.default_rng(0)
    worse = rng.random(200)
    result = bootstrap_difference(worse + 0.2, worse, samples=500)
    assert result["low"] == pytest.approx(0.2)
    assert result["high"] == pytest.approx(0.2)
