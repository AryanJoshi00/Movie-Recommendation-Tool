"""Ranking metrics.

Recommendations are an integer array of shape (cases, k) holding item indices,
with -1 marking a slot the model could not fill. Relevance is a sparse boolean
matrix of shape (cases, n_items).
"""

from __future__ import annotations

import numpy as np
from scipy import sparse


def top_k(
    scores: np.ndarray,
    k: int,
    exclude: sparse.csr_matrix | None = None,
    allowed: np.ndarray | None = None,
) -> np.ndarray:
    """Indices of the k best positive scores per row, best first.

    ``exclude`` marks per-row items that may not be recommended (already seen);
    ``allowed`` is a catalogue-wide boolean mask of candidates.
    """
    scores = np.array(scores, dtype=np.float32)
    if allowed is not None:
        scores[:, ~allowed] = -np.inf
    if exclude is not None:
        rows, cols = exclude.nonzero()
        scores[rows, cols] = -np.inf

    width = min(k, scores.shape[1])
    candidates = np.argpartition(-scores, width - 1, axis=1)[:, :width]
    values = np.take_along_axis(scores, candidates, axis=1)
    order = np.argsort(-values, axis=1, kind="stable")
    ranked = np.take_along_axis(candidates, order, axis=1)
    ranked_values = np.take_along_axis(values, order, axis=1)
    ranked = np.where(ranked_values > 0, ranked, -1)
    if width < k:
        ranked = np.pad(ranked, ((0, 0), (0, k - width)), constant_values=-1)
    return ranked


def hit_matrix(recommended: np.ndarray, relevant: sparse.csr_matrix) -> np.ndarray:
    """Boolean (cases, k): is the item in each slot relevant for that case?"""
    hits = np.zeros(recommended.shape, dtype=bool)
    relevant = relevant.tocsr()
    for row, items in enumerate(recommended):
        wanted = relevant.indices[relevant.indptr[row] : relevant.indptr[row + 1]]
        hits[row] = np.isin(items, wanted)
    return hits


def per_case_metrics(recommended: np.ndarray, relevant: sparse.csr_matrix) -> dict[str, np.ndarray]:
    """precision, recall and NDCG at k for every case (binary relevance)."""
    k = recommended.shape[1]
    hits = hit_matrix(recommended, relevant)
    n_relevant = np.diff(relevant.tocsr().indptr)
    if (n_relevant == 0).any():
        raise ValueError("every case needs at least one relevant item")

    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    ideal = np.cumsum(discounts)[np.minimum(n_relevant, k) - 1]
    found = hits.sum(axis=1)
    return {
        "precision": found / k,
        "recall": found / n_relevant,
        "ndcg": (hits * discounts).sum(axis=1) / ideal,
    }


def genre_overlap(recommended: np.ndarray, seeds: np.ndarray, genres: np.ndarray) -> np.ndarray:
    """Mean Jaccard overlap between each seed's genres and its recommendations'.

    ``genres`` is a boolean (n_items, n_genres) array. Empty slots are ignored;
    a case with no recommendations scores 0.
    """
    filled = recommended >= 0
    wanted = genres[seeds][:, None, :]
    offered = genres[np.where(filled, recommended, 0)]
    shared = (wanted & offered).sum(axis=2)
    either = (wanted | offered).sum(axis=2)
    jaccard = np.divide(shared, either, out=np.zeros(shared.shape), where=either > 0)
    return (jaccard * filled).sum(axis=1) / np.maximum(filled.sum(axis=1), 1)


def coverage(recommended: np.ndarray, catalogue_size: int) -> float:
    """Share of the catalogue that appears in at least one recommendation list."""
    shown = np.unique(recommended[recommended >= 0])
    return len(shown) / catalogue_size


def bootstrap_difference(
    first: np.ndarray, second: np.ndarray, samples: int = 5000, seed: int = 0
) -> dict[str, float]:
    """Paired bootstrap 95% interval for mean(first - second) over users."""
    difference = np.asarray(first) - np.asarray(second)
    rng = np.random.default_rng(seed)
    means = np.array(
        [
            difference[rng.integers(0, len(difference), len(difference))].mean()
            for _ in range(samples)
        ]
    )
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean": float(difference.mean()), "low": float(low), "high": float(high)}
