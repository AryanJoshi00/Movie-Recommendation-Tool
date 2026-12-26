"""Item-based collaborative filtering with shrunk cosine similarity."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from ..dataset import TrainData
from .base import Recommender

WEIGHTINGS = ("rated", "liked", "bm25", "centred")


def weigh(data: TrainData, weighting: str) -> sparse.csr_matrix:
    """Build the user x item matrix whose columns get compared."""
    if weighting == "rated":
        return data.rated.copy()
    if weighting == "liked":
        return data.liked.copy()
    if weighting == "bm25":
        # Down-weight users who rate everything: a like from a picky user says
        # more about two movies than a like from someone with 2,000 ratings.
        matrix = data.rated.tocsr(copy=True)
        per_user = np.diff(matrix.indptr)
        active = max((per_user > 0).sum(), 1)
        length = per_user / max(per_user.sum() / active, 1.0)
        k1, b = 1.2, 0.75
        idf = np.log(1.0 + data.n_items / np.maximum(per_user, 1))
        weights = idf * (k1 + 1.0) / (1.0 + k1 * (1.0 - b + b * length))
        matrix.data = np.repeat(weights, per_user)
        return matrix
    if weighting == "centred":
        # Adjusted cosine: subtract each user's mean rating.
        matrix = data.ratings.tocsr(copy=True)
        per_user = np.diff(matrix.indptr)
        means = np.asarray(matrix.sum(axis=1)).ravel() / np.maximum(per_user, 1)
        matrix.data = matrix.data - np.repeat(means, per_user)
        return matrix
    raise ValueError(f"weighting must be one of {WEIGHTINGS}")


class ItemKNN(Recommender):
    name = "item_knn"

    def __init__(self, weighting: str = "rated", shrink: float = 25.0, neighbours: int = 100):
        super().__init__()
        if weighting not in WEIGHTINGS:
            raise ValueError(f"weighting must be one of {WEIGHTINGS}")
        self.weighting = weighting
        self.shrink = shrink
        self.neighbours = neighbours

    def _fit(self, data: TrainData) -> None:
        self.matrix = weigh(data, self.weighting).tocsc()
        self.support = self.matrix.copy()
        self.support.data = np.ones_like(self.support.data)
        self.norms = np.sqrt(np.asarray(self.matrix.multiply(self.matrix).sum(axis=0)).ravel())

    def item_scores(self, items: np.ndarray) -> np.ndarray:
        dot = (self.matrix.T @ self.matrix[:, items]).toarray().T
        overlap = (self.support.T @ self.support[:, items]).toarray().T
        denominator = np.outer(self.norms[items], self.norms)
        scores = np.divide(dot, denominator, out=np.zeros_like(dot), where=denominator > 0)
        if self.shrink > 0:
            # Similarities backed by only a few shared users are unreliable.
            scores *= overlap / (overlap + self.shrink)
        scores[np.arange(len(items)), items] = 0.0
        return keep_top(scores, self.neighbours).astype(np.float32)


def keep_top(scores: np.ndarray, neighbours: int) -> np.ndarray:
    """Zero everything outside each row's ``neighbours`` largest values."""
    if neighbours <= 0 or neighbours >= scores.shape[1]:
        return scores
    cut = scores.shape[1] - neighbours
    thresholds = np.partition(scores, cut, axis=1)[:, cut]
    return np.where(scores >= thresholds[:, None], scores, 0.0)
