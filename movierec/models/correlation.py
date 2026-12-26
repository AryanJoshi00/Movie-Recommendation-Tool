"""Pearson correlation between movies' ratings: the original baseline.

This is the approach of the classic pandas ``pivot_table().corrwith()``
recommender, rewritten with sparse matrix products so it can score the whole
catalogue quickly. For two movies i and j, the correlation is computed over the
users who rated both.
"""

from __future__ import annotations

import numpy as np

from ..dataset import TrainData
from .base import Recommender


class PearsonCorrelation(Recommender):
    name = "correlation"

    def __init__(self, min_ratings: int = 50, min_overlap: int = 10) -> None:
        super().__init__()
        self.min_ratings = min_ratings
        self.min_overlap = max(min_overlap, 2)

    def _fit(self, data: TrainData) -> None:
        self.ratings = data.ratings.tocsc()
        self.rated = data.rated.tocsc()
        self.squared = self.ratings.multiply(self.ratings).tocsc()
        self.eligible = data.rating_counts >= self.min_ratings

    def item_scores(self, items: np.ndarray) -> np.ndarray:
        r, m, r2 = self.ratings, self.rated, self.squared
        # Each product has shape (n_items, len(items)).
        n = (m.T @ m[:, items]).toarray()
        sum_x = (r.T @ m[:, items]).toarray()
        sum_y = (m.T @ r[:, items]).toarray()
        sum_xx = (r2.T @ m[:, items]).toarray()
        sum_yy = (m.T @ r2[:, items]).toarray()
        sum_xy = (r.T @ r[:, items]).toarray()

        numerator = n * sum_xy - sum_x * sum_y
        var_x = n * sum_xx - sum_x**2
        var_y = n * sum_yy - sum_y**2
        valid = (n >= self.min_overlap) & (var_x > 1e-9) & (var_y > 1e-9)
        valid &= self.eligible[:, None]

        corr = np.zeros_like(numerator)
        corr[valid] = numerator[valid] / np.sqrt(var_x[valid] * var_y[valid])
        scores = np.clip(corr, -1.0, 1.0).T.astype(np.float32)
        scores[np.arange(len(items)), items] = 0.0
        return scores
