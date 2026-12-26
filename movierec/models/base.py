"""Common interface for every recommender.

All models answer two questions with a dense score array (higher is better,
zero or below means "no evidence, do not recommend"):

* ``item_scores(items)``: how well does each movie follow from these movies?
* ``user_scores(users)``: how well does each movie fit these users' history?
"""

from __future__ import annotations

import numpy as np

from ..dataset import TrainData

CHUNK = 512


class Recommender:
    name = "base"

    def __init__(self) -> None:
        self.data: TrainData | None = None
        self._similarity: np.ndarray | None = None

    def fit(self, data: TrainData) -> Recommender:
        self.data = data
        self._similarity = None
        self._fit(data)
        return self

    def _fit(self, data: TrainData) -> None:
        raise NotImplementedError

    def item_scores(self, items: np.ndarray) -> np.ndarray:
        """Return an array of shape (len(items), n_items)."""
        raise NotImplementedError

    def similarity(self) -> np.ndarray:
        """Full item x item score matrix, computed once in chunks."""
        if self._similarity is None:
            n_items = self.data.n_items
            matrix = np.empty((n_items, n_items), dtype=np.float32)
            for start in range(0, n_items, CHUNK):
                items = np.arange(start, min(start + CHUNK, n_items))
                matrix[items] = self.item_scores(items)
            self._similarity = matrix
        return self._similarity

    def user_scores(self, users: np.ndarray) -> np.ndarray:
        """Sum the scores of every movie each user liked (users without likes: rated)."""
        profiles = self.data.liked[users]
        empty = np.flatnonzero(np.diff(profiles.indptr) == 0)
        scores = np.asarray(profiles @ self.similarity(), dtype=np.float32)
        if len(empty):
            scores[empty] = self.data.rated[users[empty]] @ self.similarity()
        return scores
