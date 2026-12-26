"""Popularity baseline: recommend whatever the most people liked."""

from __future__ import annotations

import numpy as np

from ..dataset import TrainData
from .base import Recommender


class Popularity(Recommender):
    name = "popularity"

    def __init__(self, count: str = "liked") -> None:
        super().__init__()
        if count not in ("liked", "rated"):
            raise ValueError("count must be 'liked' or 'rated'")
        self.count = count

    def _fit(self, data: TrainData) -> None:
        counts = data.like_counts if self.count == "liked" else data.rating_counts
        self.scores = counts.astype(np.float32)

    def item_scores(self, items: np.ndarray) -> np.ndarray:
        return np.tile(self.scores, (len(items), 1))

    def user_scores(self, users: np.ndarray) -> np.ndarray:
        return np.tile(self.scores, (len(users), 1))
