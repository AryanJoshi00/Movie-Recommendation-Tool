"""Weighted blend of other recommenders."""

from __future__ import annotations

import numpy as np

from ..dataset import TrainData
from .base import Recommender


def scale_rows(scores: np.ndarray) -> np.ndarray:
    """Drop negative evidence and divide each row by its maximum.

    Models score on very different scales (counts, cosines, factor products);
    this puts every row in [0, 1] so the blend weights mean something.
    """
    positive = np.maximum(scores, 0.0)
    peak = positive.max(axis=1, keepdims=True)
    return positive / np.where(peak > 0, peak, 1.0)


def blend(parts: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    """Weighted sum of already scaled score arrays, skipping zero weights."""
    total = None
    for name, weight in weights.items():
        if weight == 0:
            continue
        weighted = weight * parts[name]
        total = weighted if total is None else total + weighted
    if total is None:
        raise ValueError("at least one blend weight must be non-zero")
    return total


class Hybrid(Recommender):
    name = "hybrid"

    def __init__(self, parts: dict[str, Recommender], weights: dict[str, float]) -> None:
        super().__init__()
        unknown = set(weights) - set(parts)
        if unknown:
            raise ValueError(f"weights refer to unknown parts: {sorted(unknown)}")
        self.parts = parts
        self.weights = weights

    def _fit(self, data: TrainData) -> None:
        for name, part in self.parts.items():
            if self.weights.get(name) and part.data is not data:
                part.fit(data)

    def item_scores(self, items: np.ndarray) -> np.ndarray:
        scaled = {
            name: scale_rows(self.parts[name].item_scores(items))
            for name, weight in self.weights.items()
            if weight
        }
        scores = blend(scaled, self.weights)
        scores[np.arange(len(items)), items] = 0.0
        return scores

    def user_scores(self, users: np.ndarray) -> np.ndarray:
        scaled = {
            name: scale_rows(self.parts[name].user_scores(users))
            for name, weight in self.weights.items()
            if weight
        }
        return blend(scaled, self.weights)
