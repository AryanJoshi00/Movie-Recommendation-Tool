"""Turn rating tables into the sparse matrices the models train on."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd
from scipy import sparse

from .data import MovieData

LIKE_THRESHOLD = 4.0


@dataclass(frozen=True)
class TrainData:
    """Everything a model may learn from.

    The item axis follows ``movies`` row order, so movies without ratings still
    have a column (the content model can score them).
    """

    ratings: sparse.csr_matrix  # users x items, value = star rating
    movies: pd.DataFrame
    tags: pd.DataFrame

    @property
    def n_users(self) -> int:
        return self.ratings.shape[0]

    @property
    def n_items(self) -> int:
        return self.ratings.shape[1]

    @cached_property
    def rated(self) -> sparse.csr_matrix:
        """1 where a user rated an item."""
        matrix = self.ratings.copy()
        matrix.data = np.ones_like(matrix.data)
        return matrix

    @cached_property
    def liked(self) -> sparse.csr_matrix:
        """1 where a user rated an item at or above the like threshold."""
        matrix = self.ratings.copy()
        matrix.data = (matrix.data >= LIKE_THRESHOLD).astype(np.float64)
        matrix.eliminate_zeros()
        return matrix

    @cached_property
    def rating_counts(self) -> np.ndarray:
        return np.asarray(self.rated.sum(axis=0)).ravel()

    @cached_property
    def like_counts(self) -> np.ndarray:
        return np.asarray(self.liked.sum(axis=0)).ravel()


class Indexer:
    """Stable mapping from raw user and movie ids to matrix positions."""

    def __init__(self, data: MovieData):
        self.data = data
        self.user_ids = np.sort(data.ratings["userId"].unique())
        self.item_ids = data.movies["movieId"].to_numpy()
        self._users = pd.Index(self.user_ids)
        self._items = pd.Index(self.item_ids)

    def matrix(self, ratings: pd.DataFrame) -> sparse.csr_matrix:
        rows = self._users.get_indexer(ratings["userId"])
        cols = self._items.get_indexer(ratings["movieId"])
        known = (rows >= 0) & (cols >= 0)
        shape = (len(self.user_ids), len(self.item_ids))
        return sparse.csr_matrix(
            (ratings["rating"].to_numpy()[known], (rows[known], cols[known])), shape=shape
        )

    def train_data(self, ratings: pd.DataFrame, held_out: pd.DataFrame | None = None) -> TrainData:
        """Build TrainData from a slice of the ratings.

        Tags that users attached to their held-out movies are dropped, so test
        interactions cannot leak into the content features.
        """
        tags = self.data.tags
        if held_out is not None and len(tags):
            hidden = pd.MultiIndex.from_frame(held_out[["userId", "movieId"]])
            keys = pd.MultiIndex.from_frame(tags[["userId", "movieId"]])
            tags = tags[~keys.isin(hidden)]
        return TrainData(ratings=self.matrix(ratings), movies=self.data.movies, tags=tags)


def temporal_split(
    ratings: pd.DataFrame,
    val_fraction: float = 0.1,
    test_fraction: float = 0.2,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split each user's ratings by time: oldest = train, newest = test.

    Ratings that share a timestamp are ordered at random (seeded) so that the
    file order, which follows movie id, does not decide the split.
    """
    if not 0 < val_fraction + test_fraction < 1:
        raise ValueError("val_fraction + test_fraction must be between 0 and 1")

    tiebreak = np.random.default_rng(seed).random(len(ratings))
    ordered = ratings.assign(_tie=tiebreak).sort_values(["userId", "timestamp", "_tie"])
    position = ordered.groupby("userId").cumcount().to_numpy()
    size = ordered.groupby("userId")["userId"].transform("size").to_numpy()

    test_start = size - np.floor(size * test_fraction).astype(int)
    val_start = test_start - np.floor(size * val_fraction).astype(int)
    ordered = ordered.drop(columns="_tie")

    train = ordered[position < val_start]
    val = ordered[(position >= val_start) & (position < test_start)]
    test = ordered[position >= test_start]
    return train, val, test
