"""Content-based similarity from genres, user tags and release year."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize

from ..dataset import TrainData
from .base import Recommender


def count_matrix(term_lists: list[list[str]]) -> tuple[sparse.csr_matrix, list[str]]:
    """Items x terms count matrix from one list of terms per item."""
    vocabulary = sorted({term for terms in term_lists for term in terms})
    position = {term: i for i, term in enumerate(vocabulary)}
    rows = [row for row, terms in enumerate(term_lists) for _ in terms]
    cols = [position[term] for terms in term_lists for term in terms]
    matrix = sparse.csr_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(len(term_lists), max(len(vocabulary), 1))
    )
    return matrix, vocabulary


def tfidf_rows(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
    if matrix.nnz == 0:
        return matrix
    return normalize(TfidfTransformer(sublinear_tf=True).fit_transform(matrix))


class ContentBased(Recommender):
    """similarity = (genre cosine + tag_weight * tag cosine) * year closeness."""

    name = "content"

    def __init__(self, tag_weight: float = 1.0, year_scale: float = 15.0) -> None:
        super().__init__()
        self.tag_weight = tag_weight
        self.year_scale = year_scale

    def _fit(self, data: TrainData) -> None:
        movies = data.movies
        genre_counts, _ = count_matrix(list(movies["genres"]))
        self.genres = tfidf_rows(genre_counts)

        tags_by_movie: dict[int, list[str]] = {}
        for movie_id, tag in zip(data.tags["movieId"], data.tags["tag"], strict=True):
            tags_by_movie.setdefault(movie_id, []).append(tag)
        tag_counts, _ = count_matrix([tags_by_movie.get(m, []) for m in movies["movieId"]])
        self.tags = tfidf_rows(tag_counts)

        self.years = movies["year"].astype("float64").to_numpy()
        # Many movies share an identical genre set; prefer the better known one.
        popularity = np.log1p(data.rating_counts)
        self.tiebreak = (popularity / max(popularity.max(), 1.0)).astype(np.float32)

    def item_scores(self, items: np.ndarray) -> np.ndarray:
        scores = (self.genres[items] @ self.genres.T).toarray()
        scores += self.tag_weight * (self.tags[items] @ self.tags.T).toarray()
        if self.year_scale > 0:
            gap = np.abs(self.years[items][:, None] - self.years[None, :])
            closeness = np.where(np.isnan(gap), 0.5, np.exp(-gap / self.year_scale))
            scores *= 0.5 + 0.5 * closeness
        scores = scores.astype(np.float32)
        scores += np.where(scores > 0, 1e-3 * self.tiebreak, 0.0).astype(np.float32)
        scores[np.arange(len(items)), items] = 0.0
        return scores
