"""The service behind the app: fit on all ratings, recommend with reasons."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .data import MovieData
from .dataset import Indexer
from .metrics import top_k
from .models import (
    ContentBased,
    Hybrid,
    ImplicitALS,
    ItemKNN,
    PearsonCorrelation,
    Popularity,
    Recommender,
)
from .search import TitleIndex, display_title

RESULTS_FILE = Path(__file__).resolve().parents[1] / "results" / "ml-latest-small.json"

# Below this many ratings there is too little behaviour to compare movies on.
MIN_SEED_RATINGS = 5

METHODS = {
    "hybrid_similar": "Similar movies (default)",
    "hybrid": "Best next-watch predictor",
    "item_knn": "Item-based collaborative filtering",
    "als": "Matrix factorisation",
    "content": "Content only (genres, tags, year)",
    "correlation": "Pearson correlation (original)",
    "popularity": "Popularity baseline",
}

DEFAULT_SETTINGS = {
    "popularity": {"count": "liked"},
    "correlation": {"min_ratings": 50, "min_overlap": 10},
    "item_knn": {"weighting": "rated", "shrink": 25.0, "neighbours": 200},
    "als": {"factors": 32, "reg": 1.0, "alpha": 10.0, "feedback": "rated"},
    "content": {"tag_weight": 1.0, "year_scale": 15.0},
    "hybrid": {"item_knn": 0.4, "als": 0.2, "content": 0.2, "popularity": 0.2},
    "hybrid_similar": {"item_knn": 0.4, "als": 0.2, "content": 0.4},
}


def load_settings(path: Path = RESULTS_FILE) -> dict:
    """Hyperparameters chosen by the single-title evaluation, if it has been run."""
    if not path.exists():
        return DEFAULT_SETTINGS
    chosen = json.loads(path.read_text(encoding="utf-8"))["single_title"]["chosen"]
    return {**DEFAULT_SETTINGS, **chosen}


@dataclass(frozen=True)
class MovieInfo:
    item: int
    title: str
    genres: list[str]
    ratings: int
    average: float | None
    imdb_url: str | None


@dataclass(frozen=True)
class Recommendation:
    movie: MovieInfo
    reasons: list[str]


@dataclass(frozen=True)
class Result:
    seed: MovieInfo
    recommendations: list[Recommendation]
    notes: list[str] = field(default_factory=list)


class MovieRecommender:
    def __init__(self, data: MovieData, settings: dict | None = None) -> None:
        self.settings = settings or load_settings()
        indexer = Indexer(data)
        self.train = indexer.train_data(data.ratings)
        self.movies = data.movies
        self.liked = self.train.liked.tocsc()
        self.rating_sums = np.asarray(self.train.ratings.sum(axis=0)).ravel()
        self.index = TitleIndex(
            list(self.movies["title"]),
            [None if np.isnan(y) else int(y) for y in self.movies["year"].astype("float64")],
            self.train.rating_counts,
        )
        self.tags: dict[int, set[str]] = {}
        for movie_id, tag in zip(data.tags["movieId"], data.tags["tag"], strict=True):
            self.tags.setdefault(movie_id, set()).add(tag)
        self._models: dict[str, Recommender] = {}

    def model(self, method: str) -> Recommender:
        """Fit each model the first time it is asked for."""
        if method not in METHODS:
            raise ValueError(f"method must be one of {sorted(METHODS)}")
        if method not in self._models:
            if method in ("hybrid", "hybrid_similar"):
                weights = self.settings[method]
                parts = {name: self.model(name) for name, weight in weights.items() if weight}
                built: Recommender = Hybrid(parts, {n: w for n, w in weights.items() if w})
            else:
                classes = {
                    "popularity": Popularity,
                    "correlation": PearsonCorrelation,
                    "item_knn": ItemKNN,
                    "als": ImplicitALS,
                    "content": ContentBased,
                }
                built = classes[method](**self.settings[method])
            self._models[method] = built.fit(self.train)
        return self._models[method]

    def info(self, item: int) -> MovieInfo:
        row = self.movies.iloc[item]
        count = int(self.train.rating_counts[item])
        imdb = row.get("imdb_id")
        return MovieInfo(
            item=item,
            title=display_title(row["title"]),
            genres=list(row["genres"]),
            ratings=count,
            average=float(self.rating_sums[item] / count) if count else None,
            imdb_url=f"https://www.imdb.com/title/tt{imdb}/" if isinstance(imdb, str) else None,
        )

    def popular(self, limit: int = 6) -> list[MovieInfo]:
        order = np.argsort(-self.train.like_counts, kind="stable")[:limit]
        return [self.info(int(i)) for i in order]

    def recommend(self, item: int, k: int = 4, method: str = "hybrid_similar") -> Result:
        seed = self.info(item)
        notes: list[str] = []
        chosen = method
        if seed.ratings < MIN_SEED_RATINGS and method not in ("content", "popularity"):
            chosen = "content"
            noun = "rating" if seed.ratings == 1 else "ratings"
            count = "no ratings" if seed.ratings == 0 else f"only {seed.ratings} {noun}"
            notes.append(
                f"This title has {count}, too few to compare viewing behaviour, "
                "so these picks use genres, tags and release year."
            )

        items = self._top(item, k, chosen)
        if not items and chosen != "popularity":
            if chosen == "correlation":
                notes.append(
                    "The correlation method found no movie with enough shared ratings. "
                    "Try the hybrid method."
                )
            else:
                notes.append("Not enough information about this title; showing popular movies.")
                chosen = "popularity"
                items = self._top(item, k, chosen)
        elif len(items) < k:
            noun = "movie" if len(items) == 1 else "movies"
            notes.append(f"Only {len(items)} {noun} had enough evidence to recommend.")

        recommendations = [
            Recommendation(self.info(i), self.reasons(item, i, chosen)) for i in items
        ]
        return Result(seed, recommendations, notes)

    def _top(self, item: int, k: int, method: str) -> list[int]:
        scores = self.model(method).item_scores(np.array([item]))
        allowed = self.train.rating_counts > 0
        allowed[item] = False
        # The dataset lists a few films twice; never recommend the seed back.
        allowed[(self.movies["title"] == self.movies["title"].iat[item]).to_numpy()] = False
        return [int(i) for i in top_k(scores, k, allowed=allowed)[0] if i >= 0]

    def reasons(self, seed: int, item: int, method: str) -> list[str]:
        """Plain facts that connect the two movies."""
        reasons: list[str] = []
        seed_row, row = self.movies.iloc[seed], self.movies.iloc[item]
        seed_name = display_title(seed_row["title"])

        if method != "content":
            seed_fans = self.liked[:, seed]
            fans = int(seed_fans.sum())
            both = int(seed_fans.multiply(self.liked[:, item]).sum())
            if fans and both >= 2:
                share = both / fans
                overall = self.train.like_counts[item] / self.train.n_users
                if share > overall:
                    reasons.append(
                        f"{both} of the {fans} people who liked {seed_name} also liked it "
                        f"({share:.0%}, against {overall:.0%} of all users)."
                    )

        genres = [g for g in row["genres"] if g in set(seed_row["genres"])]
        if genres:
            reasons.append(f"Shares genres: {', '.join(genres)}.")
        tags = self.tags.get(seed_row["movieId"], set()) & self.tags.get(row["movieId"], set())
        if tags:
            reasons.append(f"Viewers tagged both: {', '.join(sorted(tags)[:3])}.")

        if not reasons:
            likes = int(self.train.like_counts[item])
            reasons.append(f"Widely liked: {likes} people rated it 4 stars or higher.")
        return reasons
