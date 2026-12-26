"""Download and load the MovieLens datasets.

The data is never committed to the repository; it is fetched from grouplens.org
on first use. See the licence notes in the README.
"""

from __future__ import annotations

import os
import re
import shutil
import ssl
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import certifi
import pandas as pd

BASE_URL = "https://files.grouplens.org/datasets/movielens/"

# Files each dataset must contain once extracted.
DATASETS: dict[str, tuple[str, ...]] = {
    "ml-latest-small": ("ratings.csv", "movies.csv", "tags.csv", "links.csv"),
    "ml-1m": ("ratings.dat", "movies.dat"),
}

YEAR_PATTERN = re.compile(r"\((\d{4})(?:[-–]\d{0,4})?\)\s*$")


@dataclass(frozen=True)
class MovieData:
    """Tidy view of one MovieLens dataset.

    ratings: userId, movieId, rating, timestamp
    movies:  movieId, title, year, genres (list of str), imdb_id (str or None)
    tags:    userId, movieId, tag, timestamp (empty for datasets without tags)
    """

    name: str
    ratings: pd.DataFrame
    movies: pd.DataFrame
    tags: pd.DataFrame


def data_dir() -> Path:
    """Folder that holds downloaded datasets (override with MOVIEREC_DATA_DIR)."""
    override = os.environ.get("MOVIEREC_DATA_DIR")
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[1] / "data"


def _ssl_context() -> ssl.SSLContext:
    """Verify against the system certificates plus Mozilla's bundle (certifi).

    Some Windows installs lack the root that signs files.grouplens.org.
    """
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    return context


def download(name: str = "ml-latest-small", root: Path | None = None) -> Path:
    """Download and extract a dataset if it is not already present."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    root = Path(root) if root is not None else data_dir()
    target = root / name
    if all((target / filename).exists() for filename in DATASETS[name]):
        return target

    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / f"{name}.zip"
        url = f"{BASE_URL}{name}.zip"
        with (
            urllib.request.urlopen(url, timeout=120, context=_ssl_context()) as response,
            archive.open("wb") as handle,
        ):
            shutil.copyfileobj(response, handle)
        with zipfile.ZipFile(archive) as bundle:
            # Extract only the expected files, by base name, into the target
            # folder. This ignores anything else in the archive, including
            # entries with path tricks.
            for member in bundle.namelist():
                filename = member.rsplit("/", 1)[-1]
                if filename in DATASETS[name]:
                    with bundle.open(member) as source, (target / filename).open("wb") as out:
                        shutil.copyfileobj(source, out)

    missing = [f for f in DATASETS[name] if not (target / f).exists()]
    if missing:
        raise RuntimeError(f"Archive for {name} is missing: {', '.join(missing)}")
    return target


def parse_year(title: str) -> int | None:
    match = YEAR_PATTERN.search(title)
    return int(match.group(1)) if match else None


def _split_genres(raw: str) -> list[str]:
    return [g for g in raw.split("|") if g and g != "(no genres listed)"]


def _tidy_movies(movies: pd.DataFrame) -> pd.DataFrame:
    movies = movies.copy()
    movies["title"] = movies["title"].str.strip()
    movies["year"] = movies["title"].map(parse_year).astype("Int64")
    movies["genres"] = movies["genres"].fillna("").map(_split_genres)
    return movies


def load(name: str = "ml-latest-small", root: Path | None = None) -> MovieData:
    """Load a dataset, downloading it first if needed."""
    folder = download(name, root)
    empty_tags = pd.DataFrame(columns=["userId", "movieId", "tag", "timestamp"])

    if name == "ml-1m":
        options = {"sep": "::", "engine": "python", "header": None, "encoding": "latin-1"}
        ratings = pd.read_csv(
            folder / "ratings.dat", names=["userId", "movieId", "rating", "timestamp"], **options
        )
        movies = pd.read_csv(folder / "movies.dat", names=["movieId", "title", "genres"], **options)
        movies = _tidy_movies(movies)
        movies["imdb_id"] = None
        tags = empty_tags
    else:
        ratings = pd.read_csv(folder / "ratings.csv")
        movies = _tidy_movies(pd.read_csv(folder / "movies.csv"))
        links = pd.read_csv(folder / "links.csv", dtype={"imdbId": str})
        imdb = links.set_index("movieId")["imdbId"]
        movies["imdb_id"] = movies["movieId"].map(imdb)
        tags = pd.read_csv(folder / "tags.csv")
        tags["tag"] = tags["tag"].astype(str).str.strip().str.lower()

    ratings["rating"] = ratings["rating"].astype("float64")
    return MovieData(name=name, ratings=ratings, movies=movies.reset_index(drop=True), tags=tags)
