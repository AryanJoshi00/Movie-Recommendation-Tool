"""A tiny made-up dataset in MovieLens format, so tests never need the network.

Two audiences with opposite tastes: one likes the animated films, the other the
horror films. A good recommender keeps each inside its own group.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from movierec.data import load

ANIMATION = {
    1: "Toy Story (1995)",
    2: "Toy Story 2 (1999)",
    3: "Monsters, Inc. (2001)",
    4: "Finding Nemo (2003)",
    5: "Incredibles, The (2004)",
    6: "Up (2009)",
    7: "WALL·E (2008)",
    8: "Amelie (Fabuleux destin d'Amélie Poulain, Le) (2001)",
}
HORROR = {
    101: "Shining, The (1980)",
    102: "Alien (1979)",
    103: "Exorcist, The (1973)",
    104: "Halloween (1978)",
    105: "Psycho (1960)",
    106: "Ring, The (2002)",
    107: "Saw (2004)",
    108: "Scream (1996)",
}
RARE_ID, UNRATED_ID = 200, 201


def build_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    movies = [(i, t, "Animation|Comedy") for i, t in ANIMATION.items()]
    movies += [(i, t, "Horror|Thriller") for i, t in HORROR.items()]
    movies += [
        (RARE_ID, "Obscure Cartoon (2000)", "Animation|Comedy"),
        (UNRATED_ID, "Nobody Saw This (2001)", "(no genres listed)"),
    ]
    movies = pd.DataFrame(movies, columns=["movieId", "title", "genres"])

    rng = np.random.default_rng(7)
    rows = []
    for user in range(1, 31):
        loved, other = (ANIMATION, HORROR) if user <= 15 else (HORROR, ANIMATION)
        watched = [(m, rng.choice([4.0, 4.5, 5.0])) for m in rng.choice(list(loved), 7, False)]
        watched += [(m, rng.choice([1.0, 2.0])) for m in rng.choice(list(other), 3, False)]
        times = rng.permutation(len(watched))
        rows += [(user, int(m), float(r), int(t)) for (m, r), t in zip(watched, times, strict=True)]
    rows.append((1, RARE_ID, 4.0, 100))
    ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])

    tags = pd.DataFrame(
        [(1, 1, "Pixar", 1), (2, 2, "pixar", 2), (16, 101, "scary", 3), (17, 102, "scary", 4)],
        columns=["userId", "movieId", "tag", "timestamp"],
    )
    links = pd.DataFrame({"movieId": movies["movieId"]})
    links["imdbId"] = links["movieId"].map(lambda m: f"{m:07d}")
    links["tmdbId"] = links["movieId"]
    return ratings, movies, tags, links


@pytest.fixture(scope="session")
def data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    folder = root / "ml-latest-small"
    folder.mkdir()
    for name, table in zip(("ratings", "movies", "tags", "links"), build_tables(), strict=True):
        table.to_csv(folder / f"{name}.csv", index=False)
    return root


@pytest.fixture(scope="session")
def data(data_root):
    return load("ml-latest-small", root=data_root)
