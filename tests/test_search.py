import numpy as np
import pytest

from movierec.search import CONFIDENT, TitleIndex, aliases, display_title, normalise, split_year

TITLES = [
    "Toy Story (1995)",
    "Toy Story 2 (1999)",
    "Matrix, The (1999)",
    "Matrix Reloaded, The (2003)",
    "Amelie (Fabuleux destin d'Amélie Poulain, Le) (2001)",
    "Seven (a.k.a. Se7en) (1995)",
    "Rocky II (1979)",
    "Rocky (1976)",
    "Heat (1995)",
    "Heat, The (2013)",
    "Blade Runner 2049 (2017)",
    "Blade Runner (1982)",
    "Star Wars: Episode IV - A New Hope (1977)",
    "Star Wars: The Last Jedi (2017)",
    "Emma (1996)",
    "Emma (1996)",
    "M*A*S*H (a.k.a. MASH) (1970)",
]
POPULARITY = np.array([200, 90, 250, 80, 60, 100, 40, 90, 70, 10, 5, 100, 250, 20, 30, 1, 50])


@pytest.fixture(scope="module")
def index():
    years = [int(title[-5:-1]) for title in TITLES]
    return TitleIndex(TITLES, years, POPULARITY)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Toy Story", "Toy Story (1995)"),
        ("toy stroy", "Toy Story (1995)"),
        ("  TOY   story 2 ", "Toy Story 2 (1999)"),
        ("matrix", "The Matrix (1999)"),
        ("the matrx", "The Matrix (1999)"),
        ("Matrix, The", "The Matrix (1999)"),
        ("se7en", "Seven (a.k.a. Se7en) (1995)"),
        ("amelie", "Amelie (Fabuleux destin d'Amélie Poulain, Le) (2001)"),
        ("le fabuleux destin d'amelie poulain", "Amelie"),
        ("rocky 2", "Rocky II (1979)"),
        ("heat 1995", "Heat (1995)"),
        ("Heat (2013)", "The Heat (2013)"),
        ("blade runner 2049", "Blade Runner 2049 (2017)"),
        ("star wars", "Star Wars: Episode IV"),
        ("mash", "M*A*S*H"),
    ],
)
def test_finds_the_intended_movie(index, query, expected):
    best = index.search(query)[0]
    assert best.title.startswith(expected)
    assert best.score >= CONFIDENT


@pytest.mark.parametrize("query", ["", "   ", "!!!", "qzxvkjw", "the", "a"])
def test_nonsense_returns_nothing(index, query):
    assert index.search(query) == []


def test_duplicate_listings_appear_once(index):
    assert [m.title for m in index.search("emma")].count("Emma (1996)") == 1


def test_limit(index):
    assert len(index.search("toy story", limit=1)) == 1


@pytest.mark.parametrize(
    ("title", "shown"),
    [
        ("Matrix, The (1999)", "The Matrix (1999)"),
        ("Avventura, L' (1960)", "L'Avventura (1960)"),
        ("American in Paris, An (1951)", "An American in Paris (1951)"),
        ("Untitled", "Untitled"),
    ],
)
def test_display_title(title, shown):
    assert display_title(title) == shown


def test_helpers():
    assert normalise("Amélie & Co.: Part III") == "amelie and co part 3"
    assert "matrix" in aliases("Matrix, The (1999)")
    assert split_year("Heat (1995)") == ("Heat", 1995)
    assert split_year("1984") == ("1984", None)
