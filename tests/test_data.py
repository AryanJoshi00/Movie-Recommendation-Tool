import io
import zipfile

import pandas as pd
import pytest

from movierec import data as data_module
from movierec.data import DATASETS, download, load, parse_year
from movierec.dataset import Indexer, temporal_split


@pytest.mark.parametrize(
    ("title", "year"),
    [("Heat (1995)", 1995), ("Show (2006–2007)", 2006), ("1984", None), ("Untitled", None)],
)
def test_parse_year(title, year):
    assert parse_year(title) == year


def test_load_tidies_movies_and_tags(data):
    movies = data.movies.set_index("movieId")
    assert movies.loc[1, "genres"] == ["Animation", "Comedy"]
    assert movies.loc[201, "genres"] == []
    assert movies.loc[1, "year"] == 1995
    assert movies.loc[1, "imdb_id"] == "0000001"
    assert set(data.tags["tag"]) == {"pixar", "scary"}


def test_load_reads_the_ml_1m_format(tmp_path):
    folder = tmp_path / "ml-1m"
    folder.mkdir()
    (folder / "ratings.dat").write_text("1::10::5::100\n2::10::3::101\n", encoding="latin-1")
    (folder / "movies.dat").write_text("10::Misérables, Les (1995)::Drama|War\n", "latin-1")
    loaded = load("ml-1m", root=tmp_path)
    assert loaded.movies["title"].tolist() == ["Misérables, Les (1995)"]
    assert loaded.movies["genres"].tolist() == [["Drama", "War"]]
    assert len(loaded.ratings) == 2
    assert loaded.tags.empty


class FakeResponse(io.BytesIO):
    def __exit__(self, *args):
        self.close()


def fake_archive(names):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for name in names:
            bundle.writestr(name, "x\n")
    return buffer.getvalue()


def test_download_extracts_only_expected_files(tmp_path, monkeypatch):
    names = [f"ml-latest-small/{f}" for f in DATASETS["ml-latest-small"]]
    payload = fake_archive([*names, "../escape.txt", "ml-latest-small/extra.txt"])
    calls = []

    def fake_urlopen(url, **kwargs):
        calls.append(url)
        return FakeResponse(payload)

    monkeypatch.setattr(data_module.urllib.request, "urlopen", fake_urlopen)
    folder = download("ml-latest-small", root=tmp_path / "data")

    assert sorted(p.name for p in folder.iterdir()) == sorted(DATASETS["ml-latest-small"])
    assert not list(tmp_path.rglob("escape.txt"))
    assert calls == ["https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"]
    download("ml-latest-small", root=tmp_path / "data")
    assert len(calls) == 1, "a complete dataset must not be downloaded again"


def test_download_rejects_an_incomplete_archive(tmp_path, monkeypatch):
    payload = fake_archive(["ml-latest-small/ratings.csv"])
    monkeypatch.setattr(
        data_module.urllib.request, "urlopen", lambda url, **kwargs: FakeResponse(payload)
    )
    with pytest.raises(RuntimeError, match="missing"):
        download("ml-latest-small", root=tmp_path)


def test_download_rejects_unknown_names(tmp_path):
    with pytest.raises(ValueError, match="Unknown dataset"):
        download("ml-nope", root=tmp_path)


def test_temporal_split_keeps_each_users_newest_ratings_for_test(data):
    train, val, test = temporal_split(data.ratings)
    assert len(train) + len(val) + len(test) == len(data.ratings)
    assert not set(train.index) & set(test.index) and not set(val.index) & set(test.index)
    history = pd.concat([train, val]).groupby("userId")["timestamp"].max()
    assert (history <= test.groupby("userId")["timestamp"].min()).all()
    # User 2 has ten ratings: 7 to train on, 1 to tune on, 2 to test on.
    assert [len(part.query("userId == 2")) for part in (train, val, test)] == [7, 1, 2]


def test_temporal_split_is_repeatable(data):
    first, second = temporal_split(data.ratings), temporal_split(data.ratings)
    for a, b in zip(first, second, strict=True):
        pd.testing.assert_frame_equal(a, b)


def test_temporal_split_validates_fractions(data):
    with pytest.raises(ValueError):
        temporal_split(data.ratings, val_fraction=0.5, test_fraction=0.5)


def test_tags_from_held_out_ratings_are_hidden(data):
    held_out = data.ratings.iloc[0:0].copy()
    held_out.loc[0] = [1, 1, 5.0, 0]  # user 1 also tagged movie 1
    train = Indexer(data).train_data(data.ratings, held_out=held_out)
    assert len(train.tags) == len(data.tags) - 1


def test_matrices_apply_the_like_threshold(data):
    train = Indexer(data).train_data(data.ratings)
    assert train.ratings.shape == (30, 18)
    assert train.rated.nnz == len(data.ratings)
    assert train.liked.nnz == (data.ratings["rating"] >= 4).sum()
