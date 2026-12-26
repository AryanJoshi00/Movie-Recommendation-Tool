import json

import pytest

from movierec.recommender import DEFAULT_SETTINGS, METHODS, MovieRecommender, load_settings

SETTINGS = {
    **DEFAULT_SETTINGS,
    "correlation": {"min_ratings": 2, "min_overlap": 2},
    "item_knn": {"weighting": "liked", "shrink": 1.0, "neighbours": 0},
    "als": {"factors": 4, "iterations": 10, "feedback": "liked"},
}


@pytest.fixture(scope="module")
def recommender(data):
    return MovieRecommender(data, SETTINGS)


def item_of(recommender, title):
    return recommender.index.search(title)[0].item


@pytest.mark.parametrize("method", list(METHODS))
def test_every_method_returns_four_rated_movies_without_the_seed(recommender, method):
    seed = item_of(recommender, "toy story")
    result = recommender.recommend(seed, k=4, method=method)
    items = [r.movie.item for r in result.recommendations]
    assert seed not in items
    assert len(set(items)) == len(items)
    assert all(r.movie.ratings > 0 and r.reasons for r in result.recommendations)
    if method != "correlation":
        assert len(items) == 4


def test_recommendations_stay_in_the_same_taste_group(recommender):
    result = recommender.recommend(item_of(recommender, "the shining"))
    assert all("Horror" in r.movie.genres for r in result.recommendations)


def test_reasons_quote_real_counts(recommender, data):
    seed = item_of(recommender, "toy story")
    entry = recommender.recommend(seed, method="item_knn").recommendations[0]
    liked = data.ratings[data.ratings["rating"] >= 4]
    fans = set(liked[liked["movieId"] == 1]["userId"])
    movie_id = recommender.movies["movieId"].iat[entry.movie.item]
    both = len(fans & set(liked[liked["movieId"] == movie_id]["userId"]))
    assert f"{both} of the {len(fans)} people who liked Toy Story" in entry.reasons[0]
    assert any(reason.startswith("Shares genres") for reason in entry.reasons)


def test_rarely_rated_titles_fall_back_to_content(recommender):
    result = recommender.recommend(item_of(recommender, "obscure cartoon"))
    assert "only 1 rating" in result.notes[0]
    assert all("Animation" in r.movie.genres for r in result.recommendations)
    assert all("people who liked" not in " ".join(r.reasons) for r in result.recommendations)


def test_title_with_no_ratings_or_genres_shows_popular_movies(recommender):
    result = recommender.recommend(item_of(recommender, "nobody saw this"))
    assert result.seed.ratings == 0 and result.seed.average is None
    assert len(result.recommendations) == 4
    assert any("popular" in note for note in result.notes)


def test_correlation_explains_when_it_has_nothing(recommender):
    strict = MovieRecommender.__new__(MovieRecommender)
    strict.__dict__.update(recommender.__dict__)
    strict.settings = {**SETTINGS, "correlation": {"min_ratings": 999, "min_overlap": 2}}
    strict._models = {}
    result = strict.recommend(0, method="correlation")
    assert result.recommendations == []
    assert "correlation method" in result.notes[0]


def test_info_links_to_imdb(recommender):
    info = recommender.info(item_of(recommender, "toy story"))
    assert info.imdb_url == "https://www.imdb.com/title/tt0000001/"
    assert 1 <= info.average <= 5


def test_unknown_method_is_rejected(recommender):
    with pytest.raises(ValueError):
        recommender.recommend(0, method="nope")


def test_settings_come_from_the_evaluation_results(tmp_path):
    assert load_settings(tmp_path / "missing.json") == DEFAULT_SETTINGS
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"single_title": {"chosen": {"popularity": {"count": "rated"}}}}))
    settings = load_settings(path)
    assert settings["popularity"] == {"count": "rated"}
    assert settings["als"] == DEFAULT_SETTINGS["als"]
