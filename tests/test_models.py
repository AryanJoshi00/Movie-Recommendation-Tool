import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

from movierec.dataset import Indexer, TrainData
from movierec.models import (
    ContentBased,
    Hybrid,
    ImplicitALS,
    ItemKNN,
    PearsonCorrelation,
    Popularity,
)
from movierec.models.als import solve_side
from movierec.models.hybrid import scale_rows
from movierec.models.itemknn import WEIGHTINGS, keep_top

ALL_ITEMS = np.arange(18)
ANIMATION, HORROR = range(0, 8), range(8, 16)


@pytest.fixture(scope="module")
def train(data):
    return Indexer(data).train_data(data.ratings)


def random_train(users=40, items=6) -> TrainData:
    rng = np.random.default_rng(3)
    dense = rng.integers(1, 11, (users, items)) / 2 * (rng.random((users, items)) < 0.7)
    movies = pd.DataFrame(
        {"movieId": range(items), "genres": [["Drama"]] * items, "year": [2000] * items}
    )
    tags = pd.DataFrame(columns=["userId", "movieId", "tag", "timestamp"])
    return TrainData(ratings=sparse.csr_matrix(dense), movies=movies, tags=tags)


def test_correlation_matches_pandas():
    train = random_train()
    scores = PearsonCorrelation(min_ratings=1, min_overlap=2).fit(train).item_scores(np.arange(6))
    frame = pd.DataFrame(train.ratings.toarray()).replace(0.0, np.nan)
    expected = frame.corr(min_periods=2).to_numpy(copy=True)
    np.fill_diagonal(expected, 0.0)
    np.testing.assert_allclose(scores, np.nan_to_num(expected), atol=1e-5)


def test_correlation_respects_the_popularity_filter():
    train = random_train()
    model = PearsonCorrelation(min_ratings=10_000).fit(train)
    assert not model.item_scores(np.arange(6)).any()


def test_item_knn_is_plain_cosine_without_shrinkage():
    train = random_train()
    scores = ItemKNN("rated", shrink=0, neighbours=0).fit(train).item_scores(np.arange(6))
    expected = cosine_similarity(train.rated.T)
    np.fill_diagonal(expected, 0.0)
    np.testing.assert_allclose(scores, expected, atol=1e-6)


def test_shrinkage_lowers_scores_backed_by_few_users():
    train = random_train()
    plain = ItemKNN(shrink=0, neighbours=0).fit(train).item_scores(np.array([0]))
    shrunk = ItemKNN(shrink=50, neighbours=0).fit(train).item_scores(np.array([0]))
    assert (shrunk[0, 1:] < plain[0, 1:]).all()


@pytest.mark.parametrize("weighting", WEIGHTINGS)
def test_every_weighting_produces_finite_scores(train, weighting):
    scores = ItemKNN(weighting=weighting).fit(train).item_scores(ALL_ITEMS)
    assert scores.shape == (18, 18)
    assert np.isfinite(scores).all()


def test_keep_top():
    row = np.array([[0.1, 0.5, 0.3, 0.9]])
    assert keep_top(row, 2).tolist() == [[0.0, 0.5, 0.0, 0.9]]
    assert keep_top(row, 0) is row


def test_als_step_solves_the_weighted_least_squares_problem():
    """Compare the shortcut with the textbook formula using a full confidence matrix."""
    rng = np.random.default_rng(1)
    interactions = sparse.csr_matrix((rng.random((5, 8)) < 0.4).astype(float))
    fixed = rng.random((8, 3))
    reg, alpha = 0.7, 12.0
    solved = solve_side(interactions, fixed, reg, alpha)
    for row in range(5):
        preference = interactions[row].toarray().ravel()
        if not preference.any():
            assert not solved[row].any()
            continue
        confidence = np.diag(1 + alpha * preference)
        lhs = fixed.T @ confidence @ fixed + reg * np.eye(3)
        expected = np.linalg.solve(lhs, fixed.T @ confidence @ preference)
        np.testing.assert_allclose(solved[row], expected)


@pytest.mark.parametrize(
    "model",
    [
        PearsonCorrelation(min_ratings=2, min_overlap=2),
        ItemKNN("liked", shrink=1),
        ImplicitALS(factors=4, iterations=10, feedback="liked"),
        ContentBased(),
    ],
    ids=lambda m: m.name,
)
def test_similar_movies_come_from_the_same_group(train, model):
    scores = model.fit(train).item_scores(np.array([0, 8]))  # Toy Story, The Shining
    assert scores[0, ANIMATION].max() > scores[0, HORROR].max()
    assert scores[1, HORROR].max() > scores[1, ANIMATION].max()
    assert scores[0, 0] == 0 and scores[1, 8] == 0, "a movie must not recommend itself"


def test_content_covers_movies_nobody_rated_or_tagged(train):
    scores = ContentBased().fit(train).item_scores(np.array([16]))  # one rating only
    assert scores[0, ANIMATION].min() > 0
    assert not scores[0, HORROR].any()


def test_user_scores_favour_the_users_taste(train):
    model = ItemKNN("liked", shrink=1).fit(train)
    scores = model.user_scores(np.array([0, 20]))
    assert scores[0, ANIMATION].mean() > scores[0, HORROR].mean()
    assert scores[1, HORROR].mean() > scores[1, ANIMATION].mean()


def test_users_without_likes_fall_back_to_what_they_rated():
    train = random_train()
    train.ratings.data[:] = 2.0
    scores = ItemKNN(shrink=0, neighbours=0).fit(train).user_scores(np.arange(3))
    assert scores.max() > 0


def test_popularity_ranks_by_like_count(train):
    scores = Popularity().fit(train).item_scores(np.array([0]))
    np.testing.assert_array_equal(scores[0], train.like_counts)


def test_hybrid_is_the_weighted_sum_of_scaled_parts(train):
    parts = {"popularity": Popularity(), "content": ContentBased()}
    model = Hybrid(parts, {"popularity": 0.25, "content": 0.75}).fit(train)
    scores = model.item_scores(np.array([0]))
    expected = 0.25 * scale_rows(parts["popularity"].item_scores(np.array([0]))) + (
        0.75 * scale_rows(parts["content"].item_scores(np.array([0])))
    )
    expected[0, 0] = 0
    np.testing.assert_allclose(scores, expected, rtol=1e-6)


def test_scale_rows_drops_negatives_and_handles_empty_rows():
    scaled = scale_rows(np.array([[-1.0, 2.0, 4.0], [0.0, 0.0, 0.0]]))
    assert scaled.tolist() == [[0.0, 0.5, 1.0], [0.0, 0.0, 0.0]]


@pytest.mark.parametrize(
    "build",
    [
        lambda: ItemKNN(weighting="nope"),
        lambda: ImplicitALS(feedback="nope"),
        lambda: Popularity(count="nope"),
        lambda: Hybrid({}, {"nope": 1.0}),
    ],
)
def test_bad_settings_are_rejected(build):
    with pytest.raises(ValueError):
        build()
