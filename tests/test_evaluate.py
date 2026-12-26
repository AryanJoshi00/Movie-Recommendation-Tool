import json

import numpy as np
import pandas as pd
import pytest

from movierec.dataset import Indexer, temporal_split
from movierec.evaluate import (
    BLEND_PARTS,
    PROTOCOLS,
    blend_weights,
    build_cases,
    default_grid,
    expand,
    markdown_table,
    run,
    write_outputs,
)

GRID = {
    "popularity": {"count": ["liked"]},
    "correlation": {"min_ratings": [2], "min_overlap": [2]},
    "item_knn": {"weighting": ["liked"], "shrink": [1.0], "neighbours": [0]},
    "als": {"factors": [4], "reg": [1.0], "alpha": [5.0], "feedback": ["liked"]},
    "content": {"tag_weight": [1.0], "year_scale": [15.0]},
}


@pytest.fixture(scope="module")
def outcome(data):
    return run(data, grid=GRID, log=lambda message: None)


def test_blend_weights_sum_to_one():
    weightings = list(blend_weights(("a", "b", "c"), step=0.5))
    assert len(weightings) == 6
    assert all(sum(w.values()) == pytest.approx(1) for w in weightings)


def test_grid_without_tags_skips_tag_weights():
    assert default_grid(has_tags=False)["content"]["tag_weight"] == [0.0]
    assert len(list(expand({"a": [1, 2], "b": [3]}))) == 2


def test_cases_use_history_for_seeds_and_the_future_for_hits(data):
    indexer = Indexer(data)
    train, val, _ = temporal_split(data.ratings)
    fitted = indexer.train_data(train)
    cases = build_cases(fitted, indexer.matrix(val))
    assert cases.relevant.multiply(cases.seen).nnz == 0
    for owner, item in zip(cases.seed_owner, cases.seed_item, strict=True):
        assert fitted.liked[cases.users[owner], item] == 1
    assert np.bincount(cases.seed_owner).max() <= 3


def test_results_report_every_model_under_both_protocols(outcome):
    results, trials = outcome
    for protocol in PROTOCOLS:
        section = results[protocol]
        assert set(section["test"]) == {*GRID, "hybrid", "hybrid_similar"}
        assert section["chosen"]["hybrid_similar"]["popularity"] == 0
        assert section["chosen"]["hybrid_similar"]["content"] >= 0.4
        assert set(section["chosen"]["hybrid"]) == set(BLEND_PARTS)
        for metrics in section["test"].values():
            assert all(0 <= value <= 1 for value in metrics.values())
        interval = section["ndcg@10_differences"]["hybrid_minus_popularity"]
        assert interval["low"] <= interval["mean"] <= interval["high"]
    assert {t["protocol"] for t in trials} == set(PROTOCOLS)


def test_personal_models_beat_popularity_when_tastes_are_clear_cut(outcome):
    test = outcome[0]["user_history"]["test"]
    assert test["item_knn"]["ndcg@10"] > test["popularity"]["ndcg@10"]


def test_outputs_are_written(outcome, tmp_path):
    results, trials = outcome
    write_outputs(results, trials, tmp_path)
    saved = json.loads((tmp_path / "ml-latest-small.json").read_text(encoding="utf-8"))
    assert saved["ratings"]["total"] == results["ratings"]["total"]
    table = pd.read_csv(tmp_path / "ml-latest-small_validation_trials.csv")
    assert len(table) == len(trials)
    assert "Popularity (baseline)" in (tmp_path / "ml-latest-small.md").read_text("utf-8")
    assert markdown_table(results, "single_title").count("\n") == 8
