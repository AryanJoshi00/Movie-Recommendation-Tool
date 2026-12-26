"""Offline evaluation: tune on validation, report once on test.

Two protocols:

* ``user_history``: recommend from everything a user has liked so far (the
  usual top-N benchmark).
* ``single_title``: recommend from one liked movie only, which is what the app
  does.

Two hybrids are tuned. ``hybrid`` takes whatever blend predicts best.
``hybrid_similar`` must ignore popularity and give genres, tags and year at
least 40% of the weight, so its picks stay on the subject of the movie asked
about. ``genre_match`` (single title only) measures how far they do.

In both protocols, a hit is a movie the user rated 4 stars or more *later in time* than
everything the model learned from.

Run with ``python -m movierec.evaluate --dataset ml-latest-small``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .data import DATASETS, MovieData, load
from .dataset import LIKE_THRESHOLD, Indexer, TrainData, temporal_split
from .metrics import bootstrap_difference, coverage, genre_overlap, per_case_metrics, top_k
from .models import (
    ContentBased,
    ImplicitALS,
    ItemKNN,
    PearsonCorrelation,
    Popularity,
    Recommender,
)
from .models.content import count_matrix
from .models.hybrid import blend, scale_rows

PROTOCOLS = ("user_history", "single_title")
REPORT_K = {"user_history": (10,), "single_title": (4, 10)}
SELECT_K = 10
BATCH = 1024
BLEND_PARTS = ("item_knn", "als", "content", "popularity")
BLEND_STEP = 0.2
HYBRIDS = ("hybrid", "hybrid_similar")
SIMILAR_MIN_CONTENT = 0.4
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

MODEL_CLASSES: dict[str, type[Recommender]] = {
    "popularity": Popularity,
    "correlation": PearsonCorrelation,
    "item_knn": ItemKNN,
    "als": ImplicitALS,
    "content": ContentBased,
}

Grid = dict[str, dict[str, list]]


def default_grid(has_tags: bool) -> Grid:
    return {
        "popularity": {"count": ["liked", "rated"]},
        "correlation": {"min_ratings": [5, 20, 50, 100, 200], "min_overlap": [3, 10, 20]},
        "item_knn": {
            "weighting": ["rated", "liked", "bm25", "centred"],
            "shrink": [0.0, 25.0, 100.0],
            "neighbours": [50, 200, 0],
        },
        "als": {
            "factors": [16, 32, 64],
            "reg": [1.0, 10.0],
            "alpha": [1.0, 10.0],
            "feedback": ["rated", "liked"],
        },
        "content": {
            "tag_weight": [0.5, 1.0, 2.0] if has_tags else [0.0],
            "year_scale": [0.0, 5.0, 15.0, 40.0],
        },
    }


def expand(space: dict[str, list]) -> Iterator[dict]:
    for values in itertools.product(*space.values()):
        yield dict(zip(space, values, strict=True))


def blend_weights(parts: tuple[str, ...], step: float = BLEND_STEP) -> Iterator[dict[str, float]]:
    """Every weighting of ``parts`` on a grid with the weights summing to one."""
    steps = round(1 / step)
    for counts in itertools.product(range(steps + 1), repeat=len(parts)):
        if sum(counts) == steps:
            yield {name: count / steps for name, count in zip(parts, counts, strict=True)}


@dataclass
class Cases:
    """The users to evaluate, what they had seen and what they went on to like."""

    users: np.ndarray  # user rows with at least one relevant held-out movie
    seen: sparse.csr_matrix  # (users, items) history, never recommended again
    relevant: sparse.csr_matrix  # (users, items) held-out likes
    seed_owner: np.ndarray  # single_title: position in ``users`` of each seed
    seed_item: np.ndarray  # single_title: the seed movie
    genres: np.ndarray  # (items, genres) boolean

    @property
    def unique_seeds(self) -> np.ndarray:
        return np.unique(self.seed_item)


def build_cases(
    train: TrainData, held_out: sparse.csr_matrix, seeds_per_user: int = 3, seed: int = 0
) -> Cases:
    relevant = held_out.copy()
    relevant.data = (relevant.data >= LIKE_THRESHOLD).astype(np.float64)
    relevant.eliminate_zeros()
    users = np.flatnonzero(np.diff(relevant.indptr) > 0)

    liked = train.liked.tocsr()
    rng = np.random.default_rng(seed)
    owners: list[int] = []
    items: list[int] = []
    for position, user in enumerate(users):
        history = liked.indices[liked.indptr[user] : liked.indptr[user + 1]]
        chosen = rng.choice(history, min(seeds_per_user, len(history)), replace=False)
        owners.extend([position] * len(chosen))
        items.extend(chosen.tolist())

    return Cases(
        users=users,
        seen=train.rated[users].tocsr(),
        relevant=relevant[users].tocsr(),
        seed_owner=np.array(owners, dtype=int),
        seed_item=np.array(items, dtype=int),
        genres=genre_matrix(train),
    )


def genre_matrix(train: TrainData) -> np.ndarray:
    counts, _ = count_matrix(list(train.movies["genres"]))
    return counts.toarray() > 0


def recommend_history(
    scores_for: Callable[[slice], np.ndarray], cases: Cases, allowed: np.ndarray, k: int
) -> np.ndarray:
    batches = []
    for start in range(0, len(cases.users), BATCH):
        rows = slice(start, start + BATCH)
        batches.append(top_k(scores_for(rows), k, exclude=cases.seen[rows], allowed=allowed))
    return np.vstack(batches)


def recommend_single(
    seed_scores: np.ndarray, cases: Cases, allowed: np.ndarray, k: int
) -> np.ndarray:
    """``seed_scores`` has one row per entry of ``cases.unique_seeds``."""
    row_of = np.searchsorted(cases.unique_seeds, cases.seed_item)
    batches = []
    for start in range(0, len(cases.seed_item), BATCH):
        rows = slice(start, start + BATCH)
        scores = seed_scores[row_of[rows]].astype(np.float32)
        scores[np.arange(len(scores)), cases.seed_item[rows]] = -np.inf
        seen = cases.seen[cases.seed_owner[rows]]
        batches.append(top_k(scores, k, exclude=seen, allowed=allowed))
    return np.vstack(batches)


def summarise(
    recommended: np.ndarray, cases: Cases, protocol: str, catalogue_size: int
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Mean metrics and per-user metric arrays for one model's recommendations."""
    summary: dict[str, float] = {}
    per_user: dict[str, np.ndarray] = {}
    for k in REPORT_K[protocol]:
        lists = recommended[:, :k]
        if protocol == "user_history":
            values = per_case_metrics(lists, cases.relevant)
        else:
            raw = per_case_metrics(lists, cases.relevant[cases.seed_owner])
            # Average a user's seeds first so every user counts once.
            owner = pd.Series(cases.seed_owner)
            values = {
                name: pd.Series(array).groupby(owner).mean().to_numpy()
                for name, array in raw.items()
            }
        for name, array in values.items():
            summary[f"{name}@{k}"] = float(array.mean())
            per_user[f"{name}@{k}"] = array
        summary[f"coverage@{k}"] = coverage(lists, catalogue_size)
        if protocol == "single_title":
            overlap = genre_overlap(lists, cases.seed_item, cases.genres)
            summary[f"genre_match@{k}"] = float(
                pd.Series(overlap).groupby(cases.seed_owner).mean().mean()
            )
    return summary, per_user


def evaluate_model(model: Recommender, cases: Cases, protocol: str):
    """Metrics for one fitted model under one protocol."""
    allowed = model.data.rating_counts > 0
    k = max(REPORT_K[protocol])
    if protocol == "user_history":
        recommended = recommend_history(
            lambda rows: model.user_scores(cases.users[rows]), cases, allowed, k
        )
    else:
        recommended = recommend_single(model.item_scores(cases.unique_seeds), cases, allowed, k)
    return summarise(recommended, cases, protocol, int(allowed.sum()))


def evaluate_blends(
    parts: dict[str, Recommender], cases: Cases, protocol: str, weightings: list[dict[str, float]]
):
    """Evaluate several hybrid weightings, computing each part's scores once."""
    reference = next(iter(parts.values())).data
    allowed = reference.rating_counts > 0
    k = max(REPORT_K[protocol])
    if protocol == "user_history":
        scaled = {n: scale_rows(m.user_scores(cases.users)) for n, m in parts.items()}
    else:
        scaled = {n: scale_rows(m.item_scores(cases.unique_seeds)) for n, m in parts.items()}

    for weights in weightings:
        if protocol == "user_history":
            recommended = recommend_history(
                lambda rows, w=weights: blend({n: s[rows] for n, s in scaled.items()}, w),
                cases,
                allowed,
                k,
            )
        else:
            recommended = recommend_single(blend(scaled, weights), cases, allowed, k)
        yield weights, summarise(recommended, cases, protocol, int(allowed.sum()))


def tune(train: TrainData, cases: Cases, grid: Grid, log: Callable[[str], None]):
    """Pick each model's settings and the blend weights by validation NDCG@10."""
    metric = f"ndcg@{SELECT_K}"
    best: dict[str, dict] = {p: {} for p in PROTOCOLS}
    trials: list[dict] = []
    for name, space in grid.items():
        started = time.time()
        for params in expand(space):
            model = MODEL_CLASSES[name](**params).fit(train)
            for protocol in PROTOCOLS:
                summary, _ = evaluate_model(model, cases, protocol)
                score = summary[metric]
                trials.append(
                    {"protocol": protocol, "model": name, "params": params, metric: score}
                )
                if name not in best[protocol] or score > best[protocol][name]["score"]:
                    best[protocol][name] = {"score": score, "params": params}
        log(f"  tuned {name} in {time.time() - started:.0f}s")

    for protocol in PROTOCOLS:
        started = time.time()
        parts = {
            name: MODEL_CLASSES[name](**best[protocol][name]["params"]).fit(train)
            for name in BLEND_PARTS
        }
        weightings = list(blend_weights(BLEND_PARTS))
        for weights, (summary, _) in evaluate_blends(parts, cases, protocol, weightings):
            score = summary[metric]
            trials.append(
                {"protocol": protocol, "model": "hybrid", "params": weights, metric: score}
            )
            on_topic = weights["popularity"] == 0 and weights["content"] >= SIMILAR_MIN_CONTENT
            variants = HYBRIDS if on_topic else ("hybrid",)
            for variant in variants:
                if variant not in best[protocol] or score > best[protocol][variant]["score"]:
                    best[protocol][variant] = {"score": score, "params": weights}
        log(f"  tuned hybrid ({protocol}) in {time.time() - started:.0f}s")
    return best, trials


def test_models(train: TrainData, cases: Cases, best: dict, protocol: str) -> dict:
    """Refit the chosen settings and score them on the held-out test ratings."""
    fitted = {
        name: MODEL_CLASSES[name](**best[protocol][name]["params"]).fit(train)
        for name in MODEL_CLASSES
    }
    metrics: dict[str, dict] = {}
    per_user: dict[str, dict] = {}
    for name, model in fitted.items():
        metrics[name], per_user[name] = evaluate_model(model, cases, protocol)

    parts = {name: fitted[name] for name in BLEND_PARTS}
    weightings = [best[protocol][variant]["params"] for variant in HYBRIDS]
    outcomes = evaluate_blends(parts, cases, protocol, weightings)
    for variant, (_, (summary, values)) in zip(HYBRIDS, outcomes, strict=True):
        metrics[variant], per_user[variant] = summary, values

    key = f"ndcg@{SELECT_K}"
    # The best single model is chosen on validation, never by looking at test.
    single = max(MODEL_CLASSES, key=lambda n: best[protocol][n]["score"])
    pairs = [("hybrid", other) for other in dict.fromkeys([single, "popularity", "correlation"])]
    pairs += [("hybrid_similar", other) for other in ("popularity", "correlation", "hybrid")]
    comparisons = {
        f"{a}_minus_{b}": bootstrap_difference(per_user[a][key], per_user[b][key]) for a, b in pairs
    }
    return {
        "chosen": {name: best[protocol][name]["params"] for name in best[protocol]},
        "validation_ndcg@10": {name: best[protocol][name]["score"] for name in best[protocol]},
        "best_single_model": single,
        "test": metrics,
        "ndcg@10_differences": comparisons,
        "users": int(len(cases.users)),
    }


def run(
    data: MovieData, grid: Grid | None = None, log: Callable[[str], None] = print
) -> tuple[dict, list[dict]]:
    indexer = Indexer(data)
    train, val, test = temporal_split(data.ratings)
    grid = grid or default_grid(has_tags=len(data.tags) > 0)

    log(f"{data.name}: {len(train):,} train / {len(val):,} validation / {len(test):,} test ratings")
    tuning = indexer.train_data(train, held_out=pd.concat([val, test]))
    tuning_cases = build_cases(tuning, indexer.matrix(val))
    best, trials = tune(tuning, tuning_cases, grid, log)

    final = indexer.train_data(pd.concat([train, val]), held_out=test)
    final_cases = build_cases(final, indexer.matrix(test))
    results = {
        "dataset": data.name,
        "ratings": {
            "total": int(len(data.ratings)),
            "train": int(len(train)),
            "validation": int(len(val)),
            "test": int(len(test)),
        },
        "users": int(final.n_users),
        "movies_listed": int(final.n_items),
        "catalogue_at_test": int((final.rating_counts > 0).sum()),
        "like_threshold": LIKE_THRESHOLD,
    }
    for protocol in PROTOCOLS:
        results[protocol] = test_models(final, final_cases, best, protocol)
        log(f"  tested {protocol}")
    return results, trials


def markdown_table(results: dict, protocol: str) -> str:
    """Test metrics for one protocol as a Markdown table."""
    labels = {
        "popularity": "Popularity (baseline)",
        "correlation": "Pearson correlation (original idea)",
        "content": "Content (genres, tags, year)",
        "item_knn": "Item-kNN",
        "als": "Matrix factorisation (ALS)",
        "hybrid_similar": "**Similar movies** (hybrid, app default)",
        "hybrid": "Hybrid, unrestricted",
    }
    metrics = ["precision", "recall", "ndcg", "coverage"]
    if protocol == "single_title":
        metrics.append("genre_match")
    columns = [f"{metric}@{k}" for k in REPORT_K[protocol] for metric in metrics]
    names = [c.replace("ndcg", "NDCG").replace("genre_match", "genre match") for c in columns]
    header = "| Model | " + " | ".join(names) + " |"
    divider = "|---|" + "---:|" * len(columns)
    rows = []
    for name, label in labels.items():
        values = results[protocol]["test"][name]
        cells = [
            f"{values[c]:.1%}" if c.startswith(("coverage", "genre")) else f"{values[c]:.4f}"
            for c in columns
        ]
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join([header, divider, *rows])


def write_outputs(results: dict, trials: list[dict], folder: Path = RESULTS_DIR) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    name = results["dataset"]
    (folder / f"{name}.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    table = pd.DataFrame(trials)
    table["params"] = table["params"].map(lambda p: json.dumps(p, sort_keys=True))
    table.to_csv(folder / f"{name}_validation_trials.csv", index=False, float_format="%.5f")
    report = [f"# Test results: {name}", ""]
    for protocol in PROTOCOLS:
        report += [f"## {protocol}", "", markdown_table(results, protocol), ""]
    (folder / f"{name}.md").write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune and evaluate the recommenders.")
    parser.add_argument("--dataset", default="ml-latest-small", choices=sorted(DATASETS))
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    results, trials = run(load(args.dataset), log=lambda m: print(m, flush=True))
    write_outputs(results, trials, args.output)
    for protocol in PROTOCOLS:
        print(f"\n{protocol}\n{markdown_table(results, protocol)}")


if __name__ == "__main__":
    main()
