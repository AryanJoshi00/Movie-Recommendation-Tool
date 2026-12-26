"""Streamlit front end: type a movie, get similar ones with a reason for each."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from movierec.data import load
from movierec.recommender import METHODS, MovieInfo, MovieRecommender
from movierec.search import CONFIDENT, EXACT

RESULTS_DIR = Path(__file__).resolve().parent / "results"
EXAMPLES = ["Toy Story", "The Matrix", "Pulp Fiction", "Godfather", "Inception"]
CARDS_PER_ROW = 4


@st.cache_resource(show_spinner="Loading MovieLens and fitting the models (first run only)...")
def get_recommender() -> MovieRecommender:
    recommender = MovieRecommender(load("ml-latest-small"))
    recommender.model("hybrid_similar")
    return recommender


def escape(text: str) -> str:
    """Show dataset text literally inside Markdown (titles contain * and [ ])."""
    return re.sub(r"([\\`*_\[\]<>#$~|])", r"\\\1", text)


def set_query(text: str) -> None:
    st.session_state["query"] = text


def describe(movie: MovieInfo) -> str:
    parts = [", ".join(movie.genres) or "No genres listed"]
    if movie.average is None:
        parts.append("no ratings")
    else:
        parts.append(f"{movie.average:.1f}★ from {movie.ratings} rating(s)")
    return " · ".join(parts)


def pick_movie(recommender: MovieRecommender, query: str) -> int | None:
    """Turn typed text into one movie, asking the user when it is unclear."""
    matches = recommender.index.search(query)
    if not matches:
        st.error(f"No movie matches “{escape(query)}”. Check the spelling, or try one of these:")
        popular = recommender.popular()
        for start in range(0, len(popular), 3):
            for column, movie in zip(st.columns(3), popular[start : start + 3], strict=False):
                column.button(movie.title, on_click=set_query, args=(movie.title,), width="stretch")
        return None

    best = matches[0]
    labels = {m.item: m.title for m in matches}
    unsure = best.score < CONFIDENT
    if unsure:
        # A weak match is only offered; nothing is recommended until it is picked.
        st.warning("Not sure which movie you mean. Pick one, or check the spelling.")
    elif best.score < EXACT:
        st.info(f"Showing results for **{escape(best.title)}**.")
    if len(matches) == 1 and not unsure:
        return best.item
    return st.selectbox(
        "Did you mean" if unsure else "Other titles that match",
        options=list(labels),
        index=None if unsure else 0,
        format_func=labels.get,
        placeholder="Choose a title",
        key=f"match::{query}",
    )


def show_recommendations(recommender: MovieRecommender, item: int, k: int, method: str) -> None:
    result = recommender.recommend(item, k=k, method=method)
    seed = result.seed
    st.subheader(f"If you liked {escape(seed.title)}")
    st.caption(escape(describe(seed)))
    for note in result.notes:
        st.info(note)

    recommendations = result.recommendations
    for start in range(0, len(recommendations), CARDS_PER_ROW):
        columns = st.columns(CARDS_PER_ROW)
        for column, entry in zip(
            columns, recommendations[start : start + CARDS_PER_ROW], strict=False
        ):
            with column, st.container(border=True, height="stretch"):
                st.markdown(f"**{escape(entry.movie.title)}**")
                st.caption(escape(describe(entry.movie)))
                st.markdown("\n".join(f"- {escape(r)}" for r in entry.reasons))
                if entry.movie.imdb_url:
                    st.markdown(f"[IMDb]({entry.movie.imdb_url})")


def recommend_tab(recommender: MovieRecommender, k: int, method: str) -> None:
    query = st.text_input(
        "Movie title",
        key="query",
        placeholder="e.g. Toy Story (typos are fine)",
        max_chars=100,
    )
    for column, example in zip(st.columns(len(EXAMPLES)), EXAMPLES, strict=True):
        column.button(example, on_click=set_query, args=(example,), width="stretch")

    if not query.strip():
        st.write("Type a movie title, or pick an example, to get recommendations.")
        return
    item = pick_movie(recommender, query)
    if item is not None:
        show_recommendations(recommender, item, k, method)


def evaluation_tab() -> None:
    st.markdown(
        "Each user's ratings are split by time. Models learn from the oldest 70%, are tuned "
        "on the next 10% and are scored **once** on the newest 20%. A hit is a movie the user "
        "later rated 4 stars or more. **Single title** mirrors this app (one liked movie in); "
        "**Whole history** uses everything the user liked."
    )
    st.markdown(
        "The default **Similar movies** mode is not the most accurate predictor. Recommending "
        "popular films predicts the next watch better, but gives nearly the same list for every "
        "title. **Genre match** is the average overlap between the genres of the title typed in "
        "and of each recommendation."
    )
    found = False
    for dataset in ("ml-latest-small", "ml-1m"):
        path = RESULTS_DIR / f"{dataset}.json"
        if not path.exists():
            continue
        found = True
        results = json.loads(path.read_text(encoding="utf-8"))
        st.subheader(f"{dataset}: {results['ratings']['total']:,} ratings")
        for protocol, label, k in (
            ("single_title", "Single title", 4),
            ("user_history", "Whole history", 10),
        ):
            test = results[protocol]["test"]
            rows = []
            for name, values in test.items():
                row = {
                    "Model": METHODS[name],
                    f"Precision@{k}": f"{values[f'precision@{k}']:.4f}",
                    f"Recall@{k}": f"{values[f'recall@{k}']:.4f}",
                    f"NDCG@{k}": f"{values[f'ndcg@{k}']:.4f}",
                    f"Coverage@{k}": f"{values[f'coverage@{k}']:.1%}",
                }
                if f"genre_match@{k}" in values:
                    row[f"Genre match@{k}"] = f"{values[f'genre_match@{k}']:.0%}"
                rows.append(row)
            table = pd.DataFrame(rows)
            st.markdown(f"**{label}** ({results[protocol]['users']:,} users)")
            st.dataframe(table, hide_index=True, width="stretch")
    if not found:
        st.write("Run `python -m movierec.evaluate` to produce the results.")


def main() -> None:
    st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")
    st.title("🎬 Movie Recommender")
    st.caption("Item-to-item recommendations learned from MovieLens ratings.")

    with st.sidebar:
        st.header("Settings")
        method = st.selectbox("Method", list(METHODS), format_func=METHODS.get)
        k = st.slider("Number of recommendations", 4, 12, 4)
        st.caption(
            "Data: [MovieLens](https://grouplens.org/datasets/movielens/) "
            "latest-small (GroupLens, University of Minnesota), used for non-commercial "
            "purposes. GroupLens does not endorse this app."
        )

    try:
        recommender = get_recommender()
    except OSError as error:
        st.error(f"Could not download the MovieLens data: {error}")
        return

    if "query" not in st.session_state:
        st.session_state["query"] = st.query_params.get("movie", "")[:100]

    recommend, evaluation = st.tabs(["Recommend", "How well does it work?"])
    with recommend:
        recommend_tab(recommender, k, method)
    with evaluation:
        evaluation_tab()


main()
