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
STYLES = Path(__file__).resolve().parent / "assets" / "app.css"
EXAMPLES = ["Toy Story", "The Matrix", "Pulp Fiction", "Godfather", "Inception"]


@st.cache_resource(show_spinner="Loading MovieLens and fitting the models (first run only)…")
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
    """Markdown with the genres on one line and the rating record on the next."""
    genres = escape(", ".join(movie.genres) or "No genres listed")
    if movie.average is None:
        return f"{genres}  \nNo ratings"
    noun = "rating" if movie.ratings == 1 else "ratings"
    return f"{genres}  \nAverage {movie.average:.1f} of 5 from {movie.ratings:,} {noun}"


def pick_movie(recommender: MovieRecommender, query: str) -> int | None:
    """Turn typed text into one movie, asking the user when it is unclear."""
    matches = recommender.index.search(query)
    if not matches:
        st.error(f"No movie matches “{escape(query)}”. Check the spelling, or try one of these:")
        with st.container(horizontal=True):
            for movie in recommender.popular():
                st.button(movie.title, on_click=set_query, args=(movie.title,))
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
    with st.container(key="seed"):
        st.subheader(f"If you liked {escape(seed.title)}")
        st.caption(describe(seed))
    for note in result.notes:
        st.info(note)

    # A ranked list rather than a grid of cards, so each reason gets a readable line length.
    for rank, entry in enumerate(result.recommendations):
        with st.container(key=f"pick-{rank}"):
            about, why = st.columns([2, 3], gap="medium")
            with about:
                st.markdown(f"**{escape(entry.movie.title)}**")
                st.caption(describe(entry.movie))
                if entry.movie.imdb_url:
                    st.markdown(f"[IMDb]({entry.movie.imdb_url})")
            why.markdown("\n".join(f"- {escape(r)}" for r in entry.reasons))


def recommend_tab(recommender: MovieRecommender, k: int, method: str) -> None:
    query = st.text_input(
        "Movie title",
        key="query",
        placeholder="e.g. Toy Story (typos are fine)",
        max_chars=100,
    )
    with st.container(horizontal=True):
        for example in EXAMPLES:
            st.button(example, on_click=set_query, args=(example,))

    if not query.strip():
        st.write("Type a movie title, or pick an example, to get recommendations.")
        return
    item = pick_movie(recommender, query)
    if item is not None:
        show_recommendations(recommender, item, k, method)


def evaluation_tab() -> None:
    method = st.container(key="method")
    method.markdown(
        "Each user's ratings are split by time. Models learn from the oldest 70%, are tuned "
        "on the next 10% and are scored **once** on the newest 20%. A hit is a movie the user "
        "later rated 4 stars or more. **Single title** mirrors this app (one liked movie in); "
        "**Whole history** uses everything the user liked."
    )
    method.markdown(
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
                    f"Precision@{k}": values[f"precision@{k}"],
                    f"Recall@{k}": values[f"recall@{k}"],
                    f"NDCG@{k}": values[f"ndcg@{k}"],
                    f"Coverage@{k}": 100 * values[f"coverage@{k}"],
                }
                if f"genre_match@{k}" in values:
                    row[f"Genre match@{k}"] = 100 * values[f"genre_match@{k}"]
                rows.append(row)
            table = pd.DataFrame(rows)
            # Numbers stay numbers, so they line up on the right and sort correctly.
            formats = {"Precision": "%.4f", "Recall": "%.4f", "NDCG": "%.4f"}
            formats |= {"Coverage": "%.1f%%", "Genre match": "%.0f%%"}
            columns = {
                name: st.column_config.NumberColumn(format=formats[name.split("@")[0]])
                for name in table.columns[1:]
            }
            st.markdown(f"**{label}** ({results[protocol]['users']:,} users)")
            st.dataframe(table, hide_index=True, width="stretch", column_config=columns)
    if not found:
        st.write("Run `python -m movierec.evaluate` to produce the results.")


def main() -> None:
    st.set_page_config(page_title="Movie Recommender", page_icon=":material/movie:", layout="wide")
    st.html(STYLES)
    st.title("Movie Recommender")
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
