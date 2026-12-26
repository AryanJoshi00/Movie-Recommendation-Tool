"""Drive the Streamlit app headlessly against the tiny dataset."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


@pytest.fixture
def app(data_root, monkeypatch):
    monkeypatch.setenv("MOVIEREC_DATA_DIR", str(data_root))
    st.cache_resource.clear()
    yield AppTest.from_file(APP, default_timeout=60).run()
    st.cache_resource.clear()


def text_of(app):
    elements = [*app.markdown, *app.subheader, *app.caption, *app.info, *app.warning, *app.error]
    return "\n".join(str(element.value) for element in elements)


def search(app, query):
    app.text_input(key="query").input(query).run()
    assert not app.exception, app.exception
    return text_of(app)


def test_starts_with_a_prompt(app):
    assert not app.exception
    assert "Type a movie title" in text_of(app)


def test_a_typo_still_gives_four_recommendations_with_reasons(app):
    page = search(app, "toy stroy")
    assert "Showing results for **Toy Story (1995)**" in page
    assert "If you liked Toy Story (1995)" in page
    assert page.count("IMDb") == 4
    assert "Shares genres: Animation, Comedy." in page


def test_unknown_title_shows_an_error_and_suggestions(app):
    page = search(app, "qzxvkjw")
    assert "No movie matches" in page
    assert "If you liked" not in page


def test_a_weak_match_is_offered_but_not_assumed(app):
    page = search(app, "toy sxxry qq")
    assert "Not sure which movie you mean" in page
    assert "If you liked" not in page
    app.main.selectbox[0].set_value(0).run()  # row 0 of the fixture: Toy Story
    assert "If you liked" in text_of(app)


def test_typed_markdown_is_shown_literally(app):
    assert r"\*\*zzqx\*\*" in search(app, "**zzqx**")


def test_rarely_rated_title_is_explained(app):
    assert "too few to compare viewing behaviour" in search(app, "obscure cartoon")


def test_example_button_and_settings(app):
    app.sidebar.selectbox[0].set_value("content")
    app.sidebar.slider[0].set_value(6)
    next(b for b in app.button if b.label == "Toy Story").click().run()
    assert not app.exception
    assert text_of(app).count("IMDb") == 6


@pytest.mark.parametrize("query", ["<script>alert(1)</script>", "**bold** [x](y)", "💥" * 40, "  "])
def test_hostile_input_does_not_break_the_page(app, query):
    search(app, query)
