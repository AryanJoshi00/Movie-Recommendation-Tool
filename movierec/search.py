"""Fuzzy movie title search that copes with typos and MovieLens title quirks.

MovieLens writes titles as ``Matrix, The (1999)`` and keeps alternative names
in brackets, so each movie is indexed under several normalised aliases.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import YEAR_PATTERN

ARTICLES = ("the", "a", "an", "le", "la", "les", "der", "die", "das", "il", "el", "los", "las")
TRAILING_ARTICLE = re.compile(rf"^(.*),\s*({'|'.join(ARTICLES)}|l')$", re.IGNORECASE)
# "v", "x" and "i" are left alone: they are usually words ("X-Men", "I, Robot").
ROMAN = {"ii": "2", "iii": "3", "iv": "4", "vi": "6", "vii": "7", "viii": "8", "ix": "9"}

EXACT = 1.0
CONFIDENT = 0.75  # show results straight away
PLAUSIBLE = 0.45  # offer as "did you mean"
CANDIDATES = 200


def move_article(name: str) -> str:
    """'Matrix, The' -> 'The Matrix'."""
    match = TRAILING_ARTICLE.match(name.strip())
    if not match:
        return name.strip()
    rest, article = match.groups()
    joiner = "" if article.endswith("'") else " "
    return f"{article}{joiner}{rest}"


def display_title(title: str) -> str:
    """Readable form of a MovieLens title, keeping the year."""
    year = YEAR_PATTERN.search(title)
    name = title[: year.start()].strip() if year else title.strip()
    main, bracket, rest = name.partition(" (")
    shown = move_article(main) + (bracket + rest if bracket else "")
    return f"{shown} {year.group(0).strip()}" if year else shown


def normalise(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()
    text = text.replace("&", " and ").replace("'", "").replace("’", "")
    words = re.sub(r"[^\w]+|_", " ", text).split()
    return " ".join(ROMAN.get(word, word) for word in words)


def aliases(title: str) -> list[str]:
    """All normalised names a movie can be searched by."""
    name = YEAR_PATTERN.sub("", title).strip()
    bracketed = re.findall(r"\(([^()]*)\)", name)
    names = [re.sub(r"\([^()]*\)", " ", name)]
    names += [re.sub(r"^\s*a\.?k\.?a\.?\s*", "", extra, flags=re.IGNORECASE) for extra in bracketed]

    found: list[str] = []
    for raw in names:
        full = normalise(move_article(raw))
        first, _, rest = full.partition(" ")
        bare = rest if first in ARTICLES and rest else full
        found += [alias for alias in (full, bare) if alias and alias not in found]
    return found


def split_year(query: str) -> tuple[str, int | None]:
    """Pull a release year out of 'Heat (1995)' or 'heat 1995'."""
    match = re.search(r"^(.*\S)\s*\(\s*((?:18|19|20)\d\d)\s*\)\s*$", query) or re.search(
        r"^(.*\S)\s+((?:18|19|20)\d\d)\s*$", query
    )
    if not match:
        return query, None
    return match.group(1), int(match.group(2))


def similarity(query: str, alias: str, cosine: float) -> float:
    """Score in [0, 1] of how likely ``query`` means ``alias`` (both normalised)."""
    if query == alias:
        return EXACT
    if alias.startswith(query + " "):
        # Flat on purpose: "star wars" should rank by popularity, not by length.
        score = 0.85
    elif f" {query} " in f" {alias} ":
        score = 0.70 + 0.15 * len(query) / len(alias)
    else:
        ratio = SequenceMatcher(None, query, alias, autojunk=False).ratio()
        score = min(0.6 * ratio + 0.4 * cosine, 0.95)
    # "Toy Story 3" should not quietly become "Toy Story".
    if {w for w in query.split() if w.isdigit()} - set(alias.split()):
        score *= 0.8
    return score


@dataclass(frozen=True)
class Match:
    item: int  # row in the movies table
    title: str
    score: float


class TitleIndex:
    def __init__(self, titles: list[str], years: list[int | None], popularity: np.ndarray) -> None:
        self.titles = [display_title(t) for t in titles]
        self.years = years
        self.popularity = np.asarray(popularity)
        self.alias_text: list[str] = []
        self.alias_item: list[int] = []
        for item, title in enumerate(titles):
            for alias in aliases(title):
                self.alias_text.append(alias)
                self.alias_item.append(item)
        self.vectoriser = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3))
        self.alias_vectors = self.vectoriser.fit_transform(self.alias_text)

    def _score(self, query: str) -> dict[int, float]:
        cosines = (self.alias_vectors @ self.vectoriser.transform([query]).T).toarray().ravel()
        count = min(CANDIDATES, len(cosines))
        candidates = set(np.argpartition(-cosines, count - 1)[:count].tolist())
        # Short queries ("up", "heat") are exact or prefix matches that n-gram
        # ranking can bury, so collect those directly.
        candidates.update(
            row
            for row, alias in enumerate(self.alias_text)
            if alias == query or alias.startswith(query + " ")
        )
        best: dict[int, float] = {}
        for row in candidates:
            item = self.alias_item[row]
            score = similarity(query, self.alias_text[row], float(cosines[row]))
            best[item] = max(score, best.get(item, 0.0))
        return best

    def search(self, query: str, limit: int = 8) -> list[Match]:
        """Best matches first; ties go to the better known movie."""
        cleaned = normalise(move_article(query))
        if not cleaned:
            return []
        scores = self._score(cleaned)
        # "the" or a single letter would prefix-match half the catalogue.
        if len(cleaned) < 2 or cleaned in ARTICLES:
            scores = {item: score for item, score in scores.items() if score == EXACT}

        stem, year = split_year(query.strip())
        stem = normalise(move_article(stem))
        if year is not None and stem:
            # The number may be a year or part of the title ("Blade Runner
            # 2049"), so keep whichever reading scores better.
            for item, score in self._score(stem).items():
                adjusted = score if self.years[item] == year else score * 0.85
                scores[item] = max(adjusted, scores.get(item, 0.0))

        ranked = sorted(
            (item for item, score in scores.items() if score >= PLAUSIBLE),
            key=lambda item: (-round(scores[item], 2), -self.popularity[item], item),
        )
        matches: dict[str, Match] = {}
        for item in ranked:
            # The dataset lists a few films twice; keep the better rated entry.
            matches.setdefault(self.titles[item], Match(item, self.titles[item], scores[item]))
        return list(matches.values())[:limit]
