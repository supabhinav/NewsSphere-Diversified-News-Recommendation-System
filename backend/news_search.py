"""
Search over the live news, one result per story (stories.py).

Used by the search page and by the news assistant (assistant.py), which
answers from the stories found here.

A story is searched as one document: all its headlines and descriptions.
Score: TF-IDF cosine with the query, raised a little for recent stories
and for stories covered by several publishers.
"""

import threading

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from . import language
from .display import headline, summary


MIN_SCORE = 0.05
RECENCY_HOURS = 48
RECENCY_WEIGHT = 0.3
PUBLISHER_WEIGHT = 0.05


def story_text(story):
    parts = []

    for article in story.articles:
        parts.append(headline(article))
        parts.append(summary(article))

    return " ".join(part for part in parts if part)


class SearchIndex:
    def __init__(self, stories, now=None):
        self.stories = list(stories)
        self.now = now or pd.Timestamp.now(tz="UTC")
        # Single words found the right story a little more often than
        # words and word pairs (results/search.md).
        self.vectorizer = TfidfVectorizer(
            stop_words=language.STOP_WORDS, token_pattern=language.TOKEN_PATTERN,
            sublinear_tf=True,
        )

        try:
            self.matrix = self.vectorizer.fit_transform(
                story_text(story) for story in self.stories
            )
        except ValueError:  # No stories, or only stop words.
            self.matrix = None

    def boost(self, story):
        recent = 0.0

        if story.last is not None:
            age = (self.now - story.last).total_seconds() / 3600
            recent = np.exp(-max(age, 0) / RECENCY_HOURS)

        return (
            1
            + RECENCY_WEIGHT * recent
            + PUBLISHER_WEIGHT * min(len(story.publishers) - 1, 5)
        )

    def search(self, query, limit=10):
        """
        [(story, score), ...], best first.
        """

        if self.matrix is None or not query.strip():
            return []

        similar = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        found = [
            (self.stories[i], float(similar[i] * self.boost(self.stories[i])))
            for i in np.flatnonzero(similar >= MIN_SCORE)
        ]

        return sorted(found, key=lambda pair: -pair[1])[:limit]


_lock = threading.Lock()
_build_lock = threading.Lock()
_cache = {}


def index_for(grouped):
    """
    The index of a stories.Stories object, built once per version of
    the live news.
    """

    with _lock:
        if _cache.get("key") is grouped:
            return _cache["value"]

        previous = _cache.get("value")

    # As stories.current: one builder, the others use the previous index.
    if not _build_lock.acquire(blocking=previous is None):
        return previous

    try:
        with _lock:
            if _cache.get("key") is grouped:
                return _cache["value"]

        index = SearchIndex(grouped.all)

        with _lock:
            _cache["key"] = grouped
            _cache["value"] = index

        return index
    finally:
        _build_lock.release()
