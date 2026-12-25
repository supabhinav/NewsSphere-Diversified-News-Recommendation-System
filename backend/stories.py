"""
Stories: live articles from different publishers about the same event.

Used for duplicate detection (one card per story in the lists), story
pages that follow an event and compare its coverage, topic trends and
the daily digest.

Two headlines are about the same event when they are similar both in
their words (TF-IDF) and in the recommender's article vectors, and were
published close together. Articles are grouped by average-linkage
clustering on that similarity. The weight and threshold were chosen on
labelled Google News story clusters: see evaluation/stories.py and
results/stories.md. Hindi headlines are grouped on their own, by words
alone, with their own threshold (evaluation/hindi.py, results/hindi.md).
"""

import hashlib
import re
import threading
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer

from . import language
from .display import headline


# Chosen on the validation half of the labelled clusters. With the RoBERTa
# vectors 0.7 and 0.3 do equally well there (F1 0.622).
TEXT_WEIGHT = 0.8
THRESHOLD = 0.25
# For words alone, in Hindi: their similarities are lower. The labelled
# clusters prefer 0.125, but they have no articles that belong to no story.
# Below 0.2, unrelated headlines of the live feed were grouped.
HINDI_THRESHOLD = 0.2
# Reports of one event further apart than this are separate stories.
WINDOW_HOURS = 72

WORD = re.compile(
    r"[a-z0-9\u0900-\u0963\u0966-\u097F][a-z0-9'\u0900-\u0963\u0966-\u097F-]*"
    r"[a-z0-9\u0900-\u0963\u0966-\u097F]|[a-z0-9]"
)
# English sentences end with . ! ?, Hindi ones with a danda (।).
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'‘“])|(?<=\u0964)\s*")


# ============================================================
# SIMILARITY AND GROUPING
# ============================================================

def text_similarity(titles):
    """
    Cosine similarity of TF-IDF word vectors (single words did better
    than word pairs on the validation half).
    """

    vectorizer = TfidfVectorizer(
        stop_words=language.STOP_WORDS, token_pattern=language.TOKEN_PATTERN,
        sublinear_tf=True,
    )

    try:
        vectors = vectorizer.fit_transform(titles)
    except ValueError:  # Only stop words.
        return np.eye(len(titles))

    return (vectors @ vectors.T).toarray()


def vector_similarity(vectors):
    """
    Cosine similarity after removing the mean, which all article vectors
    share and which would make every pair look similar.
    """

    vectors = np.asarray(vectors, dtype=np.float32)
    vectors = vectors - vectors.mean(axis=0)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
    return vectors @ vectors.T


def similarity(titles, vectors=None, text_weight=TEXT_WEIGHT, english=None):
    """
    Args:
        english: Boolean per title. The article vectors come from an
            English model, so they are only used between English titles;
            other pairs are compared by their words alone.
    """

    words_only = text_similarity(titles)

    if vectors is None or len(titles) <= 2:
        return words_only

    combined = (
        text_weight * words_only
        + (1 - text_weight) * vector_similarity(vectors)
    )

    if english is None:
        return combined

    english = np.asarray(english, dtype=bool)
    return np.where(english[:, None] & english[None, :], combined, words_only)


def group(similar, threshold=THRESHOLD, hours=None, window=WINDOW_HOURS):
    """
    Cluster labels for a similarity matrix.

    Args:
        hours: Publication time of each article in hours. Articles
            further apart than `window` are never grouped.
    """

    if len(similar) < 2:
        return np.zeros(len(similar), dtype=int)

    distance = np.clip(1 - similar, 0, 2)

    if hours is not None:
        hours = np.asarray(hours, dtype=float)
        far = np.abs(hours[:, None] - hours[None, :]) > window
        distance[far & np.isfinite(hours[:, None]) & np.isfinite(hours[None, :])] = 2

    np.fill_diagonal(distance, 0)

    return AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=1 - threshold,
    ).fit_predict(distance)


# ============================================================
# STORIES
# ============================================================

@dataclass
class Story:
    id: str
    articles: list
    category: str
    title: str
    summary: str
    first: pd.Timestamp
    last: pd.Timestamp
    publishers: list = field(default_factory=list)
    language: str = language.ENGLISH

    @property
    def size(self):
        return len(self.articles)


def words(text):
    return [
        word for word in WORD.findall(str(text).lower())
        if word not in language.STOP_WORDS_SET
    ]


def story_id(articles):
    """
    Stays the same while the story grows: the first report's ID.
    """

    return "s" + hashlib.md5(articles[0]["News_ID"].encode()).hexdigest()[:10]


def central(texts, similar):
    """
    The text most similar to the others: the best single description.
    """

    if len(texts) == 1:
        return 0

    return int(np.argmax(similar.sum(axis=1)))


def extractive_summary(descriptions, sentences=2):
    """
    The sentences most shared across the reports' descriptions, in
    their original order. No language model needed.
    """

    candidates = []

    for description in descriptions:
        for sentence in SENTENCE.split(description):
            sentence = sentence.strip()

            if 40 <= len(sentence) <= 400 and sentence not in candidates:
                candidates.append(sentence)

    if len(candidates) <= sentences:
        return " ".join(candidates)

    scores = text_similarity(candidates).sum(axis=1)
    picked = sorted(np.argsort(-scores)[:sentences])
    return " ".join(candidates[i] for i in picked)


def make_story(articles, dates, similar):
    order = sorted(
        range(len(articles)),
        key=lambda i: dates[i] if pd.notna(dates[i]) else pd.Timestamp.max.tz_localize("UTC")
    )
    articles = [articles[i] for i in order]
    dates = [dates[i] for i in order]
    similar = similar[np.ix_(order, order)]

    from .display import summary as article_summary

    descriptions = [article_summary(a) for a in articles]
    known = [d for d in dates if pd.notna(d)]
    categories = Counter(a.get("Category") or "NEWS" for a in articles)

    for article, date in zip(articles, dates):
        article["_date"] = date

    return Story(
        id=story_id(articles),
        articles=articles,
        category=categories.most_common(1)[0][0],
        title=headline(articles[central(articles, similar)]),
        summary=extractive_summary([d for d in descriptions if d]),
        first=min(known) if known else None,
        last=max(known) if known else None,
        publishers=list(dict.fromkeys(
            a.get("Publisher") for a in articles if a.get("Publisher")
        )),
        language=Counter(language.of_article(a) for a in articles).most_common(1)[0][0],
    )


def build_stories(articles, vectors=None, now=None):
    """
    Group articles (dicts with the live_news.csv columns) into stories,
    largest and newest first.

    Args:
        vectors: Article vectors in the same order, or None for words only.
    """

    if not articles:
        return []

    now = now or pd.Timestamp.now(tz="UTC")
    titles = [headline(a) for a in articles]
    dates = list(pd.to_datetime(
        [a.get("Published_Date") for a in articles],
        errors="coerce", utc=True, format="mixed"
    ))
    hours = np.array([
        (date - now).total_seconds() / 3600 if pd.notna(date) else np.nan
        for date in dates
    ])

    languages = np.array([language.of_article(a) for a in articles])
    similar = similarity(titles, vectors, english=languages == language.ENGLISH)
    stories = []

    for code in np.unique(languages):
        rows = np.flatnonzero(languages == code)
        labels = group(
            similar[np.ix_(rows, rows)],
            HINDI_THRESHOLD if code == language.HINDI else THRESHOLD,
            hours=hours[rows]
        )

        for label in np.unique(labels):
            members = rows[labels == label]
            stories.append(make_story(
                [dict(articles[i]) for i in members],
                [dates[i] for i in members],
                similar[np.ix_(members, members)],
            ))

    return sorted(
        stories,
        key=lambda s: (len(s.publishers), s.last or pd.Timestamp.min.tz_localize("UTC")),
        reverse=True,
    )


# ============================================================
# COMPARISON AND TIMELINE
# ============================================================

def compare_coverage(story):
    """
    One row per publisher: its first report, how long after the first
    report of the event it came, and the words of its headlines that no
    other publisher used (how it framed the event).
    """

    by_publisher = {}

    for article in story.articles:
        by_publisher.setdefault(article.get("Publisher") or "Unknown", []).append(article)

    used = {
        publisher: Counter(
            word for article in reports for word in set(words(headline(article)))
        )
        for publisher, reports in by_publisher.items()
    }

    rows = []

    for publisher, reports in by_publisher.items():
        others = Counter()

        for other, counts in used.items():
            if other != publisher:
                others.update(counts)

        own = [
            word for word, _ in used[publisher].most_common()
            if word not in others and not word.isdigit()
        ]
        first = reports[0]
        date = first.get("_date")

        rows.append({
            "publisher": publisher,
            "article": first,
            "reports": len(reports),
            "delay_hours": (
                (date - story.first).total_seconds() / 3600
                if date is not None and pd.notna(date) and story.first is not None
                else None
            ),
            "own_words": own[:6],
        })

    return sorted(rows, key=lambda row: (row["delay_hours"] is None, row["delay_hours"] or 0))


def timeline(story):
    """
    The story's reports in time order, each with the words that had not
    appeared in any earlier headline: what was new at that point.
    """

    seen = set()
    entries = []

    for article in story.articles:
        tokens = words(headline(article))
        new = [word for word in dict.fromkeys(tokens) if word not in seen and not word.isdigit()]
        seen.update(tokens)
        entries.append({"article": article, "new_words": new if entries else []})

    return entries


def topic_trends(stories, now=None, days=7):
    """
    For each category: articles per day over the last `days` days, and
    the stories that grew most in the last 24 hours.
    """

    now = now or pd.Timestamp.now(tz="UTC")
    start = (now - pd.Timedelta(days=days - 1)).normalize()
    day_names = [start + pd.Timedelta(days=i) for i in range(days)]
    trends = {}

    for story in stories:
        topic = trends.setdefault(story.category, {
            "counts": [0] * days, "stories": [], "articles": 0
        })

        recent = 0

        for article in story.articles:
            date = article.get("_date")

            if date is None or pd.isna(date):
                continue

            index = (date.normalize() - start).days

            if 0 <= index < days:
                topic["counts"][index] += 1
                topic["articles"] += 1

            if now - date <= pd.Timedelta(hours=24):
                recent += 1

        if recent:
            topic["stories"].append((recent, story))

    for topic in trends.values():
        topic["stories"] = [
            story for _, story in sorted(
                topic["stories"], key=lambda pair: (-pair[0], -pair[1].size)
            )[:3]
        ]

    return day_names, dict(sorted(
        trends.items(), key=lambda item: -item[1]["articles"]
    ))


# ============================================================
# CACHE
# ============================================================

MAX_FORMER_IDS = 5000

_lock = threading.Lock()
_build_lock = threading.Lock()
_cache = {}


def current(live, vector_of=None):
    """
    Stories of the current live news, built again when it changes.

    Args:
        live: live_news.LiveNews.
        vector_of: Function (news_id, article) -> vector or None.
    """

    key = (id(live.articles), vector_of is not None)

    with _lock:
        if _cache.get("key") == key:
            return _cache["value"]

        previous = _cache.get("value")

    # One thread builds; meanwhile the others are given the previous
    # stories rather than all building the same thing at once.
    if not _build_lock.acquire(blocking=previous is None):
        return previous

    try:
        with _lock:
            if _cache.get("key") == key:
                return _cache["value"]

        value = _build(live, vector_of, previous)

        with _lock:
            _cache["key"] = key
            _cache["value"] = value

        return value
    finally:
        _build_lock.release()


def _build(live, vector_of, previous=None):
    articles = live.articles.to_dict(orient="records") if not live.articles.empty else []
    vectors = None

    if vector_of is not None and articles:
        found = [vector_of(a["News_ID"], a) for a in articles]

        if all(v is not None for v in found):
            vectors = np.stack(found)

    return Stories(build_stories(articles, vectors), previous)


class Stories:
    def __init__(self, stories, previous=None):
        """
        Args:
            previous: The Stories this replaces. Its story ids stay usable
                (find), so links and followed stories survive a refresh.
        """

        self.all = stories
        self.by_id = {story.id: story for story in stories}
        self.of_article = {
            article["News_ID"]: story
            for story in stories
            for article in story.articles
        }
        # Old story id -> its articles, from earlier versions of the news.
        self.former = {}

        if previous is not None:
            self.former.update(previous.former)
            self.former.update({
                story.id: [a["News_ID"] for a in story.articles]
                for story in previous.all
            })

            # Keep the memory bounded: the ids of the last few thousand stories.
            while len(self.former) > MAX_FORMER_IDS:
                self.former.pop(next(iter(self.former)))

    def find(self, story_id):
        """
        The story with this id, or the story that the articles of a former
        story with this id are now in (after stories merged or split, or
        the first report was removed). None if none is left.
        """

        story = self.by_id.get(story_id)

        if story is not None:
            return story

        for news_id in self.former.get(story_id, ()):
            if news_id in self.of_article:
                return self.of_article[news_id]

        return None

    def multi_source(self):
        return [story for story in self.all if len(story.publishers) > 1]
