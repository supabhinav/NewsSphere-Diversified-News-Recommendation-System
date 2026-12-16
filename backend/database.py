import functools
import json
import os
import pickle
import re
import threading

import numpy as np
import pandas as pd

from . import live_news, user_store
from .collaborative import CollaborativeModel
from .content_based import ArticleIndex
from .hybrid import hybrid_recommendations


# ============================================================
# DATA PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(BASE_DIR, "data")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed_data")

BEHAVIOUR_DATA_PATH = os.path.join(DATA_DIR, "behaviour_data.csv")
NEWS_DATA_PATH = os.path.join(DATA_DIR, "news_data.csv")
NEWS_EMBEDDINGS_PATH = os.path.join(PROCESSED_DIR, "news_embeddings.pkl")
NEWS_FREQUENCY_PATH = os.path.join(PROCESSED_DIR, "news_to_frequency.json")


# ============================================================
# HISTORICAL DATA
# ============================================================

def parse_history(history):
    """
    Turn "['N1', 'N2', 'N1']" into ['N1', 'N2'].
    """

    if not isinstance(history, str):
        return []

    return list(dict.fromkeys(re.findall(r"'([^']+)'", history)))


class HistoricalData:
    """
    Read-only dataset and the search structures built from it.
    Loaded once per process.
    """

    def __init__(self):
        self.news = pd.read_csv(NEWS_DATA_PATH, dtype={"News_ID": str})

        behaviour = pd.read_csv(
            BEHAVIOUR_DATA_PATH,
            usecols=["user_id", "Train_History"],
            dtype=str
        ).dropna(subset=["user_id"])

        self.histories = {
            user_id: parse_history(history)
            for user_id, history in zip(
                behaviour["user_id"],
                behaviour["Train_History"]
            )
        }

        with open(NEWS_EMBEDDINGS_PATH, "rb") as f:
            embedding_data = pickle.load(f)

        self.embeddings = np.asarray(
            embedding_data["embeddings"],
            dtype=np.float32
        )
        self.embedding_rows = {
            str(news_id): row
            for row, news_id in enumerate(embedding_data["news_ids"])
        }

        with open(NEWS_FREQUENCY_PATH, "r", encoding="utf-8") as f:
            self.frequency = json.load(f)

        self.article_rows = {
            news_id: row
            for row, news_id in enumerate(self.news["News_ID"])
        }

        self.categories = dict(
            zip(self.news["News_ID"], self.news["Category"])
        )

        # The embeddings cover more articles than news_data.csv. Only
        # articles that can be displayed may be recommended.
        displayable = [
            news_id
            for news_id in self.article_rows
            if news_id in self.embedding_rows
        ]

        self.index = ArticleIndex(
            displayable,
            self.embeddings[
                [self.embedding_rows[news_id] for news_id in displayable]
            ]
        )

        self.collaborative = CollaborativeModel(self.histories)

    def embedding(self, news_id):
        row = self.embedding_rows.get(news_id)
        return None if row is None else self.embeddings[row]

    def profile(self, history):
        """
        Return (average embedding, number of articles averaged). The
        embedding is None if no article in the history has one.
        """

        vectors = [
            vector
            for vector in map(self.embedding, history)
            if vector is not None and np.any(vector)
        ]

        if not vectors:
            return None, 0

        return np.mean(vectors, axis=0), len(vectors)

    def article(self, news_id):
        row = self.article_rows.get(news_id)

        if row is None:
            return None

        article = clean_article(self.news.iloc[row].to_dict())

        # The templates show "Description"; the dataset calls it "Abstract".
        article["Description"] = article.get("Abstract", "")
        article["Publisher"] = "MSN"
        article["Is_Live"] = False

        return article


_data_lock = threading.Lock()


@functools.lru_cache(maxsize=1)
def _load_historical_data():
    return HistoricalData()


def historical_data():
    # The lock stops simultaneous first requests from loading it twice.
    with _data_lock:
        return _load_historical_data()


def clean_article(article):
    """
    Replace missing CSV values, which would be displayed as "nan".
    """

    return {
        key: "" if pd.isna(value) else value
        for key, value in article.items()
    }


def current_live_news():
    """
    Return the saved live news and refresh it in the background
    when it is out of date.
    """

    data = historical_data()

    live_news.refresh_in_background(
        data.news,
        data.embedding_rows,
        data.embeddings
    )

    return live_news.load()


def live_article(row):
    article = clean_article(row)
    article["Is_Live"] = True
    return article


# ============================================================
# TRENDING NEWS
# ============================================================

def get_trending_news(limit=10):
    """
    Live news, most read and then newest first, taking one article
    per category in turn. Falls back to the most read historical
    articles when there is no live news.
    """

    live = current_live_news()

    if live.articles.empty:
        data = historical_data()

        popular = sorted(
            data.article_rows,
            key=lambda news_id: data.frequency.get(news_id, 0),
            reverse=True
        )

        return [data.article(news_id) for news_id in popular[:limit]]

    clicks = user_store.get_click_counts()
    articles = live.articles.copy()

    articles["clicks"] = (
        articles["News_ID"].map(clicks).fillna(0)
    )
    articles["date"] = live_news.parse_dates(articles["Published_Date"])

    articles = articles.sort_values(
        ["clicks", "date"],
        ascending=False,
        na_position="last",
        kind="stable"
    )
    articles["turn"] = articles.groupby("Category").cumcount()

    articles = articles.sort_values(
        ["turn", "clicks", "date"],
        ascending=[True, False, False],
        na_position="last",
        kind="stable"
    ).head(limit)

    return [
        live_article(row)
        for row in articles.drop(
            columns=["clicks", "date", "turn"]
        ).to_dict(orient="records")
    ]


# ============================================================
# USER PROFILE
# ============================================================

def get_user_state(user_id):
    """
    Combine the dataset history with the clicks made in the app.

    Returns:
        (history, profile): list of news IDs, and the user's embedding
        or None if nothing they read has an embedding.
    """

    data = historical_data()

    history = list(data.histories.get(user_id, []))
    profile, count = data.profile(history)
    seen = set(history)

    for news_id, vector in user_store.get_clicks(user_id):
        if news_id in seen:
            continue

        seen.add(news_id)
        history.append(news_id)

        if vector is None or not np.any(vector):
            continue

        count += 1

        # Plain average for the first clicks, then recent clicks keep
        # a weight of 0.2 so that the profile follows new interests.
        weight = max(0.2, 1.0 / count)

        profile = (
            vector
            if profile is None
            else (1 - weight) * profile + weight * vector
        )

    return history, profile


# ============================================================
# RECOMMENDED NEWS
# ============================================================

# Dataset users have not read today's news, so live articles have no
# collaborative score and would almost never be recommended.
MIN_LIVE_ARTICLES = 2


def add_live_articles(recommendations, profile, seen, live_index, top_k):
    """
    Replace the lowest-ranked articles, if needed, so that at least
    MIN_LIVE_ARTICLES live articles matching the profile are included.
    """

    if live_index is None or profile is None:
        return recommendations

    included = {news_id for news_id, _ in recommendations}
    missing = min(MIN_LIVE_ARTICLES, top_k) - sum(
        news_id in live_index for news_id in included
    )

    if missing <= 0:
        return recommendations

    extra = hybrid_recommendations(
        profile,
        seen | included,
        {},
        [live_index],
        top_k=missing,
        alpha=0.0
    )

    kept = list(recommendations)

    while kept and len(kept) + len(extra) > top_k:
        # Remove the last article that is not live.
        position = max(
            i for i, (news_id, _) in enumerate(kept)
            if news_id not in live_index
        )
        del kept[position]

    return kept + extra


def get_recommended_news(user_id, top_k=10):
    """
    Return personalized articles, or an empty list if nothing is
    known about the user yet.
    """

    user_id = str(user_id)

    data = historical_data()
    live = current_live_news()
    history, profile = get_user_state(user_id)

    indexes = [data.index]

    if live.index is not None:
        indexes.append(live.index)

    recommendations = hybrid_recommendations(
        profile,
        set(history),
        data.collaborative.scores(history, exclude_user=user_id),
        indexes,
        top_k=top_k
    )

    recommendations = add_live_articles(
        recommendations,
        profile,
        set(history),
        live.index,
        top_k
    )

    recommended_news = []

    for news_id, score in recommendations:
        row = live.rows.get(news_id)

        article = (
            live_article(row)
            if row is not None
            else data.article(news_id)
        )

        article["Recommendation_Score"] = score
        recommended_news.append(article)

    return recommended_news


# ============================================================
# GET NEWS BY ID
# ============================================================

def get_news_by_id(news_id):
    if not news_id:
        return None

    news_id = str(news_id)
    row = current_live_news().rows.get(news_id)

    if row is not None:
        return live_article(row)

    return historical_data().article(news_id)


# ============================================================
# TRACK NEWS CLICK
# ============================================================

def track_news_click(user_id, news_id):
    """
    Record a click. Returns False if the user had already read it.
    """

    if not user_id or not news_id:
        return False

    news_id = str(news_id)
    embedding = live_news.load().embeddings.get(news_id)

    if embedding is None:
        embedding = historical_data().embedding(news_id)

    return user_store.add_click(str(user_id), news_id, embedding)


# ============================================================
# USER AUTHENTICATION
# ============================================================

def authenticate_user(username, password):
    """
    Return the username on successful login, otherwise None.
    """

    if user_store.authenticate(username, password):
        return username

    return None


def register_user(username, password):
    """
    Register a new user. Returns False if the name is not available.

    Dataset user IDs are reserved. Otherwise signing up as, for
    example, "U100" would give access to that user's history.
    """

    if username in historical_data().histories:
        return False

    return user_store.register(username, password)
