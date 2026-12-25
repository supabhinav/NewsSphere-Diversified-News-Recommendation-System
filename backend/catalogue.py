"""
The news: the MIND dataset (articles, reading histories, vectors), live
news, story groups, top stories and looking up an article.
"""

import functools
import json
import os
import pickle
import re
import threading

import numpy as np
import pandas as pd

from . import (
    language, live_news, neural, news_search, stories,
    user_store,
)
from .collaborative import CollaborativeModel
from .content_based import ArticleIndex
from .display import ILLUSTRATIONS


# Topics a new user can follow, named as on the site, with the dataset
# and live categories in each.
TOPICS = {name: categories for name, categories in ILLUSTRATIONS.items()}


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

        self.titles = dict(
            zip(self.news["News_ID"], self.news["Title"].fillna(""))
        )

        self.categories = dict(
            zip(self.news["News_ID"], self.news["Category"])
        )

        # MIND's subcategories, which the model and the blend know.
        self.subcategories = (
            dict(zip(self.news["News_ID"], self.news["SubCategory"]))
            if "SubCategory" in self.news else {}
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
        self._popular = {}
        self._text_embedder = None
        self._text_embedder_lock = threading.Lock()

    def popular_in(self, topic, count):
        """
        The most read dataset articles of a topic (see TOPICS).
        """

        if topic not in self._popular:
            categories = set(TOPICS.get(topic, ()))
            self._popular[topic] = sorted(
                (
                    news_id
                    for news_id, category in self.categories.items()
                    if category in categories and news_id in self.index
                ),
                key=lambda news_id: -self.frequency.get(news_id, 0)
            )[:20]

        return self._popular[topic][:count]

    def text_vectors(self, texts):
        """
        Place free text, such as a reader's About me, in the embedding
        space the way live articles are (live_embeddings.py). A vector
        is all zeros when no article shares its words.
        """

        from .live_embeddings import LiveEmbedder

        with self._text_embedder_lock:
            if self._text_embedder is None:
                self._text_embedder = LiveEmbedder(
                    self.news, self.embedding_rows, self.embeddings
                )

        vectors = self._text_embedder.embed(
            pd.DataFrame({"News_ID": range(len(texts)), "Title": list(texts)})
        )

        return [vectors[i] for i in range(len(texts))]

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


def warm_up(live):
    """
    Build what the pages need from new live news before it is shown:
    article vectors, story groups and the search index.
    """

    model = neural.recommender()

    if model is not None and not live.articles.empty:
        model.prepare_live(live.articles.to_dict(orient="records"))

    grouped = stories.current(live, model.story_vector if model else None)
    news_search.index_for(grouped)


live_news.on_new_live_news(warm_up)


def live_article(row):
    article = clean_article(row)
    article["Is_Live"] = True
    return article


# ============================================================
# STORIES
# ============================================================

def current_stories():
    """
    The live articles grouped into stories (stories.py).
    """

    model = neural.recommender()
    return stories.current(
        current_live_news(), model.story_vector if model else None
    )


def one_per_story(articles, limit, grouped=None):
    """
    Keep the first article of each story: other publishers' reports of
    the same event are duplicates in a list. Each kept article gets
    Story_ID and Story_Publishers (how many publishers covered it).
    """

    grouped = grouped or current_stories()
    kept = []
    seen = set()

    for article in articles:
        story = grouped.of_article.get(article.get("News_ID"))

        if story is not None:
            if story.id in seen:
                continue

            seen.add(story.id)
            article["Story_ID"] = story.id
            article["Story_Publishers"] = len(story.publishers)

        kept.append(article)

        if len(kept) == limit:
            break

    return kept


# ============================================================
# TRENDING NEWS
# ============================================================

def reader_languages(user_id):
    """
    The languages a reader chose (English until they choose).
    """

    return language.clean_choice(user_store.get_languages(str(user_id)))


def in_languages(article, languages):
    return language.of_article(article) in languages


# Twice as many readers count as much as being this much newer. Sorted
# by readers alone, the most read story would stay first for days.
HOURS_PER_DOUBLING = 6.0


def top_story_scores(readers, dates, now=None):
    """
    How high each article belongs in the top stories, in hours: its age
    (negative) plus what its readers are worth.

    Args:
        readers (Series): How many people opened each article.
        dates (Series): When each was published. Without a date it counts
            as old as live news gets.
    """

    now = now or pd.Timestamp.now(tz="UTC")
    age = ((now - dates).dt.total_seconds() / 3600).clip(lower=0)

    return (
        HOURS_PER_DOUBLING * np.log2(1 + readers)
        - age.fillna(24 * live_news.MAX_AGE_DAYS)
    )


def unopened_first(articles, opened, grouped):
    """
    Move the first article whose story the reader has not opened to the
    front. The others keep their order.
    """

    stories_opened = {
        grouped.of_article[news_id].id
        for news_id in opened if news_id in grouped.of_article
    }

    for i, article in enumerate(articles):
        if (article["News_ID"] not in opened
                and article.get("Story_ID") not in stories_opened):
            return [article] + articles[:i] + articles[i + 1:]

    return articles


def get_trending_news(limit=10, languages=language.DEFAULT, opened=()):
    """
    Live news, newest and most read first (top_story_scores), taking one
    article per category in turn. Falls back to the most read historical
    articles when there is no live news. Only articles in `languages`.

    Args:
        opened: IDs of the articles this reader has opened. One of those
            does not take the first place while there is another.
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
    articles = live.articles[
        live.articles["Language"].isin(list(languages))
    ].copy() if "Language" in live.articles else live.articles.copy()

    if articles.empty:
        return []

    articles["score"] = top_story_scores(
        articles["News_ID"].map(clicks).fillna(0),
        live_news.parse_dates(articles["Published_Date"])
    )

    articles = articles.sort_values("score", ascending=False, kind="stable")
    articles["turn"] = articles.groupby("Category").cumcount()

    articles = articles.sort_values(
        ["turn", "score"], ascending=[True, False], kind="stable"
    ).head(3 * limit)

    grouped = current_stories()
    top = one_per_story(
        [
            live_article(row)
            for row in articles.drop(
                columns=["score", "turn"]
            ).to_dict(orient="records")
        ],
        limit,
        grouped
    )

    return unopened_first(top, set(opened), grouped)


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
