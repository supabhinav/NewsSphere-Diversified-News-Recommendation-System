"""
Saved live news: loading it, and refreshing it in the background.
"""

import logging
import os
import pickle
import threading
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import language
from .content_based import ArticleIndex
from .live_embeddings import LiveEmbedder
from .news_fetcher import fetch_live_news
from .rss import fetch_rss_news


logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

LIVE_NEWS_PATH = os.path.join(BASE_DIR, "data", "live_news.csv")
LIVE_EMBEDDINGS_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed_data",
    "live_news_embeddings.pkl"
)

REFRESH_SECONDS = 60 * 60
RETRY_SECONDS = 5 * 60
MAX_AGE_DAYS = 7
ARTICLES_PER_CATEGORY = 10
ARTICLES_PER_FEED = 12
# The newest ones are kept. Every live article is encoded by the model
# (about 13 ms each on a CPU) and compared with the others in stories.py.
MAX_ARTICLES = 1500


@dataclass
class LiveNews:
    articles: pd.DataFrame = field(default_factory=pd.DataFrame)
    embeddings: dict = field(default_factory=dict)
    rows: dict = field(default_factory=dict)
    index: ArticleIndex = None


_lock = threading.Lock()
_cache = None
_cache_key = None

_refresh_lock = threading.Lock()
_next_refresh = 0.0
_warm_up_hooks = []
_embedder = None


def parse_dates(dates):
    return pd.to_datetime(
        dates,
        errors="coerce",
        utc=True,
        format="mixed"
    )


# ============================================================
# LOAD
# ============================================================

def _modified(path):
    return os.stat(path).st_mtime_ns if os.path.exists(path) else None


def age_seconds():
    """
    Seconds since the news was fetched, or 0 if there is none. The newest
    article counts, not only the file: when a hosted site restarts, the
    news it was deployed with is written again and looks just saved.
    """

    modified = _modified(LIVE_NEWS_PATH)

    if not modified:
        return 0.0

    age = max(0.0, time.time() - modified / 1e9)  # _modified is in nanoseconds.
    articles = load().articles

    if articles.empty:
        return age

    dates = parse_dates(articles["Published_Date"])
    now = pd.Timestamp.now(tz="UTC")
    newest = dates[dates <= now].max()  # Some feeds are ahead of time.

    return age if pd.isna(newest) else max(age, (now - newest).total_seconds())


def load():
    """
    Return the saved live news, re-reading the files if they changed.
    """

    global _cache, _cache_key

    with _lock:
        key = (_modified(LIVE_NEWS_PATH), _modified(LIVE_EMBEDDINGS_PATH))

        if _cache is None or key != _cache_key:
            _cache = _read()
            _cache_key = key

        return _cache


def _read():
    try:
        articles = pd.read_csv(LIVE_NEWS_PATH, dtype={"News_ID": str})
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return LiveNews()

    try:
        with open(LIVE_EMBEDDINGS_PATH, "rb") as f:
            embeddings = pickle.load(f)
    except FileNotFoundError:
        embeddings = {}

    return make_live_news(articles, embeddings)


def make_live_news(articles, embeddings):
    articles = articles.dropna(subset=["News_ID", "Title"])
    articles = with_language(articles)

    # An all-zero embedding means that no similar article was found.
    usable = [
        news_id
        for news_id in articles["News_ID"]
        if news_id in embeddings and np.any(embeddings[news_id])
    ]

    return LiveNews(
        articles=articles,
        embeddings=embeddings,
        rows={
            row["News_ID"]: row
            for row in articles.to_dict(orient="records")
        },
        index=(
            ArticleIndex(
                usable,
                np.stack([embeddings[news_id] for news_id in usable])
            )
            if usable
            else None
        )
    )


# ============================================================
# REFRESH
# ============================================================

def with_language(articles):
    """
    Every article tagged "en" or "hi" (language.py). Google News and
    older saved articles have no tag yet.
    """

    if articles.empty:
        return articles

    detected = articles["Title"].map(language.detect)

    if "Language" in articles:
        detected = articles["Language"].where(
            articles["Language"].isin(list(language.LANGUAGES)), detected
        )

    return articles.assign(Language=detected)


def merge_articles(saved, fetched, now=None):
    """
    Add newly fetched articles and drop the ones that are too old.
    """

    now = now or pd.Timestamp.now(tz="UTC")

    if not saved.empty:
        oldest = now - pd.Timedelta(days=MAX_AGE_DAYS)
        saved = saved[parse_dates(saved["Published_Date"]) >= oldest]

    if saved.empty:
        merged = fetched
    else:
        merged = pd.concat([fetched, saved], ignore_index=True)

    return (
        merged
        .drop_duplicates(subset=["News_ID"])
        .drop_duplicates(subset=["Title"])
        .assign(_date=lambda frame: parse_dates(frame["Published_Date"]))
        .sort_values("_date", ascending=False, na_position="last")
        .head(MAX_ARTICLES)
        .drop(columns="_date")
        .reset_index(drop=True)
    )


def refresh(historical_news, embedding_rows, embeddings):
    """
    Fetch news, embed the new articles and save both.
    Returns False if nothing could be fetched.
    """

    global _embedder

    # Google News, and the publishers' own feeds (rss.py) so that most
    # events are covered by several publishers.
    fetched = pd.concat(
        [
            fetch_live_news(max_per_category=ARTICLES_PER_CATEGORY),
            fetch_rss_news(per_feed=ARTICLES_PER_FEED),
        ],
        ignore_index=True,
    )

    if fetched.empty:
        return False

    saved = load()
    articles = merge_articles(saved.articles, with_language(fetched))

    if _embedder is None:
        _embedder = LiveEmbedder(
            historical_news,
            embedding_rows,
            embeddings
        )

    is_new = ~articles["News_ID"].isin(list(saved.embeddings))
    live_embeddings = {
        **saved.embeddings,
        **_embedder.embed(articles[is_new])
    }
    live_embeddings = {
        news_id: live_embeddings[news_id]
        for news_id in articles["News_ID"]
    }

    # Write to temporary files first so that a crash cannot leave
    # half-written data behind.
    with open(LIVE_EMBEDDINGS_PATH + ".tmp", "wb") as f:
        pickle.dump(live_embeddings, f)

    articles.to_csv(LIVE_NEWS_PATH + ".tmp", index=False)

    # Prepare everything the pages need (story groups, search index,
    # article vectors) before readers see the new news, so no request has
    # to wait while it is built.
    fresh = make_live_news(articles.reset_index(drop=True), live_embeddings)
    started = time.monotonic()

    for hook in _warm_up_hooks:
        try:
            hook(fresh)
        except Exception:
            logger.exception("Warming up the new live news failed")

    global _cache, _cache_key

    with _lock:
        os.replace(LIVE_EMBEDDINGS_PATH + ".tmp", LIVE_EMBEDDINGS_PATH)
        os.replace(LIVE_NEWS_PATH + ".tmp", LIVE_NEWS_PATH)
        _cache = fresh
        _cache_key = (_modified(LIVE_NEWS_PATH), _modified(LIVE_EMBEDDINGS_PATH))

    logger.info(
        "Live news refreshed: %d articles, prepared in %.1fs",
        len(articles), time.monotonic() - started,
    )

    return True


def on_new_live_news(hook):
    """
    Register hook(live_news) to run on fetched news before it is shown.
    """

    if hook not in _warm_up_hooks:
        _warm_up_hooks.append(hook)


def first_refresh_due(now=None):
    """
    When the first refresh after a start is due: now, unless the saved
    news is less than REFRESH_SECONDS old. Quick restarts do not refetch.
    """

    now = time.monotonic() if now is None else now

    if not _modified(LIVE_NEWS_PATH):
        return now

    return now + max(0.0, REFRESH_SECONDS - age_seconds())


def refresh_in_background(*historical):
    """
    Start a refresh if one is due. Never blocks the request.
    """

    global _next_refresh

    if _next_refresh == 0.0:
        _next_refresh = first_refresh_due()

    if time.monotonic() < _next_refresh:
        return

    if not _refresh_lock.acquire(blocking=False):
        return

    def run():
        global _next_refresh

        delay = RETRY_SECONDS

        try:
            if refresh(*historical):
                delay = REFRESH_SECONDS
        except Exception:
            logger.exception("Live news refresh failed")
        finally:
            _next_refresh = time.monotonic() + delay
            _refresh_lock.release()

    threading.Thread(target=run, daemon=True).start()


def keep_fresh(refresh_if_due, pause=60):
    """
    Refresh on time without waiting for a visitor, who would be shown the
    old news. Runs until the process ends.
    """

    while True:
        try:
            refresh_if_due()
        except Exception:
            logger.exception("Checking the live news failed")

        time.sleep(pause)
