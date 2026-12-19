"""
What readers do: clicks, accounts and followed stories.
"""


import pandas as pd

from . import (
    live_news, user_store,
)
from .display import headline
from .catalogue import current_stories, get_news_by_id, historical_data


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

    article = get_news_by_id(news_id) or {}

    return user_store.add_click(
        str(user_id),
        news_id,
        embedding,
        headline(article) if article else None,
        article.get("Category")
    )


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


# ============================================================
# FOLLOWED STORIES, TRENDS AND THE DAILY DIGEST
# ============================================================

def followed(user_id, grouped=None):
    """
    The user's followed stories that are still in the news, as
    (story, new reports since the user last looked), newest first.
    """

    grouped = grouped or current_stories()
    found = {}

    for news_id, seen in user_store.followed_stories(str(user_id)).items():
        story = grouped.of_article.get(news_id)

        if story is not None:
            found[story.id] = (story, max(seen, found.get(story.id, (None, 0))[1]))

    return sorted(
        [(story, max(story.size - seen, 0)) for story, seen in found.values()],
        key=lambda pair: (pair[1], pair[0].last or pd.Timestamp.min.tz_localize("UTC")),
        reverse=True,
    )


def follow(user_id, story):
    user_store.follow_story(str(user_id), story.articles[0]["News_ID"], story.size)


def unfollow(user_id, story):
    user_store.unfollow_story(
        str(user_id), [article["News_ID"] for article in story.articles]
    )


def is_followed(user_id, story):
    follows = user_store.followed_stories(str(user_id))
    return any(article["News_ID"] in follows for article in story.articles)


def mark_seen(user_id, story):
    user_store.mark_story_seen(
        str(user_id), [article["News_ID"] for article in story.articles], story.size
    )
