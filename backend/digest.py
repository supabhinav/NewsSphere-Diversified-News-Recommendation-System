"""
Big stories of the day and the personalized daily digest.
"""


import pandas as pd

from .display import summary
from .catalogue import current_stories, reader_languages
from .readers import followed
from .recommend import get_recommended_news


def big_stories(grouped=None, hours=24, limit=5, category=None,
                languages=None):
    """
    Stories covered by the most publishers in the last `hours` hours.
    """

    grouped = grouped or current_stories()
    since = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours)

    return [
        story for story in grouped.multi_source()
        if story.last is not None and story.last >= since
        and (category is None or story.category == category)
        and (languages is None or story.language in languages)
    ][:limit]


def daily_digest(user_id, size=5):
    """
    The day's news for one reader: their top stories with a summary
    made from all the reports, their followed stories with new
    reports, and the biggest stories of the day.
    """

    grouped = current_stories()
    languages = reader_languages(user_id)
    top = []

    # Today's news first: the dataset articles are from 2019.
    candidates = sorted(
        get_recommended_news(user_id, top_k=4 * size, min_live=2 * size,
                             languages=languages),
        key=lambda article: not article.get("Is_Live"),
    )

    for article in candidates:
        if article.get("Source") == "explore":
            continue

        story = grouped.by_id.get(article.get("Story_ID"))
        top.append({
            "article": article,
            "story": story,
            "summary": (story.summary if story is not None and story.summary
                        else summary(article)),
        })

        if len(top) == size:
            break

    shown = {item["story"].id for item in top if item["story"] is not None}

    return {
        "top": top,
        "followed": followed(user_id, grouped),
        "big": [
            s for s in big_stories(grouped, limit=size + len(shown), languages=languages)
            if s.id not in shown
        ][:size],
    }
