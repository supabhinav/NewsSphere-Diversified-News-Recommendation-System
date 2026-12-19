"""
Template helpers: how articles are presented.
"""

from email.utils import parsedate_to_datetime


# Illustration (frontend/static/images/categories.svg) per category.
ILLUSTRATIONS = {
    "world": ["WORLD", "WORLD NEWS", "THE WORLDPOST", "WORLDPOST"],
    "nation": [
        "NATION", "POLITICS", "U.S. NEWS", "CRIME", "BLACK VOICES",
        "LATINO VOICES", "QUEER VOICES", "IMPACT", "RELIGION"
    ],
    "business": ["BUSINESS", "MONEY"],
    "technology": ["TECHNOLOGY", "TECH"],
    "entertainment": [
        "ENTERTAINMENT", "COMEDY", "MEDIA", "ARTS", "ARTS & CULTURE",
        "CULTURE & ARTS"
    ],
    "sports": ["SPORTS"],
    "science": ["SCIENCE", "EDUCATION", "COLLEGE"],
    "health": ["HEALTH", "WELLNESS", "HEALTHY LIVING"],
    "travel": ["TRAVEL", "ENVIRONMENT", "GREEN"],
    "food": ["FOOD & DRINK", "TASTE"],
    "life": [
        "HOME & LIVING", "STYLE", "STYLE & BEAUTY", "PARENTING",
        "PARENTS", "WEDDINGS", "DIVORCE", "WOMEN", "FIFTY"
    ],
}

CATEGORY_ILLUSTRATION = {
    category: name
    for name, categories in ILLUSTRATIONS.items()
    for category in categories
}


def illustration(article):
    return CATEGORY_ILLUSTRATION.get(
        str(article.get("Category", "")).upper(),
        "general"
    )


def short_date(value):
    """
    "Sun, 20 Sep 2026 08:33:07 GMT" -> "20 Sep 2026".
    """

    try:
        date = parsedate_to_datetime(str(value))
    except (TypeError, ValueError):
        return value

    return f"{date.day} {date:%b %Y}"


def headline(article):
    """
    Title without the " - Publisher" that Google News appends.
    """

    title = str(article.get("Title") or "")
    suffix = f" - {article.get('Publisher')}"

    return title[:-len(suffix)] if title.endswith(suffix) else title


def summary(article):
    """
    Article summary. Google News sends a run of related headlines
    that starts with the article's own title; that is not a summary.
    """

    text = article.get("Description")
    text = text.strip() if isinstance(text, str) else ""

    return "" if text.startswith(headline(article)) else text


def register(app):
    for function in (illustration, short_date, headline, summary):
        app.add_template_filter(function)
