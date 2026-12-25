"""
Recommendations for a reader: reading history, the neural model or the
hybrid, live articles, other languages, exploration and explanations.
"""

import os
import re
import time
from email.utils import parsedate_to_datetime

import numpy as np

from . import (
    exploration, language, multilingual, neural, user_store,
)
from .blend import Reader
from .display import headline
from .hybrid import hybrid_recommendations
from .catalogue import (
    TOPICS, current_live_news, current_stories, historical_data, in_languages,
    live_article, reader_languages,
)


# ============================================================
# TOPICS AND READING HISTORY
# ============================================================


# Articles per followed topic that stand in for a reading history.
# Chosen in mind/cold_start.py: this beats popularity alone and is worth
# about two real clicks.
SEED_PER_TOPIC = 3


def seed_history(topics):
    """
    The most read articles of each topic, taken in turn.
    """

    data = historical_data()
    columns = [data.popular_in(topic, SEED_PER_TOPIC) for topic in topics]

    return [
        column[i]
        for i in range(SEED_PER_TOPIC)
        for column in columns
        if i < len(column)
    ]


def reading_history(user_id):
    """
    Returns (news_id -> live article dict or None, oldest first;
    whether it is only made from the user's topics).
    """

    articles = {
        news_id: None
        for news_id in historical_data().histories.get(user_id, [])
    }

    for news_id, _, article in user_store.get_clicks(user_id):
        articles.setdefault(news_id, article)

    if articles:
        return articles, False

    return dict.fromkeys(seed_history(user_store.get_topics(user_id))), True


# ============================================================
# ABOUT ME
# ============================================================

# Phrases of the About me that are used, each read like a headline.
ABOUT_PHRASES = 8

# The About me matters most before the reader has read much, then fades
# as real reads show what they open: its share of the profile starts at
# ABOUT_START (beside their topics or first read), halves every
# ABOUT_HALF_READS reads, and never drops below ABOUT_MIN, as the reader
# wrote it on purpose. Alone, with nothing else known, it is everything.
ABOUT_START = 0.5
ABOUT_HALF_READS = 10
ABOUT_MIN = 0.05


def about_phrases(text):
    """
    "I follow cricket. Work in AI startups, love space news" ->
    ["I follow cricket", "Work in AI startups", "love space news"].
    """

    phrases = []

    for part in re.split(r"[\n.!?;,]+", text or ""):
        part = " ".join(part.split())[:120]

        if sum(ch.isalpha() for ch in part) >= 3 and part not in phrases:
            phrases.append(part)

    return phrases[:ABOUT_PHRASES]


def about_vectors(user_id, encode):
    """
    The About me as [(phrase, vector)], without phrases that could not
    be placed.

    Args:
        encode: Function [phrase] -> [vector or None].
    """

    phrases = about_phrases(user_store.get_about(user_id))

    if not phrases:
        return []

    return [
        (phrase, vector)
        for phrase, vector in zip(phrases, encode(phrases))
        if vector is not None and np.any(vector)
    ]


def about_share(reads, alone=False):
    """
    Share of the reader's profile that comes from their About me.

    Args:
        reads: Articles the reader has really read (topic seeds excluded).
        alone: True if nothing else is known about the reader.

    0 reads -> 0.5, 10 -> 0.25, 20 -> 0.125, ... never below 0.05.
    """

    if alone:
        return 1.0

    return max(ABOUT_MIN, ABOUT_START * 0.5 ** (reads / ABOUT_HALF_READS))


def about_reason(phrase):
    return f"Matches your About me: \u201c{phrase}\u201d"


# ============================================================
# USER PROFILE
# ============================================================

def get_user_state(user_id, about=()):
    """
    Combine the dataset history with the clicks made in the app, and
    the About me (about_vectors) if any.

    Returns:
        (history, profile): list of news IDs, and the user's embedding
        or None if nothing they read has an embedding.
    """

    data = historical_data()

    history = list(data.histories.get(user_id, []))
    seeded = not history and not user_store.get_clicks(user_id)

    if seeded:
        history = seed_history(user_store.get_topics(user_id))

    profile, count = data.profile(history)
    seen = set(history)

    for news_id, vector, _ in user_store.get_clicks(user_id):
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

    if about:
        written = np.mean([vector for _, vector in about], axis=0)
        share = about_share(0 if seeded else len(history), profile is None)
        profile = (
            written
            if profile is None
            else (1 - share) * profile + share * written
        )

    return history, profile


# ============================================================
# RECOMMENDED NEWS
# ============================================================

# Dataset users have not read today's news, so live articles have no
# collaborative score and would almost never be recommended.
MIN_LIVE_ARTICLES = 2


def add_live_articles(recommendations, pick_live, live_index, top_k,
                      min_live=MIN_LIVE_ARTICLES):
    """
    Replace the lowest-ranked articles, if needed, so that at least
    MIN_LIVE_ARTICLES live articles are included.

    Args:
        pick_live: Function (excluded IDs, count) -> recommended live
            articles.
    """

    if live_index is None:
        return recommendations

    included = {news_id for news_id, _ in recommendations}
    missing = min(min_live, top_k) - sum(
        news_id in live_index for news_id in included
    )

    if missing <= 0:
        return recommendations

    extra = pick_live(included, missing)

    kept = list(recommendations)

    while kept and len(kept) + len(extra) > top_k:
        # Remove the last article that is not live.
        position = max(
            i for i, (news_id, _) in enumerate(kept)
            if news_id not in live_index
        )
        del kept[position]

    return kept + extra


def one_per_story_ids(recommendations, excluded=(), grouped=None):
    """
    [(news_id, score), ...] without a second report of a story that is
    already in the list or among `excluded`.
    """

    grouped = grouped or current_stories()
    seen = {
        grouped.of_article[news_id].id
        for news_id in excluded if news_id in grouped.of_article
    }
    kept = []

    for news_id, score in recommendations:
        story = grouped.of_article.get(news_id)

        if story is not None:
            if story.id in seen:
                continue

            seen.add(story.id)

        kept.append((news_id, score))

    return kept


def english_rows(live):
    return {
        news_id: row for news_id, row in live.rows.items()
        if in_languages(row, (language.ENGLISH,))
    }


# Clicks this recent count as "popular now". They are read again at most
# once a minute, as every reader's page needs the same numbers.
RECENT_CLICKS = 24 * 3600
RECENT_CLICKS_KEPT = 60
_recent_clicks = (float("-inf"), {})


def recent_clicks():
    global _recent_clicks
    read_at, clicks = _recent_clicks

    if time.monotonic() - read_at > RECENT_CLICKS_KEPT:
        clicks = user_store.recent_clicks(time.time() - RECENT_CLICKS)
        _recent_clicks = (time.monotonic(), clicks)

    return clicks


def subcategory_of(news_id, article=None):
    """
    MIND's subcategory: the article's own, or for a live article the one
    its category stands for.
    """

    known = historical_data().subcategories.get(news_id)

    if known is not None:
        return known

    return neural.LIVE_CATEGORIES.get(
        (article or {}).get("Category"), ("news", "newsus")
    )[1]


def neural_recommendations(model, user_id, live, top_k,
                           min_live=MIN_LIVE_ARTICLES, about=()):
    """
    Recommendations by the neural model: [(news_id, score), ...].

    The About me phrases are read by the user encoder as if they were
    headlines the reader had read. That user vector is blended with the
    one from the reading history by about_share, so the About me fades
    as the reader reads more. Scores are dot products, so this blends
    the two scores in the same proportion.
    """

    data = historical_data()
    articles, from_topics = reading_history(user_id)

    # The model reads English: Hindi reads are used by multilingual.py.
    history, subcategories = [], []

    for news_id, article in articles.items():
        if article is None or in_languages(article, (language.ENGLISH,)):
            vector = model.article_vector(news_id, article)

            if vector is not None:
                history.append(vector)
                subcategories.append(subcategory_of(news_id, article))

    written = [vector for _, vector in about]

    if not history and not written:
        return []

    share = 0.0

    if not written:
        user = model.user_vector(history)
    elif not history:
        user = model.user_vector(written)
    else:
        share = about_share(0 if from_topics else len(history))
        user = (
            (1 - share) * model.user_vector(history)
            + share * model.user_vector(written)
        )
    seen = set(articles)
    reader = None

    if model.blend is not None:
        reader = Reader(
            [] if from_topics else history,
            [] if from_topics else subcategories,
            subcategory_of,
            recent_clicks(),
            1 - share
        )

    return add_live_articles(
        model.recommend(
            user, seen, data.index, data.titles.get, top_k, reader
        ),
        # More than needed, as reports of one story count once.
        lambda excluded, count: one_per_story_ids(
            model.recommend_live(
                user, seen | excluded, english_rows(live), live.index, 3 * count,
                reader
            ),
            excluded
        )[:count],
        live.index,
        top_k,
        min_live
    )


def simple_recommendations(user_id, live, top_k, min_live=MIN_LIVE_ARTICLES,
                           about=()):
    """
    The hybrid recommender, for when there is no neural model.
    """

    data = historical_data()
    history, profile = get_user_state(user_id, about)

    indexes = [data.index]

    if live.index is not None:
        indexes.append(live.index)

    def english(recommended):
        return [
            (news_id, score) for news_id, score in recommended
            if news_id not in live.rows
            or in_languages(live.rows[news_id], (language.ENGLISH,))
        ]

    recommendations = one_per_story_ids(english(hybrid_recommendations(
        profile,
        set(history),
        data.collaborative.scores(history, exclude_user=user_id),
        indexes,
        top_k=2 * top_k
    )))[:top_k]

    if profile is None:
        return recommendations

    return add_live_articles(
        recommendations,
        lambda excluded, count: one_per_story_ids(
            english(hybrid_recommendations(
                profile,
                set(history) | excluded,
                {},
                [live.index],
                top_k=3 * count,
                alpha=0.0
            )),
            excluded
        )[:count],
        live.index,
        top_k,
        min_live
    )


# Explanations compare a recommendation with this many recent reads.
EXPLAIN_RECENT = 50

# One place per list is explored (see exploration.py). Can be turned
# off with NEWSSPHERE_EXPLORE=0.
EXPLORE = os.environ.get("NEWSSPHERE_EXPLORE", "1") != "0"
_rng = np.random.default_rng()


# A reader known only by their topics gets articles from those topics
# first. The model alone leans to what MIND readers clicked most
# (entertainment, crime), whatever the topics were.
TOPIC_CANDIDATES = 10


def followed_first(recommendations, category_of, topics, extra=()):
    """
    The recommendations in the followed topics, in the model's order,
    then `extra` (more picks from those topics), then the rest.
    """

    categories = topic_categories(topics)

    if not categories:
        return recommendations

    def followed(news_id):
        category = category_of(news_id)
        return category is not None and str(category).upper() in categories

    shown = {news_id for news_id, _ in recommendations}

    return (
        [pick for pick in recommendations if followed(pick[0])]
        + [pick for pick in extra if pick[0] not in shown]
        + [pick for pick in recommendations if not followed(pick[0])]
    )


def topic_categories(topics):
    return {
        category for topic in topics for category in TOPICS.get(topic, [])
    }


def newest_in_topics(live, topics, grouped, excluded, count):
    """
    The newest live English articles of the followed topics, taken from
    each topic in turn and one per story: [(news_id, 0.0), ...].
    """

    def published(row):
        try:
            return parsedate_to_datetime(str(row.get("Published_Date"))).timestamp()
        except (TypeError, ValueError, IndexError, OverflowError):
            return 0.0

    columns = []

    for topic in topics:
        categories = topic_categories([topic])
        columns.append(sorted(
            (
                row for row in live.rows.values()
                if str(row.get("Category")).upper() in categories
                and in_languages(row, (language.ENGLISH,))
            ),
            key=published,
            reverse=True,
        ))

    picks, stories = [], set()

    for i in range(max((len(column) for column in columns), default=0)):
        for column in columns:
            if len(picks) >= count:
                return picks
            if i >= len(column):
                continue
            news_id = column[i]["News_ID"]
            story = grouped.of_article.get(news_id)
            key = story.id if story is not None else news_id
            if news_id in excluded or key in stories:
                continue
            stories.add(key)
            picks.append((news_id, 0.0))

    return picks


def topic_of(category):
    return next(
        (
            name for name, categories in TOPICS.items()
            if category in categories
        ),
        None
    )


def explain(recommendations, articles, vector_of, title_of):
    """
    For every recommended article, the read article most similar to it.

    Args:
        articles: news_id -> live article dict or None, oldest first.
        vector_of: Function (news_id, article) -> vector or None, in
            the space the recommender used.
        title_of: Function (news_id, article) -> title.

    Returns news_id -> title of that read article.
    """

    read = [
        (title_of(news_id, article), vector)
        for news_id, article in list(articles.items())[-EXPLAIN_RECENT:]
        for vector in [vector_of(news_id, article)]
        if vector is not None and np.any(vector) and title_of(news_id, article)
    ]

    if not read:
        return {}

    titles = [title for title, _ in read]
    matrix = np.stack([vector for _, vector in read]).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    result = {}

    for news_id, article in recommendations:
        vector = vector_of(news_id, article)

        if vector is None or not np.any(vector):
            continue

        result[news_id] = titles[int(np.argmax(matrix @ vector))]

    return result


def explore_pick(seen, included, live, languages=language.DEFAULT):
    """
    A live article for the exploration place, or None.
    """

    candidates = [
        news_id for news_id, row in live.rows.items()
        if news_id not in seen and news_id not in included
        and in_languages(row, languages)
    ]

    return exploration.thompson_pick(
        candidates, user_store.article_outcomes(candidates), _rng
    )


# Share of the list in other languages, for readers of English and Hindi.
OTHER_LANGUAGE_SHARE = 0.4


def other_language_picks(articles, live, languages, count, excluded, grouped,
                         topics=(), about=()):
    """
    Live articles in the reader's languages other than English, ranked by
    multilingual.py: [(news_id, score, reason)], one per story.

    Args:
        articles: The reading history, news_id -> article dict or None.
    """

    wanted = [code for code in languages if code != language.ENGLISH]

    if not wanted or count <= 0:
        return []

    data = historical_data()
    read = []

    for news_id, article in articles.items():
        if article is None:
            article = data.article(news_id) or {}

        read.append((article.get("Title"), article.get("Category")))

    if not read:
        # A new reader: their chosen topics stand in for what they read.
        read = [(topic.title(), TOPICS[topic][0]) for topic in topics if topic in TOPICS]

    # The About me phrases count as read headlines here too.
    read += [(phrase, None) for phrase in about]

    candidates = [
        (news_id, row) for news_id, row in live.rows.items()
        if news_id not in articles and news_id not in excluded
        and in_languages(row, wanted)
    ]
    ranked = multilingual.rank(read, candidates, topic_of, model=multilingual.encoder())
    reasons = {news_id: reason for news_id, _, reason in ranked}

    for phrase in about:
        for news_id, reason in reasons.items():
            if reason == f"Because you read \u201c{phrase}\u201d":
                reasons[news_id] = about_reason(phrase)

    kept = one_per_story_ids(
        [(news_id, score) for news_id, score, _ in ranked], excluded, grouped
    )[:count]

    return [(news_id, score, reasons[news_id]) for news_id, score in kept]


def interleave(first, second):
    """
    Mix two ranked lists, keeping each one's order and spreading the
    second evenly through the first.
    """

    if not second:
        return list(first)

    if not first:
        return list(second)

    mixed = []
    step = (len(first) + len(second)) / len(second)

    positions = {int(i * step + step / 2) for i in range(len(second))}
    a, b = iter(first), iter(second)

    for position in range(len(first) + len(second)):
        source = b if position in positions else a
        item = next(source, None)

        if item is None:
            item = next(a if source is b else b)

        mixed.append(item)

    return mixed


def get_recommended_news(user_id, top_k=10, min_live=MIN_LIVE_ARTICLES,
                         languages=None):
    """
    Return personalized articles, or an empty list if nothing is
    known about the user yet. Every article has a "Source" (model,
    topics or explore) and a "Reason" to show.
    """

    user_id = str(user_id)
    languages = languages or reader_languages(user_id)

    data = historical_data()
    live = current_live_news()
    model = neural.recommender()
    articles, from_topics = reading_history(user_id)
    grouped = current_stories()

    if model is not None:
        def vector_of(news_id, article):
            return model.article_vector(news_id, article)

        def encode(phrases):
            return [model.encode_live(phrase, None) for phrase in phrases]
    else:
        def vector_of(news_id, article):
            vector = live.embeddings.get(news_id)
            return data.embedding(news_id) if vector is None else vector

        encode = data.text_vectors

    about = about_vectors(user_id, encode)

    # Places for news in other languages (multilingual.py).
    other_count = 0

    if any(code != language.ENGLISH for code in languages):
        other_count = (
            top_k if language.ENGLISH not in languages
            else max(1, round(OTHER_LANGUAGE_SHARE * top_k))
        )

    recommendations = []

    if language.ENGLISH in languages:
        # A reader known only by their topics: rank more than needed, so
        # enough of the list can come from those topics.
        wanted = (
            top_k * TOPIC_CANDIDATES
            if from_topics and user_store.get_topics(user_id) else top_k
        )
        # Both show one report per story (one_per_story_ids).
        recommendations = (
            simple_recommendations(user_id, live, wanted, min_live, about)
            if model is None
            else neural_recommendations(
                model, user_id, live, wanted, min_live, about
            )
        )

        if from_topics:
            followed = user_store.get_topics(user_id)
            recommendations = followed_first(
                recommendations,
                lambda news_id: (
                    live.rows.get(news_id) or data.article(news_id) or {}
                ).get("Category"),
                followed,
                newest_in_topics(
                    live, followed, grouped,
                    set(articles) | {news_id for news_id, _ in recommendations},
                    top_k,
                ),
            )[:top_k]

    other = []
    topics = user_store.get_topics(user_id)

    if other_count and (recommendations or articles or topics or about):
        other = other_language_picks(
            articles, live, languages, other_count,
            {news_id for news_id, _ in recommendations}, grouped, topics,
            [phrase for phrase, _ in about],
        )

    if not recommendations and not other:
        return []

    recommendations = interleave(
        recommendations[:top_k - len(other)],
        [(news_id, score) for news_id, score, _ in other],
    )
    seen_stories = {
        grouped.of_article[news_id].id
        for news_id, _ in recommendations if news_id in grouped.of_article
    }

    # Not read anything yet: known by the topics, or by the About me
    # alone.
    source = (
        "model" if not from_topics
        else "topics" if topics or not about
        else "about"
    )
    sources = {news_id: source for news_id, _ in recommendations}
    other_reasons = {news_id: reason for news_id, _, reason in other}

    for news_id in other_reasons:
        sources[news_id] = "model"

    if EXPLORE and top_k > exploration.POSITION:
        covered = {
            article["News_ID"]
            for story_id in seen_stories
            for article in grouped.by_id[story_id].articles
        }
        picked = explore_pick(set(articles), set(sources) | covered, live, languages)

        if picked is not None:
            recommendations = exploration.insert(
                recommendations, (picked, 0.0)
            )
            sources[picked] = "explore"

    def article_of(news_id):
        row = live.rows.get(news_id)
        return live_article(row) if row is not None else data.article(news_id)

    shown = [(news_id, article_of(news_id)) for news_id, _ in recommendations]
    followed = set(topics) if from_topics else set()

    # The About me phrases are compared like read articles, under keys
    # that cannot be a news ID.
    written = {f"about:{i}": (phrase, vector) for i, (phrase, vector) in enumerate(about)}
    read = dict.fromkeys(written) if from_topics else {**articles, **dict.fromkeys(written)}

    def read_vector(news_id, article):
        if news_id in written:
            return written[news_id][1]
        return vector_of(news_id, article)

    def read_title(news_id, article):
        if news_id in written:
            return about_reason(written[news_id][0])
        return (
            headline(article) if article and article.get("Title")
            else data.titles.get(news_id)
        )

    reasons = {
        news_id: (
            title if title.startswith("Matches your About me")
            else f"Because you read \u201c{title}\u201d"
        )
        for news_id, title in explain(
            [
                (news_id, article) for news_id, article in shown
                if sources[news_id] in ("model", "topics", "about")
                and news_id not in other_reasons
                and (not from_topics or about)
            ],
            read,
            read_vector,
            read_title,
        ).items()
    }

    recommended_news = []

    for (news_id, score), (_, article) in zip(recommendations, shown):
        article["Recommendation_Score"] = score
        article["Source"] = sources[news_id]

        if sources[news_id] == "explore":
            article["Reason"] = "Something new to try"
        elif news_id in other_reasons:
            article["Reason"] = other_reasons[news_id]
        elif sources[news_id] == "topics" and topic_of(article.get("Category")) in followed:
            article["Reason"] = (
                f"Because you follow {topic_of(article.get('Category')).title()}"
            )
        elif news_id in reasons:
            article["Reason"] = reasons[news_id]
        elif sources[news_id] == "topics":
            article["Reason"] = "Popular with readers of your topics"

        story = grouped.of_article.get(news_id)

        if story is not None:
            article["Story_ID"] = story.id
            article["Story_Publishers"] = len(story.publishers)

        recommended_news.append(article)

    return recommended_news


def record_impressions(user_id, articles):
    """
    Remember what was shown, for the bandit and the insights page.
    """

    user_store.log_impressions(
        str(user_id),
        [(article["News_ID"], article.get("Source", "model")) for article in articles]
    )
