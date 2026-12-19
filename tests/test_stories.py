"""
Stories: RSS feeds, grouping reports of one event, the story pages,
following a story and the daily digest.
"""

import numpy as np
import pandas as pd
import pytest

from backend import database, rss, stories, user_store
from tests.test_app import client, log_in, post, refresh, sign_up  # noqa: F401


FEED = b"""<?xml version="1.0"?>
<rss><channel>
<item><title>Older &amp; quieter</title><link>https://example.com/a</link>
<pubDate>Fri, 18 Dec 2026 08:00:00 GMT</pubDate><description>Plain text.</description></item>
<item><title>Newest story</title><link>https://example.com/b</link>
<pubDate>2026-12-18T15:30:00+05:30</pubDate>
<description>&lt;img src="x.jpg"&gt; Text with &lt;b&gt;tags&lt;/b&gt;.</description></item>
<item><title>No date</title><link>https://example.com/c</link></item>
</channel></rss>"""


def test_parse_feed():
    articles = rss.parse_feed(FEED, "Paper", "WORLD", limit=5)

    assert [a["Title"] for a in articles] == ["Newest story", "Older & quieter"]
    assert articles[0]["Description"] == "Text with tags ."
    assert articles[0]["Published_Date"] == "Fri, 18 Dec 2026 10:00:00 GMT"
    assert articles[0]["News_ID"].startswith("live_")
    assert rss.parse_feed(FEED, "Paper", "WORLD", limit=1)[0]["Title"] == "Newest story"


def article(news_id, title, publisher, hours, category="WORLD", description=""):
    date = pd.Timestamp("2026-12-18 12:00", tz="UTC") + pd.Timedelta(hours=hours)
    return {
        "News_ID": news_id, "Title": title, "Publisher": publisher,
        "Category": category, "Description": description, "URL": "u",
        "Published_Date": date.strftime("%a, %d %b %Y %H:%M:%S GMT"),
    }


EVENT = [
    article("a1", "Coal mine blast in Bengal kills 42 workers", "Paper A", 0,
            description="A coal mine blast in Bengal killed 42 workers. Rescue teams are still searching the coal mine."),
    article("a2", "Bengal coal mine blast: death toll rises to 42", "Paper B", 2,
            description="The death toll from the coal mine blast in Bengal rose to 42. The government ordered an inquiry."),
    article("a3", "Panel to probe Bengal coal mine blast after 42 deaths", "Paper C", 5),
    article("b1", "Cricket auction sets a new record price", "Paper A", 1, "SPORTS"),
    article("c1", "Central bank holds interest rates steady", "Paper B", 3, "BUSINESS"),
]


def test_reports_of_one_event_are_grouped():
    grouped = stories.build_stories(EVENT, now=pd.Timestamp("2026-12-18 20:00", tz="UTC"))

    biggest = grouped[0]
    assert {a["News_ID"] for a in biggest.articles} == {"a1", "a2", "a3"}
    assert biggest.publishers == ["Paper A", "Paper B", "Paper C"]
    assert biggest.first < biggest.last
    assert len(grouped) == 3
    assert "42" in biggest.summary


def test_far_apart_reports_are_not_grouped():
    similar = np.ones((2, 2))
    assert len(set(stories.group(similar, hours=[0, 200]))) == 2
    assert len(set(stories.group(similar, hours=[0, 10]))) == 1


def test_coverage_and_timeline():
    story = stories.build_stories(EVENT[:3])[0]
    coverage = stories.compare_coverage(story)

    assert [row["publisher"] for row in coverage] == ["Paper A", "Paper B", "Paper C"]
    assert coverage[0]["delay_hours"] == 0 and coverage[2]["delay_hours"] == 5
    assert "panel" in coverage[2]["own_words"]

    entries = stories.timeline(story)
    assert entries[0]["new_words"] == []
    assert "probe" in entries[2]["new_words"] and "coal" not in entries[2]["new_words"]


def test_topic_trends():
    grouped = stories.build_stories(EVENT)
    now = pd.Timestamp("2026-12-18 20:00", tz="UTC")
    days, topics = stories.topic_trends(grouped, now=now)

    assert len(days) == 7 and days[-1] == now.normalize()
    assert topics["WORLD"]["counts"][-1] == 3
    assert topics["WORLD"]["stories"][0].size == 3


def live_event(monkeypatch):
    now = pd.Timestamp.now(tz="UTC")
    fetched = pd.DataFrame([
        {**a, "Published_Date": (now - pd.Timedelta(hours=6 - i)).strftime("%a, %d %b %Y %H:%M:%S GMT")}
        for i, a in enumerate(EVENT)
    ])
    assert refresh(monkeypatch, fetched)
    stories._cache.clear()
    return database.current_stories()


def test_lists_show_one_report_per_story(client, monkeypatch):
    grouped = live_event(monkeypatch)
    trending = database.get_trending_news(limit=10)
    event = [a for a in trending if a["News_ID"] in {"a1", "a2", "a3"}]

    assert len(event) == 1
    assert event[0]["Story_Publishers"] == 3
    assert event[0]["Story_ID"] == grouped.of_article["a1"].id


def test_story_pages_and_following(client, monkeypatch):
    sign_up(client, "reader")
    log_in(client, "reader")
    grouped = live_event(monkeypatch)
    story = grouped.of_article["a1"]

    page = client.get("/stories").get_data(as_text=True)
    assert story.title in page

    page = client.get(f"/stories/{story.id}").get_data(as_text=True)
    assert "How each publisher covered it" in page and "Follow this story" in page

    assert client.get("/stories/unknown").status_code == 404
    assert client.post(f"/stories/{story.id}/follow").status_code == 400  # No CSRF token.

    post(client, f"/stories/{story.id}/follow")
    followed = database.followed(client_user(client), grouped)
    assert [(s.id, new) for s, new in followed] == [(story.id, 0)]

    # A new report arrives: the digest says so until the story is opened.
    user_store.mark_story_seen(client_user(client), ["a1"], 1)
    digest = client.get("/digest").get_data(as_text=True)
    assert "2 new reports" in digest

    client.get(f"/stories/{story.id}")
    assert database.followed(client_user(client), grouped)[0][1] == 0

    post(client, f"/stories/{story.id}/follow", action="unfollow")
    assert database.followed(client_user(client), grouped) == []


def client_user(client):
    with client.session_transaction() as session:
        return session["user_id"]


@pytest.mark.parametrize("path", ["/trends", "/digest", "/stories"])
def test_pages_without_live_news(client, path):
    sign_up(client, "reader")
    log_in(client, "reader")
    assert client.get(path).status_code == 200


def test_extractive_summary():
    text = stories.extractive_summary([
        "The river flooded the town overnight. Hundreds of homes were damaged by the flood water.",
        "Flood water damaged hundreds of homes in the town. The mayor asked for help from the state.",
    ], sentences=1)

    assert "homes" in text and "mayor" not in text
