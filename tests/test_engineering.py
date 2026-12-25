"""
Serving under load: new data is prepared before it is shown, one thread
builds while others use the previous version, restarts do not refetch.
"""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from backend import database, live_news, news_search, stories
from tests.test_app import client, post, refresh  # noqa: F401
from tests.test_stories import EVENT


def news_published(monkeypatch, *hours_ago):
    dates = [str(pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=h)) for h in hours_ago]
    monkeypatch.setattr(live_news, "load", lambda: live_news.LiveNews(
        articles=pd.DataFrame({"Published_Date": dates})
    ))


def test_restart_does_not_refetch_fresh_news(monkeypatch):
    now = 1000.0
    news_published(monkeypatch, 30, 0.1)
    monkeypatch.setattr(live_news, "_modified", lambda path: int((time.time() - 600) * 1e9))
    assert abs(live_news.first_refresh_due(now) - (now + live_news.REFRESH_SECONDS - 600)) < 2

    monkeypatch.setattr(live_news, "_modified", lambda path: int((time.time() - 10 * 3600) * 1e9))
    assert live_news.first_refresh_due(now) == now

    monkeypatch.setattr(live_news, "_modified", lambda path: None)
    assert live_news.first_refresh_due(now) == now


def test_old_news_in_a_new_file_is_refetched(monkeypatch):
    # A hosted site restarted: the news it was deployed with, saved just now.
    now = 1000.0
    monkeypatch.setattr(live_news, "_modified", lambda path: int(time.time() * 1e9))
    # One feed is ahead of time, which does not make the news fresh.
    news_published(monkeypatch, 144, 150, -5)

    assert live_news.first_refresh_due(now) == now
    assert live_news.age_seconds() > 143 * 3600


def test_news_is_kept_fresh_without_visitors(monkeypatch):
    calls = []

    def refresh_if_due():
        calls.append(1)
        if len(calls) == 1:
            raise OSError("a failed check does not stop the next ones")

    class Stop(Exception):
        pass

    def sleep(seconds):
        if len(calls) == 3:
            raise Stop

    monkeypatch.setattr(live_news.time, "sleep", sleep)

    with pytest.raises(Stop):
        live_news.keep_fresh(refresh_if_due)

    assert len(calls) == 3


def test_new_news_is_prepared_before_it_is_shown(client, monkeypatch):
    seen = []

    def hook(fresh):
        # Readers still get the old news while this runs.
        seen.append((fresh, live_news.load() is fresh, len(fresh.articles)))

    monkeypatch.setattr(live_news, "_warm_up_hooks", [hook, database.warm_up])
    stories._cache.clear()
    now = pd.Timestamp.now(tz="UTC")
    rows = [dict(a, Published_Date=now.strftime("%a, %d %b %Y %H:%M:%S GMT")) for a in EVENT]
    assert refresh(monkeypatch, pd.DataFrame(rows))

    fresh, visible_during_hook, count = seen[0]
    assert not visible_during_hook and count == len(EVENT)
    assert live_news.load() is fresh  # Swapped in afterwards.
    # Stories were built by the warm-up, so this is a cache hit.
    assert stories._cache["key"][0] == id(fresh.articles)


def test_one_builder_others_get_the_previous_stories(monkeypatch):
    old_live = SimpleNamespace(articles=pd.DataFrame(EVENT[:2]))
    new_live = SimpleNamespace(articles=pd.DataFrame(EVENT))
    stories._cache.clear()
    previous = stories.current(old_live)

    started, release = threading.Event(), threading.Event()
    builds = []
    real_build = stories._build

    def slow_build(live, vector_of, previous=None):
        builds.append(1)
        started.set()
        release.wait(5)
        return real_build(live, vector_of, previous)

    monkeypatch.setattr(stories, "_build", slow_build)
    result = {}
    builder = threading.Thread(target=lambda: result.setdefault("new", stories.current(new_live)))
    builder.start()
    started.wait(5)

    # While the build runs, another request is served at once, with the old stories.
    assert stories.current(new_live) is previous
    release.set()
    builder.join(5)

    assert len(builds) == 1
    assert stories.current(new_live) is result["new"] is not previous


def test_search_index_is_built_once(monkeypatch):
    grouped = stories.Stories(stories.build_stories(EVENT))
    calls = []
    real = news_search.SearchIndex
    monkeypatch.setattr(news_search, "SearchIndex", lambda s: calls.append(1) or real(s))
    news_search._cache.clear()

    threads = [threading.Thread(target=news_search.index_for, args=(grouped,)) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(calls) == 1


def test_metrics_page(client):
    client.get("/login")
    page = client.get("/metrics")
    text = page.get_data(as_text=True)

    assert page.status_code == 200 and page.mimetype == "text/plain"
    assert 'newssphere_requests_total{endpoint="login",method="GET",status="200"}' in text
    assert 'newssphere_request_seconds_bucket{endpoint="login",le="+Inf"}' in text
    assert "newssphere_live_articles" in text


def test_metrics_token(client, monkeypatch):
    monkeypatch.setenv("METRICS_TOKEN", "secret-token")
    assert client.get("/metrics").status_code == 401
    page = client.get("/metrics", headers={"Authorization": "Bearer secret-token"})
    assert page.status_code == 200


def test_request_id(client):
    given = client.get("/login", headers={"X-Request-ID": "abc123-from-proxy"})
    assert given.headers["X-Request-ID"] == "abc123-from-proxy"

    # Ids with other characters (spaces, quotes) are replaced.
    made = client.get("/login", headers={"X-Request-ID": 'bad id "quoted"'})
    assert len(made.headers["X-Request-ID"]) == 16


def test_signups_limited_per_address(client, monkeypatch):
    from backend import app as app_module, security

    monkeypatch.setattr(app_module, "signups", security.LoginLimiter(attempts=2, window=3600))

    def sign_up(name):
        post(client, "/signup", username=name, password="pw-123456",
             confirm_password="pw-123456")
        return client.get("/signup").get_data(as_text=True)

    assert "Account created" in sign_up("first_reader")
    assert "Account created" in sign_up("second_reader")
    assert "Too many accounts" in sign_up("third_reader")


def test_new_articles_are_encoded_in_batches():
    from backend import neural

    single, batches = [], []

    def encode_text(category, subcategory, title):
        single.append(title)
        return np.ones(3, dtype=np.float32)

    def encode_texts(texts):
        batches.append(len(texts))
        return np.ones((len(texts), 3), dtype=np.float32)

    model = neural.NeuralRecommender(
        None, encode_text, 5, ["N1"], np.zeros((1, 3)), encode_texts=encode_texts
    )
    articles = [{"News_ID": f"L{i}", "Title": f"Headline {i}", "Category": "world"}
                for i in range(70)]
    articles.append({"News_ID": "N1", "Title": "Dataset article"})  # Has a vector.

    assert model.prepare_live(articles, batch_size=32, pause=0) == 70
    assert batches == [32, 32, 6]

    # Pages then find every vector ready, without encoding one by one.
    for article in articles[:70]:
        assert model.article_vector(article["News_ID"], article) is not None
    assert single == []
    assert model.prepare_live(articles, pause=0) == 0


def test_old_story_links_still_work_after_a_refresh():
    a = stories.build_stories(EVENT[:2])
    b = stories.build_stories(EVENT)
    old = stories.Stories(a)
    old_id = a[0].id
    new = stories.Stories(b, previous=old)

    found = new.find(old_id)
    assert found is not None and any(
        x["News_ID"] == a[0].articles[0]["News_ID"] for x in found.articles
    )
    assert new.find("s-unknown") is None


def test_topic_readers_get_their_topics_first():
    from backend import recommend

    categories = {"a": "CRIME", "b": "SPORTS", "c": "WORLD NEWS", "d": "Sports"}
    picks = [("a", 0.9), ("b", 0.8), ("c", 0.7), ("d", 0.6)]

    assert recommend.followed_first(picks, categories.get, ["sports"]) == [
        ("b", 0.8), ("d", 0.6), ("a", 0.9), ("c", 0.7),
    ]
    # No known topic: the model's order stays.
    assert recommend.followed_first(picks, categories.get, []) == picks
