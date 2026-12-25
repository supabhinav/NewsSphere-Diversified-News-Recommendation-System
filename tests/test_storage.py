"""
Readers' data in both databases. The Postgres tests run when
TEST_DATABASE_URL names an empty test database (CI starts one); they are
skipped otherwise.
"""

import os
import time

import numpy as np
import pytest

from backend import digest_mail, google_login, storage, user_store

POSTGRES_URL = os.environ.get("TEST_DATABASE_URL")
DATABASES = ["sqlite"] + (["postgres"] if POSTGRES_URL else [])


@pytest.fixture(params=DATABASES)
def store(request, tmp_path, monkeypatch):
    monkeypatch.setattr(user_store, "CLICKS_PATH", str(tmp_path / "readers.db"))
    monkeypatch.setattr(user_store, "USERS_PATH", str(tmp_path / "users.json"))

    if request.param == "postgres":
        monkeypatch.setenv("DATABASE_URL", POSTGRES_URL)
        storage.forget_schema()
        _drop_tables()
    else:
        monkeypatch.delenv("DATABASE_URL", raising=False)

    yield request.param

    if request.param == "postgres":
        _drop_tables()
        storage.forget_schema()


def _drop_tables():
    import psycopg

    with psycopg.connect(POSTGRES_URL, autocommit=True) as connection:
        for table in ("users", "clicks", "topics", "languages", "impressions",
                      "follows", "assistant", "profiles", "emails", "photos",
                      "google_accounts", "digest_settings", "digest_sends"):
            connection.execute(f"DROP TABLE IF EXISTS {table}")


def test_accounts(store):
    assert user_store.register("asha", "pw-1")
    assert not user_store.register("asha", "other")
    assert user_store.authenticate("asha", "pw-1")
    assert not user_store.authenticate("asha", "wrong")
    assert not user_store.authenticate("nobody", "pw-1")


def test_clicks_topics_and_languages(store):
    vector = np.arange(4, dtype=np.float32)
    assert user_store.add_click("u", "N1", vector, "A title", "world")
    assert not user_store.add_click("u", "N1", vector)  # Counted once.
    assert user_store.add_click("u", "N2")

    clicks = user_store.get_clicks("u")
    assert [c[0] for c in clicks] == ["N1", "N2"]
    assert np.array_equal(clicks[0][1], vector) and clicks[1][1] is None
    assert clicks[0][2] == {"Title": "A title", "Category": "world"}
    assert user_store.get_click_counts() == {"N1": 1, "N2": 1}

    user_store.set_topics("u", ["sports", "world", "sports"])
    assert user_store.get_topics("u") == ["sports", "world"]
    user_store.set_languages("u", ["en", "hi"])
    assert user_store.get_languages("u") == ["en", "hi"]


def test_impressions_and_outcomes(store):
    user_store.log_impressions("u", [("N1", "model"), ("N2", "explore")], now=100.0)
    user_store.log_impressions("v", [("N1", "model")], now=100.0)
    user_store.add_click("u", "N1")

    outcomes = user_store.article_outcomes(["N1", "N2"])
    assert outcomes == {"N1": (2, 1), "N2": (1, 0)}
    assert all(type(n) is int for pair in outcomes.values() for n in pair)
    assert user_store.source_outcomes() == {"model": (2, 1), "explore": (1, 0)}
    assert user_store.activity()["impressions"] == 3


def test_follows_and_assistant(store):
    user_store.follow_story("u", "N1", 3, now=1.0)
    user_store.follow_story("u", "N1", 5, now=2.0)  # Following again updates it.
    assert user_store.followed_stories("u") == {"N1": 5}
    user_store.mark_story_seen("u", ["N1"], 7)
    assert user_store.followed_stories("u") == {"N1": 7}
    user_store.unfollow_story("u", ["N1"])
    assert user_store.followed_stories("u") == {}

    user_store.log_question("u", "What happened?", answer="{}", input_tokens=10,
                            output_tokens=5, now=50.0)
    user_store.log_question("u", "And then?", error="busy", now=60.0)
    assert user_store.questions_since(55.0, "u") == 1
    assert [t["question"] for t in user_store.conversation("u")] == [
        "What happened?", "And then?"]
    assert user_store.assistant_usage() == {
        "questions": 2, "answered": 1, "input_tokens": 10, "output_tokens": 5}
    user_store.clear_conversation("u")
    assert user_store.conversation("u") == []


def test_profile_about_email_and_photo(store):
    from io import BytesIO

    from PIL import Image

    user_store.set_about("u", "Space missions, NASA")
    user_store.set_about("u", "Cricket")  # Replaced, not added.
    assert user_store.get_about("u") == "Cricket"

    user_store.set_email("u", "u@Example.com")
    assert user_store.get_email("u") == "u@example.com"
    user_store.set_email("u", "")
    assert user_store.get_email("u") == ""

    image = BytesIO()
    Image.new("RGB", (300, 200), (10, 20, 30)).save(image, "PNG")
    user_store.set_photo("u", image.getvalue(), now=1.0)
    user_store.set_photo("u", image.getvalue(), now=2.0)
    jpeg, version = user_store.get_photo("u")
    assert isinstance(jpeg, bytes) and jpeg[:2] == b"\xff\xd8"  # A JPEG.
    assert version == 2.0 and user_store.photo_version("u") == 2.0

    user_store.set_photo("u", None)
    assert user_store.get_photo("u") is None
    assert user_store.get_about("other") == "" and user_store.get_photo("other") is None


def test_confirmed_email_google_and_digest(store):
    user_store.set_email("u", "U@example.com")
    assert user_store.accounts_with_email("u@example.com") == []
    assert not user_store.verify_email("u", "other@example.com")
    assert user_store.verify_email("u", "U@example.com")
    assert user_store.accounts_with_email("u@EXAMPLE.com") == [("u", "U@example.com")]
    user_store.set_email("u", "U@example.com")
    assert user_store.verified_email("u") == "U@example.com"

    assert google_login.link("u", "g1", has_password=False)
    assert not google_login.link("v", "g1") and not google_login.link("u", "g2")
    assert not google_login.unlink("u")
    google_login.password_was_set("u")
    assert google_login.unlink("u") and google_login.user_of("g1") is None

    digest_mail.subscribe("u", 8, "Asia/Kolkata", now=1.0)
    assert [tuple(row) for row in digest_mail._subscribers()] == [
        ("u", "U@example.com", 8, "Asia/Kolkata", 1.0)]
    assert digest_mail._claim("u", "2026-12-23", 1.0)
    assert not digest_mail._claim("u", "2026-12-23", 2.0)
    digest_mail._finish("u", "2026-12-23", "failed")
    assert digest_mail._claim("u", "2026-12-23", 3.0)
    assert digest_mail._sent_last_day(4.0) == 1


def test_recent_clicks_compare_with_what_each_reader_usually_does(store):
    now = time.time()
    # u opens one of two articles, v opens both, w none, x long ago.
    for user in ("u", "v", "w"):
        user_store.log_impressions(user, [("N1", "model"), ("N2", "model")], now=now - 60)
    user_store.log_impressions("u", [("N1", "model")], now=now - 30)  # Shown again.
    user_store.log_impressions("x", [("N3", "model")], now=now - 9000)

    for user, news_id in (("u", "N1"), ("v", "N1"), ("v", "N2"), ("x", "N3")):
        user_store.add_click(user, news_id)

    clicks = user_store.recent_clicks(now - 3600)
    assert clicks == {"N1": (2, 1.5), "N2": (1, 1.5)}
    assert user_store.recent_clicks(now + 60) == {}
