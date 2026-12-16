"""
Run with: python -m pytest

Uses a small made-up dataset in a temporary folder, so neither the real
data files nor the network are touched.
"""

import json
import pickle

import numpy as np
import pandas as pd
import pytest

from backend import database, live_news, user_store
from backend.app import app
from backend.collaborative import CollaborativeModel
from backend.content_based import ArticleIndex
from backend.diversity_ReRank import diversity_re_rank

TOPICS = ["SPORTS", "TECH", "HEALTH"]


def make_live(news_ids, date):
    return pd.DataFrame([
        {
            "News_ID": news_id,
            "Title": f"{category} live {news_id}",
            "Description": f"{category} words",
            "Category": category,
            "Published_Date": date,
            "Publisher": "Paper",
            "URL": f"https://example.com/{news_id}",
        }
        for news_id, category in news_ids
    ])


@pytest.fixture
def client(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    ids = [f"N{i}" for i in range(60)]
    topics = [TOPICS[i % 3] for i in range(60)]

    pd.DataFrame({
        "News_ID": ids,
        "Category": topics,
        "Title": [f"{t} story {i}" for i, t in enumerate(topics)],
        "Abstract": [None] + [f"{t} words" for t in topics[1:]],
        "URL": "https://example.com",
    }).to_csv(tmp_path / "news.csv", index=False)

    # N999 has an embedding but no entry in news.csv.
    vectors = np.array(
        [np.eye(3)[i % 3] for i in range(60)] + [np.eye(3)[0]]
    ) + rng.normal(0, 0.05, (61, 3))

    with open(tmp_path / "emb.pkl", "wb") as f:
        pickle.dump({"news_ids": ids + ["N999"], "embeddings": vectors}, f)

    pd.DataFrame({
        "user_id": ["U1", "U2", "U3"],
        "Train_History": [
            "['N0', 'N3', 'N0']",
            "['N0', 'N3', 'N6', 'N999']",
            "['N1', 'N4']",
        ],
    }).to_csv(tmp_path / "behaviour.csv", index=False)

    (tmp_path / "freq.json").write_text(json.dumps({"N5": 9, "N7": 4}))

    for module, name, file in [
        (database, "NEWS_DATA_PATH", "news.csv"),
        (database, "NEWS_EMBEDDINGS_PATH", "emb.pkl"),
        (database, "BEHAVIOUR_DATA_PATH", "behaviour.csv"),
        (database, "NEWS_FREQUENCY_PATH", "freq.json"),
        (live_news, "LIVE_NEWS_PATH", "live.csv"),
        (live_news, "LIVE_EMBEDDINGS_PATH", "live.pkl"),
        (user_store, "USERS_PATH", "users.json"),
        (user_store, "CLICKS_PATH", "clicks.db"),
    ]:
        monkeypatch.setattr(module, name, str(tmp_path / file))

    monkeypatch.setattr(live_news, "_embedder", None)
    monkeypatch.setattr(live_news, "refresh_in_background", lambda *a: None)
    database._load_historical_data.cache_clear()

    yield app.test_client()

    database._load_historical_data.cache_clear()


def ids_of(articles):
    return [article["News_ID"] for article in articles]


# ------------------------------------------------------------
# Accounts
# ------------------------------------------------------------

def sign_up(client, username, password="secret"):
    return client.post("/signup", data={
        "username": username,
        "password": password,
        "confirm_password": password,
    })


def log_in(client, username, password="secret"):
    return client.post(
        "/login",
        data={"username": username, "password": password}
    )


def test_signup_form_uses_the_field_the_server_reads(client):
    assert b'name="username"' in client.get("/signup").data


def test_signup_login_and_hashing(client):
    assert sign_up(client, "asha").location == "/login"
    assert log_in(client, "asha", "wrong").location == "/login"
    assert log_in(client, "asha").location == "/"

    assert user_store.load_users()["asha"].startswith("pbkdf2:")


def test_old_plain_text_password_is_upgraded(client):
    user_store.save_users({"old": "secret"})

    assert database.authenticate_user("old", "nope") is None
    assert database.authenticate_user("old", "secret") == "old"
    assert user_store.load_users()["old"] != "secret"
    assert database.authenticate_user("old", "secret") == "old"


def test_dataset_users_cannot_be_claimed(client):
    assert sign_up(client, "U1").location == "/signup"
    assert user_store.load_users() == {}


def test_unreadable_user_file_is_not_overwritten(client):
    with open(user_store.USERS_PATH, "w") as f:
        f.write("{broken")

    sign_up(client, "asha")

    with open(user_store.USERS_PATH) as f:
        assert f.read() == "{broken"


# ------------------------------------------------------------
# Recommendations
# ------------------------------------------------------------

def test_dataset_user_recommendations(client):
    articles = database.get_recommended_news("U1", top_k=5)
    ids = ids_of(articles)

    assert len(set(ids)) == 5
    assert not {"N0", "N3", "N999"} & set(ids)
    assert "N6" in ids
    assert any(article["Recommendation_Score"] > 0 for article in articles)


def test_new_user_gets_personalized_after_clicks(client):
    assert database.get_recommended_news("new") == []

    assert database.track_news_click("new", "N1")
    assert not database.track_news_click("new", "N1")
    assert database.track_news_click("new", "N4")

    articles = database.get_recommended_news("new", top_k=5)

    assert not {"N1", "N4"} & set(ids_of(articles))
    assert articles[0]["Category"] == "TECH"


def test_collaborative_score_uses_neighbours():
    model = CollaborativeModel({
        "a": ["x", "y", "p"],
        "b": ["x", "y", "p", "q"],
        "c": ["z"],
    })
    scores = model.scores(["x", "y"])

    assert scores["p"] == pytest.approx(1.0)
    assert 0 < scores["q"] < scores["p"]
    assert "z" not in scores and "x" not in scores


def test_diversity_prefers_a_different_article():
    vectors = {
        "a": np.array([1.0, 0.0]),
        "copy": np.array([1.0, 0.0]),
        "other": np.array([0.0, 1.0]),
    }
    ranked = [("a", 1.0), ("copy", 0.9), ("other", 0.5)]

    diverse = diversity_re_rank(ranked, vectors, 2, lambda_div=0.5)
    relevant = diversity_re_rank(ranked, vectors, 2, lambda_div=0.0)

    assert diverse == [("a", 1.0), ("other", 0.5)]
    assert relevant == ranked[:2]


# ------------------------------------------------------------
# Live and trending news
# ------------------------------------------------------------

def test_live_articles_keep_a_place():
    live_index = ArticleIndex(
        ["live_far", "live_near", "live_seen"],
        np.array([[0.0, 1.0], [1.0, 0.1], [1.0, 0.0]])
    )
    profile = np.array([1.0, 0.0])
    ranked = [("N1", 0.9), ("N2", 0.8), ("N3", 0.7)]

    def ids(recommendations):
        result = database.add_live_articles(
            recommendations, profile, {"live_seen"}, live_index, 3
        )
        return [news_id for news_id, _ in result]

    assert ids(ranked) == ["N1", "live_near", "live_far"]
    assert ids([("N1", 0.9), ("N2", 0.8), ("live_near", 0.7)]) == [
        "N1", "live_near", "live_far"
    ]

    # Nothing to add: no live news, or nothing known about the user.
    assert database.add_live_articles(
        ranked, profile, set(), None, 3
    ) == ranked
    assert database.add_live_articles(
        ranked, None, set(), live_index, 3
    ) == ranked


def refresh(monkeypatch, fetched):
    monkeypatch.setattr(
        live_news,
        "fetch_live_news",
        lambda max_per_category: fetched
    )
    data = database.historical_data()
    return live_news.refresh(
        data.news,
        data.embedding_rows,
        data.embeddings
    )


def test_trending_without_live_news(client):
    assert ids_of(database.get_trending_news(2)) == ["N5", "N7"]


def test_live_news_refresh(client, monkeypatch):
    now = pd.Timestamp.now(tz="UTC")
    old = now - pd.Timedelta(days=30)

    assert refresh(monkeypatch, make_live([("old", "TECH")], str(old)))
    assert "old" in live_news.load().rows

    new = make_live(
        [("s1", "SPORTS"), ("s2", "SPORTS"), ("t1", "TECH")],
        str(now)
    )
    assert refresh(monkeypatch, new)

    live = live_news.load()
    assert set(live.rows) == {"s1", "s2", "t1"} == set(live.index.news_ids)

    # A failed fetch keeps what is saved.
    assert not refresh(monkeypatch, pd.DataFrame())
    assert len(live_news.load().articles) == 3

    # One per category first; the most read article leads its category.
    database.track_news_click("new", "s2")
    assert ids_of(database.get_trending_news()) == ["s2", "t1", "s1"]

    # Live articles can be recommended, and clicks on them count.
    assert "s1" in ids_of(database.get_recommended_news("new", 20))


# ------------------------------------------------------------
# Pages
# ------------------------------------------------------------

def test_pages(client):
    assert client.get("/").location == "/login"

    sign_up(client, "asha")
    log_in(client, "asha")

    home = client.get("/")
    assert home.status_code == 200
    assert b"No recommendations yet" in home.data

    # N0 has no abstract in the dataset.
    article = client.get("/news/N0")
    assert article.status_code == 200
    assert b">nan<" not in article.data.replace(b" ", b"").replace(b"\n", b"")

    assert b"No recommendations yet" not in client.get("/").data
    assert client.get("/recommendations").status_code == 200
    assert client.get("/news/missing").status_code == 404
