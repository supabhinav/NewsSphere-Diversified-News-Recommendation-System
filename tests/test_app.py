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

from backend import catalogue, database, live_news, neural, recommend, user_store
from backend.app import app
from backend.collaborative import CollaborativeModel
from backend.content_based import ArticleIndex
from backend.diversity_ReRank import diversity_re_rank
from backend.hybrid import hybrid_recommendations

TOPICS = ["SPORTS", "TECH", "HEALTH"]


def make_live(news_ids, date):
    return pd.DataFrame([
        {
            "News_ID": news_id,
            "Title": f"{category} live{news_id} item{news_id}",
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
    from backend import app as app_module, security

    # Every test starts with fresh limits.
    monkeypatch.setattr(app_module, "logins", security.LoginLimiter())
    monkeypatch.setattr(app_module, "signups", security.LoginLimiter(attempts=5, window=3600))
    rng = np.random.default_rng(0)
    ids = [f"N{i}" for i in range(60)]
    topics = [TOPICS[i % 3] for i in range(60)]

    pd.DataFrame({
        "News_ID": ids,
        "Category": topics,
        "Title": [
            f"{t} report{i} number{i}" for i, t in enumerate(topics)
        ],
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
        (catalogue, "NEWS_DATA_PATH", "news.csv"),
        (catalogue, "NEWS_EMBEDDINGS_PATH", "emb.pkl"),
        (catalogue, "BEHAVIOUR_DATA_PATH", "behaviour.csv"),
        (catalogue, "NEWS_FREQUENCY_PATH", "freq.json"),
        (live_news, "LIVE_NEWS_PATH", "live.csv"),
        (live_news, "LIVE_EMBEDDINGS_PATH", "live.pkl"),
        (neural, "MODEL_PATH", "model.pt"),
        (neural, "VECTORS_PATH", "vectors.npz"),
        (neural, "PRETRAINED_PATH", "pretrained.pt"),
        (neural, "SECOND_MODEL_DIR", "second"),
        (user_store, "USERS_PATH", "users.json"),
        (user_store, "CLICKS_PATH", "clicks.db"),
    ]:
        monkeypatch.setattr(module, name, str(tmp_path / file))

    monkeypatch.setattr(live_news, "_embedder", None)
    # Exploration is random; it has its own tests.
    monkeypatch.setattr(recommend, "EXPLORE", False)
    # Failed logins are counted per process.
    import sys
    from backend.security import LoginLimiter
    monkeypatch.setattr(sys.modules["backend.app"], "logins", LoginLimiter())
    monkeypatch.setattr(live_news, "refresh_in_background", lambda *a: None)
    # The publishers' feeds are not fetched in tests.
    monkeypatch.setattr(live_news, "fetch_rss_news", lambda per_feed: pd.DataFrame())
    database._load_historical_data.cache_clear()
    neural._load.cache_clear()

    yield app.test_client()

    database._load_historical_data.cache_clear()
    neural._load.cache_clear()


def ids_of(articles):
    return [article["News_ID"] for article in articles]


# ------------------------------------------------------------
# Accounts
# ------------------------------------------------------------

def csrf(client):
    with client.session_transaction() as session:
        session.setdefault("csrf_token", "test-token")
        return session["csrf_token"]


def post(client, url, **data):
    return client.post(url, data={"csrf_token": csrf(client), **data})


def sign_up(client, username, password="secret-pw", topics=()):
    return post(
        client, "/signup", username=username, password=password,
        confirm_password=password, topics=list(topics)
    )


def log_in(client, username, password="secret-pw"):
    return post(client, "/login", username=username, password=password)


def test_signup_form_uses_the_field_the_server_reads(client):
    assert b'name="username"' in client.get("/signup").data


def test_signup_login_and_hashing(client):
    assert sign_up(client, "asha").location == "/login"
    assert log_in(client, "asha", "wrong").location == "/login"
    assert log_in(client, "asha").location == "/"

    assert user_store.load_users()["asha"].startswith(user_store.HASH_PREFIXES)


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
# Neural model
# ------------------------------------------------------------

@pytest.fixture
def neural_client(client):
    """The app with a small untrained neural model."""

    torch = pytest.importorskip("torch")
    from mind.model import NewsRecommender, save_model
    from mind.words import Vocabulary

    torch.manual_seed(0)
    vocabulary = Vocabulary(["sports", "tech", "live", "<cat:sports>"])
    model = NewsRecommender(len(vocabulary), size=20)
    save_model(model, vocabulary, 5, neural.MODEL_PATH)

    news_ids = np.array([f"N{i}" for i in range(60)])
    np.savez(
        neural.VECTORS_PATH,
        news_ids=news_ids,
        vectors=np.random.default_rng(0).normal(size=(60, 20))
    )
    neural._load.cache_clear()
    return client


def test_neural_recommendations(neural_client):
    recommended = ids_of(database.get_recommended_news("U1", 10))
    assert len(set(recommended)) == 10
    assert not {"N0", "N3"} & set(recommended)
    assert database.get_recommended_news("nobody") == []

    # As many articles as there are, without repeating read ones.
    assert len(database.get_recommended_news("U1", 100)) == 50


def test_one_article_per_story():
    words = [neural.key_words(title) for title in (
        "Broadway Actress Laurel Griggs Dies at Age 13",
        "13-year-old Broadway star Laurel Griggs has died",
        "Drug dealer fatally beaten after being lured to home",
    )]
    assert neural.same_story(words[0], words[1])
    assert not neural.same_story(words[0], words[2])
    assert not neural.same_story(neural.key_words(""), words[0])

    titles = {"a": "Storm hits Florida", "b": "Florida storm", "c": "Cake"}
    index = ArticleIndex(list(titles), np.eye(3))
    scored = [("a", 3.0), ("b", 2.0), ("c", 1.0)]
    picked = neural.pick_diverse(scored, set(), index, titles.get, 3)
    assert [news_id for news_id, _ in picked] == ["a", "c"]


def test_neural_user_vector_matches_evaluation(neural_client):
    from mind.model import encode_all_users
    import torch

    model = neural.recommender()
    histories = [np.arange(3), np.arange(9)]
    expected = encode_all_users(
        model.model, torch.from_numpy(model.vectors), histories, 5
    ).numpy()

    for history, vector in zip(histories, expected):
        actual = model.user_vector([model.vectors[i] for i in history])
        assert actual == pytest.approx(vector, abs=1e-5)


def test_neural_live_articles(neural_client, monkeypatch):
    now = str(pd.Timestamp.now(tz="UTC"))
    live = [("s1", "SPORTS"), ("s2", "SPORTS"), ("t1", "TECH")]
    assert refresh(monkeypatch, make_live(live, now))

    recommended = ids_of(database.get_recommended_news("U1", 10))
    assert len(recommended) == len(set(recommended)) == 10
    assert len({"s1", "s2", "t1"} & set(recommended)) == 2

    # A read live article still counts after it has been removed.
    assert database.track_news_click("new", "s1")
    assert refresh(monkeypatch, make_live(
        live[1:], now
    ))
    live_news.load().rows.pop("s1", None)
    recommended = ids_of(database.get_recommended_news("new", 10))
    assert len(recommended) == 10 and "s1" not in recommended


def test_old_click_database_is_upgraded(client):
    import sqlite3

    with sqlite3.connect(user_store.CLICKS_PATH) as connection:
        connection.execute(
            "CREATE TABLE clicks (id INTEGER PRIMARY KEY, user_id TEXT "
            "NOT NULL, news_id TEXT NOT NULL, clicked_at REAL NOT NULL, "
            "embedding BLOB, UNIQUE (user_id, news_id))"
        )
        connection.execute(
            "INSERT INTO clicks (user_id, news_id, clicked_at) "
            "VALUES ('new', 'N1', 1)"
        )
    connection.close()

    assert database.track_news_click("new", "N4")
    assert [click[0] for click in user_store.get_clicks("new")] == [
        "N1", "N4"
    ]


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

    def pick(excluded, count):
        return hybrid_recommendations(
            profile, {"live_seen"} | excluded, {}, [live_index],
            top_k=count, alpha=0.0
        )

    def ids(recommendations):
        result = database.add_live_articles(
            recommendations, pick, live_index, 3
        )
        return [news_id for news_id, _ in result]

    assert ids(ranked) == ["N1", "live_near", "live_far"]
    assert ids([("N1", 0.9), ("N2", 0.8), ("live_near", 0.7)]) == [
        "N1", "live_near", "live_far"
    ]

    # No live news to add.
    assert database.add_live_articles(ranked, pick, None, 3) == ranked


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


def test_first_top_story_changes(client, monkeypatch):
    now = pd.Timestamp.now(tz="UTC")

    def articles(*rows):
        return pd.concat([
            make_live([(news_id, category)], str(now - pd.Timedelta(hours=hours)))
            for news_id, category, hours in rows
        ])

    def first(**kwargs):
        return ids_of(database.get_trending_news(**kwargs))[0]

    assert refresh(monkeypatch, articles(
        ("read", "SPORTS", 9), ("new", "TECH", 4), ("older", "HEALTH", 20)
    ))
    assert first() == "new"

    # Readers move a story up: three count like twelve hours.
    for reader in ("a", "b", "c"):
        user_store.add_click(reader, "read")

    assert first() == "read"

    # But not for ever: newer stories pass it as it gets older.
    assert refresh(monkeypatch, articles(
        ("read", "SPORTS", 40), ("new", "TECH", 4)
    ))
    assert first() == "new"

    # The first place goes to a story this reader has not opened yet.
    assert first(opened={"new"}) != "new"
    everything = {"read", "new", "older"}
    assert first(opened=everything) == "new"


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


# ------------------------------------------------------------
# New readers, explanations and exploration
# ------------------------------------------------------------

def test_topics_give_recommendations_from_the_start(client):
    assert sign_up(client, "asha", topics=["sports", "unknown"]).location == "/login"
    assert user_store.get_topics("asha") == ["sports"]

    articles = database.get_recommended_news("asha", top_k=5)

    assert len(articles) == 5
    assert articles[0]["Category"] == "SPORTS"
    assert {article["Source"] for article in articles} == {"topics"}
    assert articles[0]["Reason"] == "Because you follow Sports"
    assert all(
        a["Reason"] in {"Because you follow Sports", "Popular with readers of your topics"}
        for a in articles
    )

    # Once the reader has opened something, their reading decides.
    database.track_news_click("asha", "N1")
    articles = database.get_recommended_news("asha", top_k=5)
    assert {article["Source"] for article in articles} == {"model"}


def test_reason_names_a_story_the_user_read(client):
    database.track_news_click("new", "N1")
    database.track_news_click("new", "N4")

    article = database.get_recommended_news("new", top_k=3)[0]

    assert article["Category"] == "TECH"
    assert article["Reason"] in {
        "Because you read \u201cTECH report1 number1\u201d",
        "Because you read \u201cTECH report4 number4\u201d",
    }


def test_explain_picks_the_most_similar_read_article():
    vectors = {"a": np.array([1.0, 0]), "b": np.array([0, 1.0]),
               "x": np.array([0.1, 2.0])}

    reasons = database.explain(
        [("x", None)],
        {"a": None, "b": None},
        lambda news_id, article: vectors[news_id],
        lambda news_id, article: news_id.upper(),
    )

    assert reasons == {"x": "B"}


def test_about_me_is_split_into_phrases():
    assert recommend.about_phrases(
        "I follow cricket. Work in AI startups,  love space news!\nok\n"
        "I follow cricket"
    ) == ["I follow cricket", "Work in AI startups", "love space news"]
    assert recommend.about_phrases("") == []
    assert len(recommend.about_phrases(",".join(f"topic {i}" for i in range(20)))) == 8


def test_about_me_is_saved_tidied_and_cleared(client):
    user_store.set_about("asha", "  I like   tech \r\n\n\n and sports  " + "x" * 900)

    about = user_store.get_about("asha")
    assert about.startswith("I like tech\nand sports")
    assert len(about) == user_store.ABOUT_MAX_LENGTH

    user_store.set_about("asha", "   ")
    assert user_store.get_about("asha") == ""


def test_about_me_alone_gives_recommendations(client):
    sign_up(client, "asha")
    user_store.set_about("asha", "I love tech gadgets")

    articles = [
        a for a in database.get_recommended_news("asha", top_k=5)
        if a["Source"] != "explore"
    ]

    assert articles
    assert {a["Source"] for a in articles} == {"about"}
    assert articles[0]["Category"] == "TECH"
    assert articles[0]["Reason"] == "Matches your About me: \u201cI love tech gadgets\u201d"

    log_in(client, "asha")
    assert b"Based on your About me" in client.get("/recommendations").data


def test_about_me_steers_a_reader_with_history(client):
    database.track_news_click("new", "N0")
    database.track_news_click("new", "N3")
    _, before = recommend.get_user_state("new")

    user_store.set_about("new", "health and fitness")
    about = recommend.about_vectors(
        "new", catalogue.historical_data().text_vectors
    )
    _, after = recommend.get_user_state("new", about)

    # Reading still leads (SPORTS is axis 0); HEALTH (axis 2) gains.
    assert np.argmax(after) == 0
    assert after[2] > before[2] + 0.2

    articles = database.get_recommended_news("new", top_k=6)
    assert articles[0]["Category"] == "SPORTS"
    assert any(
        a["Category"] == "HEALTH"
        and a["Reason"] == "Matches your About me: \u201chealth and fitness\u201d"
        for a in articles
    )


def test_about_me_fades_as_the_reader_reads_more(client, monkeypatch):
    share = recommend.about_share
    assert share(0, alone=True) == 1.0
    assert share(0) == 0.5
    assert share(10) == 0.25
    assert share(20) == 0.125
    assert share(1000) == recommend.ABOUT_MIN
    assert all(share(n) > share(n + 1) for n in range(33))
    assert share(40) == recommend.ABOUT_MIN

    database.track_news_click("new", "N0")
    database.track_news_click("new", "N3")
    user_store.set_about("new", "health and fitness")
    about = recommend.about_vectors(
        "new", catalogue.historical_data().text_vectors
    )
    _, before = recommend.get_user_state("new")
    _, early = recommend.get_user_state("new", about)

    # The same two reads, counted as if the reader had read far more.
    monkeypatch.setattr(recommend, "ABOUT_HALF_READS", 0.5)
    _, late = recommend.get_user_state("new", about)

    # HEALTH (axis 2) gains much less once the About me has faded.
    assert early[2] - before[2] > 2 * (late[2] - before[2]) > 0


def test_profile_page_saves_about_me(client):
    sign_up(client, "asha", topics=["sports"])
    log_in(client, "asha")

    page = client.get("/profile").get_data(as_text=True)
    assert 'name="about"' in page and "Your profile" in page

    assert post(
        client, "/profile", topics=["sports"], about="Cricket and the IPL"
    ).location == "/recommendations"
    assert user_store.get_about("asha") == "Cricket and the IPL"
    assert user_store.get_topics("asha") == ["sports"]
    assert "Cricket and the IPL" in client.get("/profile").get_data(as_text=True)


def image_bytes(size=(400, 300), kind="PNG", color=(200, 40, 40)):
    from io import BytesIO

    from PIL import Image

    out = BytesIO()
    Image.new("RGB", size, color).save(out, kind)
    return out.getvalue()


def test_profile_link_is_the_avatar_at_the_top_right(client):
    sign_up(client, "asha")
    log_in(client, "asha")

    page = client.get("/").get_data(as_text=True)
    account = page[page.index('class="account"'):]

    # In the account corner (top right), not in the main menu.
    assert 'class="account-link" href="/profile"' in account
    assert ">A</span>" in account
    nav = page[page.index('class="site-nav"'):page.index("</nav>")]
    assert "/profile" not in nav


def test_account_panel_has_the_account_and_the_sections(client):
    sign_up(client, "asha")
    log_in(client, "asha")
    post(client, "/profile", email="asha@example.com", about="Cricket")

    page = client.get("/recommendations").get_data(as_text=True)
    panel = page[page.index('id="account-panel"'):page.index("</dialog>")]

    # Who is signed in, where to edit it, and how to leave.
    assert "asha@example.com" in panel
    assert 'href="/profile"' in panel
    assert 'action="/logout"' in panel and "csrf_token" in panel

    # The same sections as the header (shown here on phones), with the
    # current one marked.
    nav = panel[panel.index('class="panel-nav"'):panel.index("</nav>")]
    for address in ("/recommendations", "/digest", "/stories", "/trends", "/search"):
        assert f'href="{address}"' in nav
    assert 'href="/recommendations"\n   aria-current="page"' in nav

    # Both the avatar and the phone's menu button open it; without the
    # script, the avatar is still a link and Log out is still there.
    assert page.count('aria-controls="account-panel"') == 2
    assert "<noscript>" in page and "js/panel.js" in page
    assert client.get("/static/js/panel.js").status_code == 200


def test_account_panel_without_an_email(client):
    sign_up(client, "ravi")
    log_in(client, "ravi")
    assert "No email added" in client.get("/").get_data(as_text=True)


def test_logged_out_pages_have_no_panel(client):
    assert 'id="account-panel"' not in client.get("/login").get_data(as_text=True)


def test_email_is_optional_checked_and_private(client):
    assert user_store.clean_email("") == ""
    assert user_store.clean_email(" Asha@Example.COM ") == "Asha@example.com"
    for bad in ("asha", "asha@", "@example.com", "a b@example.com", "asha@example"):
        with pytest.raises(ValueError):
            user_store.clean_email(bad)

    sign_up(client, "asha")
    log_in(client, "asha")
    post(client, "/profile", email="asha@example.com", about="Cricket")
    assert user_store.get_email("asha") == "asha@example.com"
    assert 'value="asha@example.com"' in client.get("/profile").get_data(as_text=True)

    # A bad address is refused; the rest of the form is still saved.
    response = post(client, "/profile", email="not an email", about="Space")
    assert response.location == "/profile"
    assert user_store.get_email("asha") == "asha@example.com"
    assert user_store.get_about("asha") == "Space"

    post(client, "/profile", email="")
    assert user_store.get_email("asha") == ""


def test_photo_is_squared_served_only_to_its_owner_and_removable(client):
    from io import BytesIO

    from PIL import Image

    sign_up(client, "asha")
    sign_up(client, "ravi")
    log_in(client, "asha")

    response = client.post("/profile", data={
        "csrf_token": csrf(client),
        "photo": (BytesIO(image_bytes()), "me.png"),
    }, content_type="multipart/form-data")
    assert response.location == "/recommendations"

    served = client.get("/profile/photo")
    assert served.mimetype == "image/jpeg"
    assert "private" in served.headers["Cache-Control"]
    with Image.open(BytesIO(served.data)) as photo:
        assert photo.size == (256, 256) and photo.format == "JPEG"

    # The header shows it, with its version in the address.
    assert "/profile/photo?v=" in client.get("/").get_data(as_text=True)

    # Another reader only ever gets their own (none).
    client.post("/logout", data={"csrf_token": csrf(client)})
    log_in(client, "ravi")
    assert client.get("/profile/photo").status_code == 404

    client.post("/logout", data={"csrf_token": csrf(client)})
    log_in(client, "asha")
    post(client, "/profile", remove_photo="1")
    assert user_store.get_photo("asha") is None
    assert client.get("/profile/photo").status_code == 404


def test_photo_saves_as_soon_as_it_is_chosen(client):
    from io import BytesIO

    sign_up(client, "asha")
    log_in(client, "asha")

    page = client.get("/profile").get_data(as_text=True)
    assert 'data-save-url="/profile/photo"' in page
    assert 'id="photo-status"' in page and 'role="status"' in page

    response = client.post("/profile/photo", data={
        "csrf_token": csrf(client),
        "photo": (BytesIO(image_bytes()), "me.png"),
    }, content_type="multipart/form-data")
    assert response.status_code == 200
    url = response.get_json()["url"]
    assert url.startswith("/profile/photo?v=")
    assert client.get(url).mimetype == "image/jpeg"
    assert url in client.get("/").get_data(as_text=True)

    response = client.post("/profile/photo", data={
        "csrf_token": csrf(client),
        "photo": (BytesIO(b"not an image"), "me.png"),
    }, content_type="multipart/form-data")
    assert response.status_code == 400
    assert "not an image" in response.get_json()["error"]
    assert user_store.get_photo("asha") is not None  # The old one is kept.

    response = post(client, "/profile/photo", remove="1")
    assert response.get_json() == {"url": None}
    assert user_store.get_photo("asha") is None

    # Without the form's token nothing is saved.
    client.post("/profile/photo", data={
        "photo": (BytesIO(image_bytes()), "me.png"),
    }, content_type="multipart/form-data")
    assert user_store.get_photo("asha") is None


def test_bad_photos_are_refused(client):
    from io import BytesIO

    with pytest.raises(user_store.PhotoError):
        user_store.square_jpeg(b"<svg onload=alert(1)></svg>")
    with pytest.raises(user_store.PhotoError):
        user_store.square_jpeg(b"")
    with pytest.raises(user_store.PhotoError):
        user_store.square_jpeg(image_bytes(kind="BMP"))

    sign_up(client, "asha")
    log_in(client, "asha")
    response = client.post("/profile", data={
        "csrf_token": csrf(client),
        "photo": (BytesIO(b"not an image"), "me.png"),
        "about": "Cricket",
    }, content_type="multipart/form-data")
    assert response.location == "/profile"
    assert user_store.get_photo("asha") is None
    assert user_store.get_about("asha") == "Cricket"

    big = b"0" * (user_store.PHOTO_MAX_BYTES + 512 * 1024)
    response = client.post("/profile", data={
        "csrf_token": csrf(client),
        "photo": (BytesIO(big), "big.png"),
    }, content_type="multipart/form-data")
    assert response.status_code == 413


def test_signup_can_include_about_me(client):
    post(
        client, "/signup", username="ravi", password="secret-pw",
        confirm_password="secret-pw", about="Space missions"
    )
    assert user_store.get_about("ravi") == "Space missions"


def test_thompson_sampling_prefers_what_readers_open():
    from backend.exploration import insert, thompson_pick

    rng = np.random.default_rng(0)
    outcomes = {"good": (200, 60), "bad": (200, 2)}
    picks = [thompson_pick(["good", "bad"], outcomes, rng) for _ in range(200)]

    assert picks.count("good") > 190
    assert thompson_pick([], outcomes, rng) is None

    # Never seen articles still get a chance.
    picks = [thompson_pick(["good", "new"], outcomes, rng) for _ in range(500)]
    assert 0 < picks.count("new") < 500

    ranked = [("a", 1), ("b", 0.9), ("c", 0.8), ("d", 0.7), ("e", 0.6)]
    assert [n for n, _ in insert(ranked, ("x", 0))] == ["a", "b", "c", "x", "d"]
    assert insert(ranked, None) == ranked


def test_exploration_place_and_impressions(client, monkeypatch):
    now = pd.Timestamp.now(tz="UTC")
    assert refresh(monkeypatch, make_live(
        [("s1", "SPORTS"), ("s2", "SPORTS"), ("t1", "TECH")], str(now)
    ))
    monkeypatch.setattr(recommend, "EXPLORE", True)

    articles = database.get_recommended_news("U1", top_k=10)
    sources = [article["Source"] for article in articles]

    assert len(articles) == 10
    assert sources.count("explore") == 1
    assert sources[3] == "explore"
    assert articles[3]["News_ID"] in {"s1", "s2", "t1"}
    assert articles[3]["Reason"] == "Something new to try"

    database.record_impressions("U1", articles)
    database.track_news_click("U1", articles[3]["News_ID"])

    assert user_store.source_outcomes()["explore"] == (1, 1)
    assert user_store.source_outcomes()["model"] == (9, 0)
    assert user_store.article_outcomes([articles[3]["News_ID"]]) == {
        articles[3]["News_ID"]: (1, 1)
    }


# ------------------------------------------------------------
# Security and service pages
# ------------------------------------------------------------

def test_forms_need_the_csrf_token(client):
    response = client.post("/signup", data={
        "username": "asha", "password": "secret", "confirm_password": "secret"
    })

    assert response.status_code == 400
    assert user_store.load_users() == {}

    # Logging out is a form too, so a link on another site cannot do it.
    assert client.get("/logout").status_code == 405


def test_failed_logins_are_limited(client):
    sign_up(client, "asha")

    for _ in range(5):
        assert log_in(client, "asha", "wrong").location == "/login"

    # Blocked even with the right password, until the time has passed.
    assert log_in(client, "asha").location == "/login"


def test_login_limiter_forgets_old_failures():
    from backend.security import LoginLimiter

    now = [0.0]
    limiter = LoginLimiter(attempts=2, window=10, clock=lambda: now[0])

    limiter.failed("a")
    limiter.failed("a")
    assert limiter.blocked("a") and not limiter.blocked("b")

    now[0] = 11
    assert not limiter.blocked("a")

    limiter.failed("a")
    limiter.succeeded("a")
    assert not limiter.blocked("a")


def test_service_pages(client):
    health = client.get("/healthz").get_json()
    assert health["status"] == "ok"

    sign_up(client, "asha", topics=["technology"])
    log_in(client, "asha")

    page = client.get("/recommendations")
    assert b"Based on the topics you chose" in page.data
    assert user_store.activity()["impressions"] > 0

    insights = client.get("/insights")
    assert insights.status_code == 200
    assert b"Click-through rate" in insights.data

    assert post(client, "/topics", topics=["health"]).location == "/recommendations"
    assert user_store.get_topics("asha") == ["health"]

    assert post(client, "/logout").location == "/login"
    assert client.get("/").location == "/login"


def test_pretrained_model_is_preferred(client, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    from mind.pretrained import PretrainedRecommender

    # A tiny DistilBERT with a made-up vocabulary, so nothing is downloaded.
    folder = tmp_path / "language_model"
    folder.mkdir()
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "news", "sports",
             "tech", "live", ",", ":"]
    (folder / "vocab.txt").write_text("\n".join(words))
    transformers.BertTokenizerFast(
        vocab_file=str(folder / "vocab.txt")
    ).save_pretrained(folder)
    config = transformers.DistilBertConfig(
        vocab_size=len(words), dim=32, n_layers=1, n_heads=2, hidden_dim=64
    )
    config.save_pretrained(folder)

    torch.manual_seed(0)
    model = PretrainedRecommender(transformers.AutoModel.from_config(config))
    path = tmp_path / "pretrained.pt"
    torch.save({
        "weights": {k: v.half() for k, v in model.state_dict().items()},
        "language_model": "tiny-distilbert",
        "history": 5,
    }, path)

    vectors = tmp_path / "pretrained_vectors.npz"
    np.savez(
        vectors,
        news_ids=np.array([f"N{i}" for i in range(60)]),
        vectors=np.random.default_rng(0).normal(size=(60, 256)),
    )

    monkeypatch.setattr(neural, "PRETRAINED_PATH", str(path))
    monkeypatch.setattr(neural, "LANGUAGE_MODEL_DIR", str(folder))
    monkeypatch.setattr(neural, "PRETRAINED_VECTORS_PATH", str(vectors))
    neural._load.cache_clear()

    recommender = neural.recommender()
    assert recommender.name == "neural (tiny-distilbert)"

    # Live headlines are encoded with the language model.
    live = recommender.article_vector(
        "x", {"Title": "sports live", "Category": "SPORTS"}
    )
    assert live.shape == (256,) and np.all(np.isfinite(live))

    recommended = ids_of(database.get_recommended_news("U1", 10))
    assert len(set(recommended)) == 10
    assert not {"N0", "N3"} & set(recommended)


def test_every_page_shows_the_author(client):
    assert "Made by <strong>Abhinav Jha</strong>" in client.get("/login").get_data(as_text=True)
    sign_up(client, "credit_reader")
    post(client, "/login", username="credit_reader", password="secret-pw")
    assert "Made by <strong>Abhinav Jha</strong>" in client.get("/").get_data(as_text=True)


def test_site_icon_for_tabs_bookmarks_and_home_screens(client):
    for page in ("/login", "/signup"):
        html = client.get(page).get_data(as_text=True)
        assert 'rel="icon" href="/static/images/icon.svg"' in html
        assert 'rel="apple-touch-icon"' in html
        assert 'rel="manifest" href="/manifest.webmanifest"' in html
        assert 'class="logo"' in html

    for path in ("/static/images/icon.svg", "/static/images/icon-32.png",
                 "/static/images/apple-touch-icon.png", "/static/images/icon-192.png",
                 "/static/images/icon-512.png"):
        assert client.get(path).status_code == 200, path

    icon = client.get("/favicon.ico")
    assert icon.status_code == 200 and icon.data[:4] == b"\x00\x00\x01\x00"

    manifest = client.get("/manifest.webmanifest")
    assert manifest.mimetype == "application/manifest+json"
    assert manifest.json["name"] == "NewsSphere"
    assert {i["sizes"] for i in manifest.json["icons"]} >= {"192x192", "512x512"}


def test_change_password(client):
    sign_up(client, "asha", password="old-password")
    log_in(client, "asha", password="old-password")
    assert 'action="/profile/password"' in client.get("/profile").get_data(as_text=True)

    def change(current, new, confirm=None):
        response = post(client, "/profile/password", current_password=current,
                        new_password=new, confirm_password=new if confirm is None else confirm)
        assert response.location == "/profile#password"
        return client.get("/profile").get_data(as_text=True)

    assert "at least 8 characters" in change("old-password", "short")
    assert "do not match" in change("old-password", "new-password", "other-password")
    assert "same as the current" in change("old-password", "old-password")
    assert "not right" in change("wrong-guess", "new-password")
    assert "has been changed" in change("old-password", "new-password")

    post(client, "/logout")
    assert log_in(client, "asha", password="old-password").location == "/login"
    assert log_in(client, "asha", password="new-password").location == "/"


def test_change_password_needs_login_and_limits_guesses(client):
    assert post(client, "/profile/password", current_password="x",
                new_password="new-password", confirm_password="new-password").location == "/login"

    sign_up(client, "ravi", password="right-password")
    log_in(client, "ravi", password="right-password")
    for _ in range(10):
        post(client, "/profile/password", current_password="wrong",
             new_password="new-password", confirm_password="new-password")
    post(client, "/profile/password", current_password="right-password",
         new_password="new-password", confirm_password="new-password")
    assert "Too many wrong passwords" in client.get("/profile").get_data(as_text=True)
