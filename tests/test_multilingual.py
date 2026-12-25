"""
News in English and Hindi: language tags, Hindi words, grouping, the
reader's language choice and cross-language recommendations.
"""

import numpy as np
import pandas as pd

from backend import database, language, multilingual, stories, user_store
from tests.test_app import client, log_in, post, refresh, sign_up  # noqa: F401
from tests.test_stories import EVENT, article

HINDI = [
    article("h1", "बंगाल कोयला खदान विस्फोट में 42 मजदूरों की मौत", "Hindi A", 1, "NATION",
            description="बंगाल की कोयला खदान में विस्फोट से 42 मजदूरों की मौत हो गई। बचाव कार्य जारी है।"),
    article("h2", "बंगाल कोयला खदान विस्फोट: मृतकों की संख्या 42 हुई", "Hindi B", 3, "NATION"),
    article("h3", "आईपीएल नीलामी में रिकॉर्ड बोली", "Hindi A", 2, "SPORTS"),
]


def test_detect_and_hindi_words():
    assert language.detect(HINDI[0]["Title"]) == "hi"
    assert language.detect("Coal mine blast kills 42") == "en"
    assert language.detect("IPL में 19.7 करोड़") == "hi"
    assert language.detect(None) == "en"
    assert stories.words("कोयला खदान में विस्फोट") == ["कोयला", "खदान", "विस्फोट"]
    assert language.clean_choice(["xx"]) == ("en",)
    assert language.clean_choice(["hi", "en"]) == ("en", "hi")


def test_hindi_reports_are_grouped_but_not_with_english():
    vectors = np.random.default_rng(0).normal(size=(len(EVENT) + 3, 8))
    grouped = stories.build_stories(EVENT + HINDI, vectors)
    of = {a["News_ID"]: s for s in grouped for a in s.articles}

    assert of["h1"] is of["h2"]
    assert of["h1"].language == "hi" and of["a1"].language == "en"
    assert of["h1"] is not of["a1"] and of["h3"] is not of["h1"]
    assert of["a1"] is of["a2"] is of["a3"]


def test_rank_by_topic_without_the_model():
    candidates = [("x", HINDI[2]), ("y", HINDI[0])]
    ranked = multilingual.rank(
        [("A match", "SPORTS"), ("Another match", "SPORTS"), ("Politics", "POLITICS")],
        candidates, database.topic_of, now=pd.Timestamp("2026-12-18 15:00", tz="UTC"),
    )

    assert [news_id for news_id, _, _ in ranked] == ["x", "y"]
    assert "Sports" in ranked[0][2]


class FakeEncoder:
    """Vectors from a few shared words, standing in for the real model."""

    WORDS = [("mine", "खदान"), ("cricket", "आईपीएल")]

    def encode(self, texts):
        rows = [[float(en in t.lower() or hi in t) for en, hi in self.WORDS] + [0.1] for t in texts]
        rows = np.array(rows)
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def test_rank_across_languages_with_a_model():
    ranked = multilingual.rank(
        [("Coal mine blast kills 42", "WORLD")],
        [("ipl", HINDI[2]), ("mine", HINDI[0])],
        database.topic_of, model=FakeEncoder(),
    )

    assert ranked[0][0] == "mine"
    assert ranked[0][2] == "Because you read \u201cCoal mine blast kills 42\u201d"


def test_interleave():
    mixed = database.interleave(list("abcdef"), list("XYZ"))

    assert sorted(mixed) == sorted("abcdefXYZ")
    assert [m for m in mixed if m.isupper()] == list("XYZ")
    assert mixed[0] == "a" and "X" in mixed[:3]
    assert database.interleave([], list("XY")) == list("XY")


def live_news_in_both(monkeypatch):
    now = pd.Timestamp.now(tz="UTC")
    rows = [
        {**a, "Published_Date": (now - pd.Timedelta(hours=8 - i)).strftime("%a, %d %b %Y %H:%M:%S GMT")}
        for i, a in enumerate(EVENT + HINDI)
    ]
    assert refresh(monkeypatch, pd.DataFrame(rows))
    stories._cache.clear()


def test_reader_chooses_languages(client, monkeypatch):
    sign_up(client, "reader", topics=["world", "sports"])
    log_in(client, "reader")
    live_news_in_both(monkeypatch)
    monkeypatch.setattr(multilingual, "encoder", lambda: None)

    # English until the reader chooses.
    assert database.reader_languages("reader") == ("en",)
    page = client.get("/").get_data(as_text=True).lower()
    assert "coal mine" in page and "खदान" not in page

    page = client.get("/topics").get_data(as_text=True)
    assert 'name="languages" value="hi"' in page

    post(client, "/topics", topics=["world", "sports"], languages=["en", "hi"])
    assert user_store.get_languages("reader") == ["en", "hi"]

    recommended = database.get_recommended_news("reader")
    hindi = [a for a in recommended if language.of_article(a) == "hi"]
    assert hindi and all(a.get("Reason") for a in hindi)
    assert len({a.get("Story_ID") for a in hindi if a.get("Story_ID")}) == len(
        [a for a in hindi if a.get("Story_ID")])  # One report per story.

    page = client.get("/").get_data(as_text=True).lower()
    assert "खदान" in page and "coal mine" in page

    # Hindi only.
    post(client, "/topics", topics=["world"], languages=["hi"])
    recommended = database.get_recommended_news("reader")
    assert recommended and all(language.of_article(a) == "hi" for a in recommended)
    assert "coal mine" not in client.get("/").get_data(as_text=True).lower()

    # Nothing chosen means English.
    post(client, "/topics", topics=["world"])
    assert database.reader_languages("reader") == ("en",)


IMAGE_FEED = """<?xml version="1.0"?>
<rss xmlns:media="http://search.yahoo.com/mrss/"><channel>
<item><title>With media</title><link>https://example.com/1</link>
<pubDate>Fri, 18 Dec 2026 08:00:00 GMT</pubDate>
<media:thumbnail url="https://img.example.com/small.jpg"/>
<media:content url="https://img.example.com/big.jpg" medium="image"/></item>
<item><title>Image in text</title><link>https://example.com/2</link>
<pubDate>Fri, 18 Dec 2026 09:00:00 GMT</pubDate>
<description>&lt;img src="https://img.example.com/d.png"&gt; Words</description></item>
<item><title>Video and unsafe</title><link>https://example.com/3</link>
<pubDate>Fri, 18 Dec 2026 10:00:00 GMT</pubDate>
<media:content url="https://example.com/v.mp4" type="video/mp4"/>
<description>&lt;img src="javascript:alert(1)"&gt;</description></item>
<item><title>हिंदी खबर</title><link>https://example.com/4</link>
<pubDate>Fri, 18 Dec 2026 11:00:00 GMT</pubDate></item>
</channel></rss>""".encode()


def test_feed_photos_and_language():
    from backend import rss

    articles = {a["Title"]: a for a in rss.parse_feed(IMAGE_FEED, "P", "WORLD", 10)}

    assert articles["With media"]["Image_URL"] == "https://img.example.com/big.jpg"
    assert articles["Image in text"]["Image_URL"] == "https://img.example.com/d.png"
    assert articles["Video and unsafe"]["Image_URL"] is None
    assert articles["हिंदी खबर"]["Language"] == "hi"
    assert articles["With media"]["Language"] == "en"


def test_cards_show_photos(client, monkeypatch):
    sign_up(client, "reader", topics=["world"])
    log_in(client, "reader")
    rows = [dict(EVENT[0], Image_URL="https://img.example.com/a.jpg",
                 Published_Date=pd.Timestamp.now(tz="UTC").strftime("%a, %d %b %Y %H:%M:%S GMT"))]
    assert refresh(monkeypatch, pd.DataFrame(rows))
    stories._cache.clear()

    page = client.get("/").get_data(as_text=True)
    assert 'src="https://img.example.com/a.jpg"' in page and 'loading="lazy"' in page
    assert 'class="art art-' in page  # The drawing stays underneath.

    # Data saver on: drawings only.
    page = client.get("/", headers={"Save-Data": "on"}).get_data(as_text=True)
    assert "img.example.com" not in page and 'class="art art-' in page


def test_hindi_has_its_own_threshold():
    rain = [
        article("r1", "दिल्ली में भारी बारिश से सड़कें डूबीं", "Hindi A", 1),
        article("r2", "बारिश के बीच दिल्ली हवाई अड्डे पर कई उड़ानें रद्द", "Hindi B", 2),
    ]
    articles = rain + HINDI[2:]
    similar = stories.text_similarity([a["Title"] for a in articles])[0, 1]

    assert stories.HINDI_THRESHOLD < similar < stories.THRESHOLD
    assert sorted(s.size for s in stories.build_stories(articles)) == [1, 2]
