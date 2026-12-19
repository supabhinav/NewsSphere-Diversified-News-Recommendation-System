"""
News from the publishers' own RSS feeds, next to Google News.

Free and without keys. Several publishers per category make it possible
to group reports of the same event and compare them (see stories.py).
"""

import html
import logging
import re
import urllib.request
import xml.etree.ElementTree as ElementTree
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime

import pandas as pd

from . import language
from .news_fetcher import create_news_id


logger = logging.getLogger(__name__)

# (publisher, category, address). Categories as in news_fetcher.CATEGORIES.
FEEDS = [
    ("The Hindu", "NATION", "https://www.thehindu.com/news/national/feeder/default.rss"),
    ("The Hindu", "WORLD", "https://www.thehindu.com/news/international/feeder/default.rss"),
    ("The Hindu", "BUSINESS", "https://www.thehindu.com/business/feeder/default.rss"),
    ("The Hindu", "SPORTS", "https://www.thehindu.com/sport/feeder/default.rss"),
    ("The Hindu", "SCIENCE", "https://www.thehindu.com/sci-tech/feeder/default.rss"),
    ("The Indian Express", "NATION", "https://indianexpress.com/section/india/feed/"),
    ("The Indian Express", "WORLD", "https://indianexpress.com/section/world/feed/"),
    ("The Indian Express", "BUSINESS", "https://indianexpress.com/section/business/feed/"),
    ("The Indian Express", "SPORTS", "https://indianexpress.com/section/sports/feed/"),
    ("The Indian Express", "TECHNOLOGY", "https://indianexpress.com/section/technology/feed/"),
    ("BBC", "WORLD", "https://feeds.bbci.co.uk/news/world/rss.xml"),
    ("BBC", "BUSINESS", "https://feeds.bbci.co.uk/news/business/rss.xml"),
    ("BBC", "TECHNOLOGY", "https://feeds.bbci.co.uk/news/technology/rss.xml"),
    ("BBC", "SCIENCE", "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml"),
    ("BBC", "HEALTH", "https://feeds.bbci.co.uk/news/health/rss.xml"),
    ("BBC", "ENTERTAINMENT", "https://feeds.bbci.co.uk/news/entertainment_and_arts/rss.xml"),
    ("NDTV", "NATION", "https://feeds.feedburner.com/ndtvnews-india-news"),
    ("NDTV", "WORLD", "https://feeds.feedburner.com/ndtvnews-world-news"),
    ("NDTV", "SPORTS", "https://feeds.feedburner.com/ndtvsports-latest"),
    ("Al Jazeera", "WORLD", "https://www.aljazeera.com/xml/rss/all.xml"),
    ("The Times of India", "NATION", "https://timesofindia.indiatimes.com/rssfeeds/-2128936835.cms"),
    ("The Times of India", "WORLD", "https://timesofindia.indiatimes.com/rssfeeds/296589292.cms"),
    ("The Times of India", "BUSINESS", "https://timesofindia.indiatimes.com/rssfeeds/1898055.cms"),
    ("The Times of India", "SPORTS", "https://timesofindia.indiatimes.com/rssfeeds/4719148.cms"),
    ("The Times of India", "ENTERTAINMENT", "https://timesofindia.indiatimes.com/rssfeeds/1081479906.cms"),
]

# Hindi publishers, by section (backend/language.py).
HINDI_SECTIONS = {
    "News18 Hindi": {
        "NATION": "nation/nation", "WORLD": "world/world", "SPORTS": "sports/sports",
        "BUSINESS": "business/business", "TECHNOLOGY": "tech/tech",
        "ENTERTAINMENT": "entertainment/entertainment",
    },
    "Amar Ujala": {
        "NATION": "india-news", "WORLD": "world-news", "SPORTS": "sports",
        "BUSINESS": "business", "TECHNOLOGY": "technology",
        "ENTERTAINMENT": "entertainment",
    },
    "ABP Live": {
        "NATION": "news/india", "WORLD": "news/world", "SPORTS": "sports",
        "BUSINESS": "business", "TECHNOLOGY": "technology",
        "ENTERTAINMENT": "entertainment",
    },
}
HINDI_ADDRESSES = {
    "News18 Hindi": "https://hindi.news18.com/rss/khabar/{}.xml",
    "Amar Ujala": "https://www.amarujala.com/rss/{}.xml",
    "ABP Live": "https://www.abplive.com/{}/feed",
}
FEEDS += [
    (publisher, category, HINDI_ADDRESSES[publisher].format(path))
    for publisher, sections in HINDI_SECTIONS.items()
    for category, path in sections.items()
]

TIMEOUT_SECONDS = 15
USER_AGENT = "Mozilla/5.0 (compatible; NewsSphere news recommender)"


def clean_text(text):
    """
    Plain text from an RSS description, which may contain HTML.
    """

    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def parse_date(text):
    """
    RSS dates are RFC 822 ("Fri, 18 Dec 2026 10:44:25 GMT"), some feeds
    use ISO 8601. Returns a UTC timestamp or None.
    """

    if not text:
        return None

    try:
        date = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        date = pd.to_datetime(text, errors="coerce")

        if pd.isna(date):
            return None

    date = pd.Timestamp(date)
    return date.tz_localize("UTC") if date.tzinfo is None else date.tz_convert("UTC")


IMAGE_EXTENSION = re.compile(r"\.(jpe?g|png|webp|gif)(\?|$)", re.I)
IMG_TAG = re.compile(r"<img[^>]+src=[\"']([^\"']+)", re.I)


def image_of(item, description):
    """
    The article's photo: media:content or media:thumbnail (Media RSS), an
    image enclosure, or the first <img> in the description. None if none
    is given. Only http(s) addresses.
    """

    found = []

    for child in item:
        tag = child.tag.rsplit("}", 1)[-1]
        url = child.get("url")

        if not url:
            continue

        kind = (child.get("type") or "") + " " + (child.get("medium") or "")

        if tag == "content" and ("image" in kind or IMAGE_EXTENSION.search(url)):
            found.append((0, url))
        elif tag == "thumbnail":
            found.append((1, url))
        elif tag == "enclosure" and "image" in kind:
            found.append((2, url))

    match = IMG_TAG.search(description or "")

    if match:
        found.append((3, html.unescape(match.group(1))))

    for _, url in sorted(found, key=lambda pair: pair[0]):
        url = url.strip()

        if url.startswith(("https://", "http://")):
            return url

    return None


def parse_feed(content, publisher, category, limit):
    """
    Articles of one feed as dicts with the columns of live_news.csv.
    """

    articles = []

    for item in ElementTree.fromstring(content).iter("item"):
        title = clean_text(item.findtext("title"))
        url = (item.findtext("link") or "").strip()
        raw_description = item.findtext("description")
        date = parse_date(item.findtext("pubDate"))

        if not title or not url or date is None:
            continue

        articles.append({
            "News_ID": create_news_id(url),
            "Title": title,
            "Description": clean_text(raw_description),
            "Category": category,
            "Published_Date": date.strftime("%a, %d %b %Y %H:%M:%S GMT"),
            "Publisher": publisher,
            "URL": url,
            "Language": language.detect(title),
            "Image_URL": image_of(item, raw_description),
            "_date": date,
        })

    # Newest first: some feeds are not in order.
    articles.sort(key=lambda article: article["_date"], reverse=True)

    for article in articles:
        del article["_date"]

    return articles[:limit]


def _fetch(feed, limit):
    publisher, category, url = feed

    try:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return parse_feed(response.read(), publisher, category, limit)
    except Exception as e:
        logger.warning("Feed failed: %s %s (%s)", publisher, category, e)
        return []


def fetch_rss_news(per_feed=15, feeds=FEEDS):
    """
    The newest articles of every feed, fetched in parallel. A failed
    feed is skipped.
    """

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = pool.map(lambda feed: _fetch(feed, per_feed), feeds)

    articles = [article for result in results for article in result]

    if not articles:
        return pd.DataFrame()

    return pd.DataFrame(articles).drop_duplicates(subset=["News_ID"])
