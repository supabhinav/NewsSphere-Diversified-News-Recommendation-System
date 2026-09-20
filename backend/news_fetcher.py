import os
import hashlib
import logging

import pandas as pd
from gnews import GNews


# =========================================================
# LOGGING
# =========================================================

logger = logging.getLogger(__name__)


# =========================================================
# BASE DIRECTORY
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


# =========================================================
# LIVE NEWS FILE
# =========================================================

LIVE_NEWS_PATH = os.path.join(
    BASE_DIR,
    "..",
    "data",
    "live_news.csv"
)


# =========================================================
# NEWS CATEGORIES
# =========================================================

CATEGORIES = [
    "WORLD",
    "NATION",
    "BUSINESS",
    "TECHNOLOGY",
    "ENTERTAINMENT",
    "SPORTS",
    "SCIENCE",
    "HEALTH"
]


# =========================================================
# CREATE NEWS ID
# =========================================================

def create_news_id(url):

    if not url:
        return ""

    return (
        "live_"
        + hashlib.md5(
            url.encode("utf-8")
        ).hexdigest()[:12]
    )


# =========================================================
# CLEAN PUBLISHER
# =========================================================

def clean_publisher(publisher):

    if isinstance(
        publisher,
        dict
    ):

        return str(
            publisher.get(
                "title",
                ""
            )
        ).strip()

    if publisher is None:

        return ""

    return str(
        publisher
    ).strip()


# =========================================================
# FETCH LIVE NEWS
# =========================================================

def fetch_live_news(
    max_per_category=10
):

    google_news = GNews(
        language="en",
        country="IN",
        max_results=max_per_category
    )


    all_news = []


    # =====================================================
    # FETCH EACH CATEGORY
    # =====================================================

    for category in CATEGORIES:

        try:

            logger.info(
                f"Fetching {category} news..."
            )


            articles = (
                google_news
                .get_news_by_topic(
                    category
                )
            )


            for article in articles:

                # -----------------------------------------
                # URL
                # -----------------------------------------

                url = article.get(
                    "url",
                    ""
                )


                if not url:

                    continue


                url = str(
                    url
                ).strip()


                # -----------------------------------------
                # TITLE
                # -----------------------------------------

                title = article.get(
                    "title",
                    ""
                )


                if not title:

                    continue


                title = str(
                    title
                ).strip()


                # -----------------------------------------
                # DESCRIPTION
                # -----------------------------------------

                description = article.get(
                    "description",
                    ""
                )


                if description is None:

                    description = ""


                description = str(
                    description
                ).strip()


                # -----------------------------------------
                # PUBLISHED DATE
                # -----------------------------------------

                published_date = article.get(
                    "published date",
                    ""
                )


                if published_date is None:

                    published_date = ""


                published_date = str(
                    published_date
                ).strip()


                # -----------------------------------------
                # PUBLISHER
                # -----------------------------------------

                publisher = article.get(
                    "publisher",
                    ""
                )


                publisher_name = clean_publisher(
                    publisher
                )


                # -----------------------------------------
                # NEWS ID
                # -----------------------------------------

                news_id = create_news_id(
                    url
                )


                # -----------------------------------------
                # ADD NEWS
                # -----------------------------------------

                all_news.append({

                    "News_ID":
                        news_id,

                    "Title":
                        title,

                    "Description":
                        description,

                    "Category":
                        category,

                    "Published_Date":
                        published_date,

                    "Publisher":
                        publisher_name,

                    "URL":
                        url

                })


        except Exception as e:

            logger.error(
                f"Error fetching "
                f"{category} news: {e}"
            )


    # =====================================================
    # NO NEWS FETCHED
    # =====================================================

    if not all_news:

        logger.warning(
            "No live news fetched."
        )


        if os.path.exists(
            LIVE_NEWS_PATH
        ):

            try:

                return pd.read_csv(
                    LIVE_NEWS_PATH
                )

            except Exception as e:

                logger.error(
                    f"Error reading cached news: {e}"
                )


        return pd.DataFrame()


    # =====================================================
    # CREATE DATAFRAME
    # =====================================================

    df = pd.DataFrame(
        all_news
    )


    # =====================================================
    # REMOVE EMPTY TITLES
    # =====================================================

    df = df[
        df["Title"].notna()
        &
        (
            df["Title"]
            .astype(str)
            .str.strip()
            != ""
        )
    ]


    # =====================================================
    # REMOVE DUPLICATE URLS
    # =====================================================

    df = df.drop_duplicates(
        subset=["URL"],
        keep="first"
    )


    # =====================================================
    # REMOVE DUPLICATE TITLES
    # =====================================================

    df = df.drop_duplicates(
        subset=["Title"],
        keep="first"
    )


    # =====================================================
    # CREATE DATA DIRECTORY
    # =====================================================

    os.makedirs(
        os.path.dirname(
            LIVE_NEWS_PATH
        ),
        exist_ok=True
    )


    # =====================================================
    # SAVE NEWS
    # =====================================================

    try:

        df.to_csv(
            LIVE_NEWS_PATH,
            index=False
        )

        logger.info(
            f"Saved {len(df)} articles to "
            f"{LIVE_NEWS_PATH}"
        )

    except Exception as e:

        logger.error(
            f"Error saving live news: {e}"
        )


    # =====================================================
    # RESULT
    # =====================================================

    print(
        f"Fetched {len(df)} live news articles."
    )


    return df


# =========================================================
# GET CACHED LIVE NEWS
# =========================================================

def get_live_news():

    if not os.path.exists(
        LIVE_NEWS_PATH
    ):

        return pd.DataFrame()


    try:

        df = pd.read_csv(
            LIVE_NEWS_PATH
        )


        if not df.empty:

            return df


    except Exception as e:

        logger.error(
            f"Error reading live news: {e}"
        )


    return pd.DataFrame()