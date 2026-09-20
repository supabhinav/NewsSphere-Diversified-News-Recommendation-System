import os
import pickle
import re

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


# =========================================================
# PATHS
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

NEWS_DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "news_data.csv"
)

LIVE_NEWS_PATH = os.path.join(
    BASE_DIR,
    "data",
    "live_news.csv"
)

NEWS_EMBEDDINGS_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed_data",
    "news_embeddings.pkl"
)

LIVE_EMBEDDINGS_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed_data",
    "live_news_embeddings.pkl"
)


# =========================================================
# TEXT PREPARATION
# =========================================================

def clean_text(text):
    """
    Basic text cleaning.
    """

    if text is None:
        return ""

    text = str(text).lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


def historical_text(row):
    """
    Build searchable text for historical news.
    """

    parts = [
        row.get("Title", ""),
        row.get("Abstract", ""),
        row.get("Category", ""),
        row.get("SubCategory", "")
    ]

    return clean_text(
        " ".join(
            str(x)
            for x in parts
            if pd.notna(x)
        )
    )


def live_text(row):
    """
    Build searchable text for live news.
    """

    parts = [
        row.get("Title", ""),
        row.get("Description", ""),
        row.get("Category", "")
    ]

    return clean_text(
        " ".join(
            str(x)
            for x in parts
            if pd.notna(x)
        )
    )


# =========================================================
# LOAD EXISTING EMBEDDINGS
# =========================================================

def load_existing_embeddings():

    with open(
        NEWS_EMBEDDINGS_PATH,
        "rb"
    ) as f:

        embedding_data = pickle.load(f)

    news_ids = embedding_data["news_ids"]

    embeddings = np.asarray(
        embedding_data["embeddings"],
        dtype=np.float32
    )

    return news_ids, embeddings


# =========================================================
# CREATE LIVE EMBEDDINGS
# =========================================================

def create_live_embeddings():

    if not os.path.exists(
        LIVE_NEWS_PATH
    ):

        print(
            "live_news.csv not found."
        )

        return {}


    historical_news = pd.read_csv(
        NEWS_DATA_PATH
    )

    live_news = pd.read_csv(
        LIVE_NEWS_PATH
    )


    if live_news.empty:

        print(
            "No live news available."
        )

        return {}


    # -----------------------------------------------------
    # Existing 300-D embeddings
    # -----------------------------------------------------

    historical_ids, historical_embeddings = (
        load_existing_embeddings()
    )


    embedding_dimension = (
        historical_embeddings.shape[1]
    )


    # -----------------------------------------------------
    # Match historical articles to embeddings
    # -----------------------------------------------------

    historical_embedding_map = {
        str(news_id): embedding
        for news_id, embedding
        in zip(
            historical_ids,
            historical_embeddings
        )
    }


    # -----------------------------------------------------
    # Historical text
    # -----------------------------------------------------

    historical_texts = [
        historical_text(row)
        for _, row in historical_news.iterrows()
    ]


    # -----------------------------------------------------
    # TF-IDF representation
    # -----------------------------------------------------

    vectorizer = TfidfVectorizer(
        max_features=50000,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2
    )


    historical_tfidf = vectorizer.fit_transform(
        historical_texts
    )


    # Normalize historical embeddings
    historical_embeddings_normalized = normalize(
        historical_embeddings,
        axis=1
    )


    # -----------------------------------------------------
    # Create live embeddings
    # -----------------------------------------------------

    live_embeddings = {}

    live_texts = [
        live_text(row)
        for _, row in live_news.iterrows()
    ]


    live_tfidf = vectorizer.transform(
        live_texts
    )


    # -----------------------------------------------------
    # Find similar historical articles
    # -----------------------------------------------------

    similarity_matrix = (
        live_tfidf
        @ historical_tfidf.T
    )


    for live_index, (_, row) in enumerate(
        live_news.iterrows()
    ):

        news_id = str(
            row["News_ID"]
        ).strip()


        if not news_id:

            continue


        similarities = (
            similarity_matrix[
                live_index
            ]
            .toarray()
            .ravel()
        )


        # -------------------------------------------------
        # Top historical articles
        # -------------------------------------------------

        top_n = min(
            10,
            len(similarities)
        )


        if top_n == 0:

            continue


        top_indices = np.argpartition(
            similarities,
            -top_n
        )[-top_n:]


        top_indices = top_indices[
            np.argsort(
                similarities[top_indices]
            )[::-1]
        ]


        selected_embeddings = []
        selected_weights = []


        for index in top_indices:

            similarity = float(
                similarities[index]
            )


            if similarity <= 0:

                continue


            historical_id = str(
                historical_news.iloc[
                    index
                ]["News_ID"]
            ).strip()


            embedding = (
                historical_embedding_map
                .get(historical_id)
            )


            if embedding is None:

                continue


            selected_embeddings.append(
                embedding
            )

            selected_weights.append(
                similarity
            )


        # -------------------------------------------------
        # Weighted average
        # -------------------------------------------------

        if selected_embeddings:

            vectors = np.asarray(
                selected_embeddings,
                dtype=np.float32
            )

            weights = np.asarray(
                selected_weights,
                dtype=np.float32
            )

            weights = (
                weights
                / weights.sum()
            )


            live_embedding = np.average(
                vectors,
                axis=0,
                weights=weights
            )


        else:

            # No textual match.
            # Use zero vector so the article
            # can be handled separately.

            live_embedding = np.zeros(
                embedding_dimension,
                dtype=np.float32
            )


        live_embeddings[
            news_id
        ] = live_embedding.astype(
            np.float32
        )


    # -----------------------------------------------------
    # Save
    # -----------------------------------------------------

    os.makedirs(
        os.path.dirname(
            LIVE_EMBEDDINGS_PATH
        ),
        exist_ok=True
    )


    with open(
        LIVE_EMBEDDINGS_PATH,
        "wb"
    ) as f:

        pickle.dump(
            live_embeddings,
            f
        )


    print(
        f"Created embeddings for "
        f"{len(live_embeddings)} live articles."
    )

    print(
        f"Embedding dimension: "
        f"{embedding_dimension}"
    )

    return live_embeddings


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    create_live_embeddings()