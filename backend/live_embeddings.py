import re

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer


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
# LIVE EMBEDDINGS
# =========================================================

class LiveEmbedder:
    """
    Places live articles in the historical embedding space.

    A live article gets the average embedding of its most similar
    historical articles, weighted by TF-IDF similarity.
    """

    def __init__(
        self,
        historical_news,
        embedding_rows,
        embeddings,
        n_similar=10,
        min_df=2
    ):
        """
        Args:
            historical_news (pd.DataFrame): Articles from news_data.csv.
            embedding_rows (dict): news_id -> row in embeddings.
            embeddings (np.ndarray): Historical embeddings.
        """

        # Articles with an all-zero embedding carry no information.
        usable = [
            news_id in embedding_rows
            and bool(np.any(embeddings[embedding_rows[news_id]]))
            for news_id in historical_news["News_ID"]
        ]
        historical_news = historical_news[usable]

        self.embeddings = embeddings[
            [
                embedding_rows[news_id]
                for news_id in historical_news["News_ID"]
            ]
        ]
        self.n_similar = min(n_similar, len(historical_news))

        self.vectorizer = TfidfVectorizer(
            max_features=50000,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=min_df
        )
        self.tfidf = self.vectorizer.fit_transform(
            historical_text(row)
            for row in historical_news.to_dict(orient="records")
        )

    def embed(self, live_news):
        """
        Return news_id -> embedding. The embedding is all zeros when
        no historical article shares any words with the live article.
        """

        if live_news.empty:
            return {}

        rows = live_news.to_dict(orient="records")
        similarities = (
            self.vectorizer.transform(live_text(row) for row in rows)
            @ self.tfidf.T
        )

        live_embeddings = {}

        for position, row in enumerate(rows):
            scores = similarities[position].toarray().ravel()
            top = np.argsort(-scores)[:self.n_similar]
            top = top[scores[top] > 0]

            live_embeddings[row["News_ID"]] = (
                np.average(
                    self.embeddings[top],
                    axis=0,
                    weights=scores[top]
                ).astype(np.float32)
                if len(top)
                else np.zeros(self.embeddings.shape[1], dtype=np.float32)
            )

        return live_embeddings
