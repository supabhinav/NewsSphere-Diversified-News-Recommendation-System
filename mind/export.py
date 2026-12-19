"""
Save the model's vector of every dataset article for the app.

    python -m mind.export
"""

import numpy as np
import pandas as pd

from backend.database import NEWS_DATA_PATH
from backend.neural import MODEL_PATH, VECTORS_PATH

from .data import load_news
from .model import encode_all_news, load_model


def main():
    shown = pd.read_csv(
        NEWS_DATA_PATH, usecols=["News_ID"], dtype=str
    )["News_ID"]

    # news_data.csv has other category names than the model learned, so
    # the text is taken from the MIND data.
    news = load_news()
    news = news[news["news_id"].isin(shown)]

    model, vocabulary, _ = load_model(MODEL_PATH)
    vectors = encode_all_news(model, vocabulary.encode_news(news))

    np.savez(
        VECTORS_PATH,
        news_ids=news["news_id"].to_numpy(str),
        vectors=vectors.numpy().astype(np.float16)
    )
    print(f"Saved {len(news):,} article vectors")


if __name__ == "__main__":
    main()
