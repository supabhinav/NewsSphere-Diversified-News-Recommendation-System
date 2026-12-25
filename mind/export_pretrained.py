"""
Prepare the model trained on a GPU for the app.

    python -m mind.export_pretrained path/to/pretrained.pt

Writes, in models/:
    pretrained.pt            weights, without the MIND article vectors
    language_model/          the language model's settings and tokenizer,
                             so the app needs no download when it starts
    pretrained_vectors.npz   vectors of the articles in news_data.csv,
                             taken from the exported file
"""

import os
import sys

import numpy as np
import pandas as pd
import torch

from backend.database import NEWS_DATA_PATH
from backend.neural import (
    LANGUAGE_MODEL_DIR,
    PRETRAINED_PATH,
    PRETRAINED_VECTORS_PATH,
)

from .data import load_news
from .pretrained import TEXT_TOKENS


def main(source):
    state = torch.load(source, map_location="cpu", weights_only=True)
    news = load_news()

    if len(state["article_vectors"]) != len(news):
        raise ValueError("The vectors do not match the MIND articles")

    from transformers import AutoConfig, AutoTokenizer

    name = state["language_model"]
    AutoConfig.from_pretrained(name).save_pretrained(LANGUAGE_MODEL_DIR)
    AutoTokenizer.from_pretrained(name).save_pretrained(LANGUAGE_MODEL_DIR)

    torch.save(
        {
            "weights": state["weights"],
            "language_model": name,
            "history": state["history"],
            "summaries": state.get("summaries", False),
            "text_tokens": state.get("text_tokens", TEXT_TOKENS),
        },
        PRETRAINED_PATH,
    )

    shown = set(
        pd.read_csv(NEWS_DATA_PATH, usecols=["News_ID"], dtype=str)["News_ID"]
    )
    rows = np.flatnonzero(news["news_id"].isin(shown).to_numpy())

    np.savez(
        PRETRAINED_VECTORS_PATH,
        news_ids=news["news_id"].to_numpy(str)[rows],
        vectors=state["article_vectors"][rows].numpy().astype(np.float16),
    )

    print(
        f"Saved {len(rows):,} article vectors; weights "
        f"{os.path.getsize(PRETRAINED_PATH) / 1e6:.0f} MB"
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
