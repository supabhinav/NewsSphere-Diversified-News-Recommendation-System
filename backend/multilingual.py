"""
Recommending Hindi news from what a reader read, in any language.

The recommender (neural.py) reads English only, so Hindi articles are
ranked here, in one of two ways:

1. With the multilingual model: a sentence encoder trained so that a
   sentence and its translation get nearby vectors
   (paraphrase-multilingual-MiniLM-L12-v2, 50+ languages). The reader is
   the mean vector of their recent headlines, English or Hindi, and the
   Hindi articles closest to it are picked. The reason shown is the
   read headline closest to the pick: "Because you read ..." works
   across languages.
2. Without it: by topic. Hindi articles in the topics the reader reads
   most, newest first.

The model is not in the repository (about 240 MB). Get it with

    python -m backend.multilingual --download
"""

import argparse
import logging
import os
import threading

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models", "multilingual")
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_FILES = [
    "config.json", "model.safetensors", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json",
    "sentencepiece.bpe.model",
]

MAX_TOKENS = 64
BATCH_SIZE = 32
# Recent reads that make up the reader's vector.
HISTORY = 30


class Encoder:
    def __init__(self, folder=MODEL_DIR):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        # Saved at half precision to keep the files small; computed in
        # full precision, which CPUs do faster.
        self.model = AutoModel.from_pretrained(folder).float().eval()
        self.cache = {}
        self.lock = threading.Lock()

    def encode(self, texts):
        """
        Unit vectors, one row per text: the mean of the token vectors,
        as the model was trained.
        """

        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))

        for start in range(0, len(missing), BATCH_SIZE):
            batch = missing[start:start + BATCH_SIZE]
            tokens = self.tokenizer(
                batch, padding=True, truncation=True,
                max_length=MAX_TOKENS, return_tensors="pt",
            )

            with self.torch.no_grad():
                states = self.model(**tokens).last_hidden_state

            mask = tokens["attention_mask"].unsqueeze(-1).float()
            vectors = (states * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            vectors = self.torch.nn.functional.normalize(vectors, dim=1).numpy()

            with self.lock:
                if len(self.cache) > 20_000:
                    self.cache.clear()

                self.cache.update(zip(batch, vectors))

        return np.stack([self.cache[t] for t in texts]) if texts else np.zeros((0, 384))


_encoder = None
_encoder_lock = threading.Lock()
_failed = False


def available(folder=MODEL_DIR):
    return all(
        os.path.isfile(os.path.join(folder, name))
        for name in ("config.json", "model.safetensors")
    )


def encoder():
    """
    The multilingual encoder, or None if it was not downloaded.
    """

    global _encoder, _failed

    if _encoder is not None or _failed or not available():
        return _encoder

    with _encoder_lock:
        if _encoder is None and not _failed:
            try:
                _encoder = Encoder()
                logger.info("Multilingual model loaded")
            except Exception:
                logger.exception("Could not load the multilingual model")
                _failed = True

    return _encoder


def rank(read_titles, candidates, topic_of, now=None, model=None):
    """
    Order candidate articles for a reader.

    Args:
        read_titles: [(title, category)] of what the reader read, oldest
            first. English or Hindi.
        candidates: [(news_id, article dict)].
        topic_of: Function category -> topic name or None.
        model: An Encoder, or None to rank by topic.

    Returns [(news_id, score, reason)], best first.
    """

    if not candidates:
        return []

    recent = [(t, c) for t, c in read_titles if isinstance(t, str) and t][-HISTORY:]
    titles = [article.get("Title") or "" for _, article in candidates]

    if model is not None and recent:
        read = model.encode([t for t, _ in recent])
        user = read.mean(axis=0)
        user /= max(np.linalg.norm(user), 1e-9)
        vectors = model.encode(titles)
        scores = vectors @ user
        nearest = np.argmax(vectors @ read.T, axis=1)

        ranked = [
            (news_id, float(score), f"Because you read \u201c{recent[int(n)][0]}\u201d")
            for (news_id, _), score, n in zip(candidates, scores, nearest)
        ]
    else:
        topics = pd.Series([topic_of(c) for _, c in recent]).value_counts(normalize=True)
        now = now or pd.Timestamp.now(tz="UTC")
        dates = pd.to_datetime(
            [article.get("Published_Date") for _, article in candidates],
            errors="coerce", utc=True, format="mixed",
        )
        ranked = []

        for (news_id, article), date in zip(candidates, dates):
            topic = topic_of(article.get("Category"))
            share = float(topics.get(topic, 0.0)) if topic else 0.0
            age = (now - date).total_seconds() / 3600 if pd.notna(date) else 72.0
            # Topic first; among equals, newer first.
            score = share + 0.1 * np.exp(-max(age, 0.0) / 24)
            reason = (
                f"In Hindi, on {topic.title()}, which you read most"
                if share > 0 and topic else "Latest Hindi news"
            )
            ranked.append((news_id, float(score), reason))

    ranked.sort(key=lambda item: -item[1])
    return ranked


def download(folder=MODEL_DIR):
    """
    Download the model from Hugging Face and save it at half precision.
    """

    import tempfile

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    with tempfile.TemporaryDirectory() as temporary:
        snapshot_download(MODEL_NAME, local_dir=temporary, allow_patterns=MODEL_FILES)
        model = AutoModel.from_pretrained(temporary, dtype=torch.float16)
        tokenizer = AutoTokenizer.from_pretrained(temporary)
        os.makedirs(folder, exist_ok=True)
        model.save_pretrained(folder)
        tokenizer.save_pretrained(folder)

    size = sum(
        os.path.getsize(os.path.join(folder, name)) for name in os.listdir(folder)
    )
    print(f"Saved {MODEL_NAME} to {folder} ({size / 1e6:.0f} MB)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--download", action="store_true", help="download the model")
    args = parser.parse_args()

    if args.download:
        download()
    else:
        print("Model present:", available())


if __name__ == "__main__":
    main()
