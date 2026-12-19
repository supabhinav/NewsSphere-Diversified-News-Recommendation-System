"""
The trained neural news model, as used by the app.

Two versions, both made by the code in mind/:

    DistilBERT  models/pretrained.pt, models/language_model/ and
                models/pretrained_vectors.npz (mind/export_pretrained.py).
                The better one; needs the transformers package.
    words       models/news_model.pt and models/article_vectors.npz
                (mind/train.py and mind/export.py).

The first one whose files and packages are present is used. Without
either, or without PyTorch, the app falls back to the hybrid recommender.
"""

import functools
import logging
import os
import re
import threading
import time
from collections import OrderedDict

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .display import headline
from .diversity_ReRank import diversity_re_rank
from .hybrid import LAMBDA_DIV, min_max


logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(BASE_DIR, "models", "news_model.pt")
VECTORS_PATH = os.path.join(BASE_DIR, "models", "article_vectors.npz")

PRETRAINED_PATH = os.path.join(BASE_DIR, "models", "pretrained.pt")
LANGUAGE_MODEL_DIR = os.path.join(BASE_DIR, "models", "language_model")
PRETRAINED_VECTORS_PATH = os.path.join(
    BASE_DIR, "models", "pretrained_vectors.npz"
)

# The closest (category, subcategory) the model was trained on.
LIVE_CATEGORIES = {
    "WORLD": ("news", "newsworld"),
    "NATION": ("news", "newsus"),
    "BUSINESS": ("finance", "financenews"),
    "TECHNOLOGY": ("news", "newsscienceandtechnology"),
    "ENTERTAINMENT": ("entertainment", "entertainment-celebrity"),
    "SPORTS": ("sports", "more_sports"),
    "SCIENCE": ("news", "newsscienceandtechnology"),
    "HEALTH": ("health", "health-news")
}

# Number of articles the diversity re-ranking can choose from.
POOL_SIZE = 50

# Two titles that share this part of their words are about one story.
SAME_STORY = 0.5

# Vectors of live articles kept in memory; a week of news is about 2,000.
LIVE_CACHE_SIZE = 10_000


class NeuralRecommender:
    """
    Args:
        model: Has encode_users(history vectors, mask).
        encode_text: Function (MIND category, subcategory, title) ->
            article vector, for live articles.
        name: Shown on the insights page.
    """

    def __init__(self, model, encode_text, history_length, news_ids, vectors,
                 name="neural", encode_texts=None):
        """
        encode_texts: Optional function [(category, subcategory, title)]
            -> array of vectors, faster than encode_text one by one.
        """

        self.model = model
        self.encode_text = encode_text
        self.encode_texts = encode_texts or (
            lambda texts: np.stack([encode_text(*text) for text in texts])
        )
        self.history_length = history_length
        self.name = name
        self.news_ids = np.asarray(news_ids)
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.rows = {
            news_id: row
            for row, news_id in enumerate(self.news_ids.tolist())
        }
        # (title, category) -> vector of live articles, newest last.
        self._live = OrderedDict()
        self._live_lock = threading.Lock()

    def encode_live(self, title, category):
        key = (title, category)

        with self._live_lock:
            if key in self._live:
                self._live.move_to_end(key)
                return self._live[key]

        vector = self.encode_text(
            *LIVE_CATEGORIES.get(category, ("news", "newsus")), title
        )
        self._remember({key: vector})

        return vector

    def _remember(self, vectors):
        with self._live_lock:
            self._live.update(vectors)

            while len(self._live) > LIVE_CACHE_SIZE:
                self._live.popitem(last=False)

    def prepare_live(self, articles, batch_size=32, pause=0.01):
        """
        Encode the live articles that have no vector yet, in batches, so
        that pages find them ready. Meant for a background thread: it
        pauses between batches so requests are not starved of CPU.

        Returns the number of articles encoded.
        """

        with self._live_lock:
            missing = list(dict.fromkeys(
                (headline(a), a.get("Category"))
                for a in articles
                if a.get("Title") and a.get("News_ID") not in self.rows
                and (headline(a), a.get("Category")) not in self._live
            ))

        for start in range(0, len(missing), batch_size):
            batch = missing[start:start + batch_size]
            vectors = self.encode_texts([
                (*LIVE_CATEGORIES.get(category, ("news", "newsus")), title)
                for title, category in batch
            ])
            self._remember(dict(zip(batch, vectors)))
            time.sleep(pause)

        return len(missing)

    def article_vector(self, news_id, article=None):
        """
        Args:
            article (dict): Title, Category and Publisher of a live
                article. Not needed for dataset articles.
        """

        row = self.rows.get(news_id)

        if row is not None:
            return self.vectors[row]

        if not article or not article.get("Title"):
            return None

        return self.encode_live(headline(article), article.get("Category"))

    def user_vector(self, history_vectors):
        """
        Args:
            history_vectors (list): Vectors of the read articles,
                oldest first.
        """

        import torch

        recent = np.stack(history_vectors[-self.history_length:])

        with torch.no_grad():
            return self.model.encode_users(
                torch.from_numpy(recent[None]),
                torch.ones(1, len(recent), dtype=torch.bool)
            )[0].numpy()

    def recommend(self, user, seen, index, title, top_k):
        """
        Best unread dataset articles for a user vector.

        Args:
            index (ArticleIndex): Articles that can be displayed, with
                the vectors used to compare them for diversity.
            title: Function news_id -> title.
        """

        scores = self.vectors @ user
        # Some will be dropped: read already, or repeating a story.
        wanted = min(3 * POOL_SIZE + len(seen), len(scores))
        best = np.argpartition(-scores, wanted - 1)[:wanted]
        best = best[np.argsort(-scores[best])]

        return pick_diverse(
            [(self.news_ids[row], scores[row]) for row in best],
            seen, index, title, top_k
        )

    def recommend_live(self, user, seen, articles, index, top_k):
        """
        The same for live articles. `articles` is news_id -> dict.
        """

        scored = [
            (news_id, self.article_vector(news_id, article) @ user)
            for news_id, article in articles.items()
        ]
        scored.sort(key=lambda item: -item[1])

        return pick_diverse(
            scored,
            seen,
            index,
            lambda news_id: headline(articles[news_id]),
            top_k
        )


@functools.lru_cache(maxsize=10_000)
def key_words(title):
    return frozenset(
        word
        for word in re.findall(r"[a-z0-9]+", title.lower())
        if len(word) > 1 and word not in ENGLISH_STOP_WORDS
    )


def same_story(first, second):
    """
    Whether two titles, given as key_words(), report the same story.
    """

    shorter = min(len(first), len(second))

    return shorter > 0 and len(first & second) / shorter >= SAME_STORY


def pick_diverse(scored, seen, index, title, top_k):
    """
    Choose from scored articles, best first, without repeating a story.
    Returns [(news_id, relevance from 0 to 1), ...].
    """

    pool, stories = [], []

    for news_id, score in scored:
        news_id = str(news_id)

        if news_id in seen or news_id not in index:
            continue

        story = key_words(title(news_id))

        if any(same_story(story, other) for other in stories):
            continue

        pool.append((news_id, score))
        stories.append(story)

        if len(pool) == POOL_SIZE:
            break

    if not pool:
        return []

    news_ids = [news_id for news_id, _ in pool]

    return diversity_re_rank(
        list(zip(news_ids, min_max([s for _, s in pool]).tolist())),
        {news_id: index.vector(news_id) for news_id in news_ids},
        top_k=top_k,
        lambda_div=LAMBDA_DIV
    )


_lock = threading.Lock()


def _load_words():
    import torch
    from mind.model import load_model
    from mind.words import article_words

    model, vocabulary, history = load_model(MODEL_PATH)

    def encode_text(category, subcategory, title):
        tokens = vocabulary.encode(article_words(category, subcategory, title))

        with torch.no_grad():
            return model.encode_news(torch.from_numpy(tokens[None]))[0].numpy()

    with np.load(VECTORS_PATH) as data:
        return NeuralRecommender(
            model, encode_text, history, data["news_ids"], data["vectors"],
            name="neural (words learned from MIND)"
        )


def _load_pretrained():
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    from mind.pretrained import PretrainedRecommender, tokenize

    saved = torch.load(PRETRAINED_PATH, map_location="cpu", weights_only=True)
    tokenizer = AutoTokenizer.from_pretrained(LANGUAGE_MODEL_DIR)
    model = PretrainedRecommender(
        AutoModel.from_config(AutoConfig.from_pretrained(LANGUAGE_MODEL_DIR))
    )
    model.load_state_dict(
        {name: value.float() for name, value in saved["weights"].items()}
    )
    model.eval()

    def encode_texts(texts):
        # The same text as in training (mind/pretrained.py).
        tokens, mask = tokenize(
            tokenizer, [f"{category}, {subcategory}: {title}"
                        for category, subcategory, title in texts]
        )

        with torch.no_grad():
            return model.encode_news(tokens, mask).numpy()

    def encode_text(category, subcategory, title):
        return encode_texts([(category, subcategory, title)])[0]

    with np.load(PRETRAINED_VECTORS_PATH) as data:
        return NeuralRecommender(
            model, encode_text, saved["history"], data["news_ids"],
            data["vectors"], name=f"neural ({saved['language_model']})",
            encode_texts=encode_texts,
        )


@functools.lru_cache(maxsize=1)
def _load():
    versions = [
        ((PRETRAINED_PATH, LANGUAGE_MODEL_DIR, PRETRAINED_VECTORS_PATH),
         _load_pretrained),
        ((MODEL_PATH, VECTORS_PATH), _load_words),
    ]

    for paths, load in versions:
        if not all(os.path.exists(path) for path in paths):
            continue

        try:
            recommender = load()
        except ImportError as e:
            logger.warning("Cannot load %s: %s", paths[0], e)
            continue

        logger.info("Using the %s model", recommender.name)
        return recommender

    logger.warning("No neural model found, using the hybrid")
    return None


def recommender():
    """
    The NeuralRecommender, or None if it is not available.
    """

    with _lock:
        return _load()
