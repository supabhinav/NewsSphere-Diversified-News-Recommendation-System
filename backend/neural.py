"""
The trained neural news model, as used by the app.

Three versions, all made by the code in mind/:

    pair      The next one and a model in models/second/, averaged
              (mind/pair_models.py). Not in use: DistilBERT adds nothing
              to the present RoBERTa model.
    language  models/pretrained.pt, models/language_model/ and
              models/pretrained_vectors.npz, a fine-tuned RoBERTa
              (mind/install_gpu_results.py). Needs transformers.
    words     models/news_model.pt and models/article_vectors.npz
              (mind/train.py and mind/export.py).

The first one whose files and packages are present is used
(NEWSSPHERE_SMALL_MODEL=1 skips the pair, for a small server). Without
either, or without PyTorch, the app falls back to the hybrid recommender.
"""

import functools
import hashlib
import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .blend import Blend, unit
from .display import headline
from .diversity_ReRank import diversity_re_rank
from .hybrid import LAMBDA_DIV, min_max

from mind.article_text import with_summary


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

SECOND_MODEL_DIR = os.path.join(BASE_DIR, "models", "second")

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

# Dataset articles the model picks for the blend (backend/blend.py) to
# order; computing the other signals for all of them would be slow.
SHORTLIST = 500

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
                 name="neural", encode_texts=None, blend=None,
                 summaries=False):
        """
        summaries (bool): The model was trained to read the summary of an
            article after its title.
        blend (Blend): Optional signals added to the model's score.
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
        self.blend = blend
        self.summaries = summaries
        self.center = self.vectors.mean(axis=0)
        self.rows = {
            news_id: row
            for row, news_id in enumerate(self.news_ids.tolist())
        }
        # (title, category) -> vector of live articles, newest last.
        self._live = OrderedDict()
        self._live_lock = threading.Lock()

    def encode_live(self, title, category, summary=None):
        """
        Remembered by title: a read article is kept without its summary,
        and gets the vector it had while it was shown.
        """

        key = (title, category)

        with self._live_lock:
            if key in self._live:
                self._live.move_to_end(key)
                return self._live[key]

        vector = self.encode_text(
            *LIVE_CATEGORIES.get(category, ("news", "newsus")),
            self.text(title, summary)
        )
        self._remember({key: vector})

        return vector

    def text(self, title, summary):
        return with_summary(title, summary) if self.summaries else title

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
            missing = {
                (headline(a), a.get("Category")): a.get("Description")
                for a in articles
                if a.get("Title") and a.get("News_ID") not in self.rows
                and (headline(a), a.get("Category")) not in self._live
            }

        keys = list(missing)

        for start in range(0, len(keys), batch_size):
            batch = keys[start:start + batch_size]
            vectors = self.encode_texts([
                (
                    *LIVE_CATEGORIES.get(category, ("news", "newsus")),
                    self.text(title, missing[title, category])
                )
                for title, category in batch
            ])
            self._remember(dict(zip(batch, vectors)))
            time.sleep(pause)

        return len(missing)

    def article_vector(self, news_id, article=None):
        """
        Args:
            article (dict): Title, Category, Publisher and Description of
                a live article. Not needed for dataset articles.
        """

        row = self.rows.get(news_id)

        if row is not None:
            return self.vectors[row]

        if not article or not article.get("Title"):
            return None

        return self.encode_live(
            headline(article), article.get("Category"), article.get("Description")
        )

    def story_vector(self, news_id, article=None):
        """The vector that stories.py was tuned with."""
        return self.article_vector(news_id, article)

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

    def ranked(self, user, news_ids, vectors, articles=None, reader=None):
        """
        [(news_id, score), ...], best first: the dot product with the
        user vector, and the signals of the blend if there is one.

        Args:
            articles (dict): news_id -> live article, for live ones.
            reader (blend.Reader): None to use the dot product alone.
        """

        scores = vectors @ user

        if self.blend is not None and reader is not None and len(news_ids):
            articles = articles or {}
            history = (
                unit(np.stack(reader.vectors), self.center)
                if reader.vectors else np.empty((0, len(self.center)))
            )
            scores = self.blend.score(
                scores,
                unit(vectors, self.center),
                [reader.topic_of(i, articles.get(i)) for i in news_ids],
                history,
                reader.topics,
                [reader.clicks.get(i, (0, 0)) for i in news_ids],
                reader.history_share
            )

        order = np.argsort(-scores, kind="stable")
        return [(news_ids[i], scores[i]) for i in order]

    def recommend(self, user, seen, index, title, top_k, reader=None):
        """
        Best unread dataset articles for a user vector.

        Args:
            index (ArticleIndex): Articles that can be displayed, with
                the vectors used to compare them for diversity.
            title: Function news_id -> title.
            reader (blend.Reader): For the signals of the blend.
        """

        scores = self.vectors @ user
        # Some will be dropped: read already, or repeating a story.
        wanted = min(
            (3 * POOL_SIZE if self.blend is None else SHORTLIST) + len(seen),
            len(scores)
        )
        best = np.argpartition(-scores, wanted - 1)[:wanted]

        return pick_diverse(
            self.ranked(
                user, self.news_ids[best].tolist(), self.vectors[best],
                reader=reader
            ),
            seen, index, title, top_k
        )

    def recommend_live(self, user, seen, articles, index, top_k, reader=None):
        """
        The same for live articles. `articles` is news_id -> dict.
        """

        if not articles:
            return []

        return pick_diverse(
            self.ranked(
                user,
                list(articles),
                np.stack([
                    self.article_vector(news_id, article)
                    for news_id, article in articles.items()
                ]),
                articles,
                reader
            ),
            seen,
            index,
            lambda news_id: headline(articles[news_id]),
            top_k
        )


class PairUsers:
    """
    The user encoders of two models behind one encode_users(). A dot
    product of the joined vectors is the sum of both models' scores, each
    divided by its spread, so both count the same.
    """

    def __init__(self, models, sizes, spreads, width):
        self.models = models
        self.sizes = sizes
        self.spreads = spreads
        self.width = width

    def encode_users(self, joined, mask):
        import torch

        parts = joined.split([self.width, joined.shape[-1] - self.width], dim=-1)

        return torch.cat([
            model.encode_users(part * size, mask) * (size / spread)
            for model, part, size, spread
            in zip(self.models, parts, self.sizes, self.spreads)
        ], dim=-1)


class PairRecommender(NeuralRecommender):
    """
    Two models that make different mistakes, averaged. An article's vector
    is the first model's followed by the second's, each divided by its
    usual size (made by mind/pair_models.py).
    """

    def __init__(self, models, encoders, saved, news_ids, vectors, sizes,
                 spreads, blend):
        self.encoders = encoders
        self.reads_summary = [s.get("summaries", False) for s in saved]
        self.sizes = sizes
        self.width = vectors[0].shape[1]

        super().__init__(
            PairUsers(models, sizes, spreads, self.width),
            lambda *text: self.encode_pair([text])[0],
            saved[0]["history"], news_ids,
            join_vectors(vectors, sizes),
            name="neural ({} + {})".format(*(s["language_model"] for s in saved)),
            encode_texts=self.encode_pair, blend=blend
        )

    def text(self, title, summary):
        """What each of the two models reads."""
        return tuple(
            with_summary(title, summary) if summaries else title
            for summaries in self.reads_summary
        )

    def encode_pair(self, texts):
        return join_vectors([
            encode([
                (category, subcategory, both[i])
                for category, subcategory, both in texts
            ])
            for i, encode in enumerate(self.encoders)
        ], self.sizes)

    def story_vector(self, news_id, article=None):
        vector = self.article_vector(news_id, article)
        return None if vector is None else vector[:self.width]


def join_vectors(vectors, sizes):
    return np.concatenate([
        np.asarray(part, dtype=np.float32) / size
        for part, size in zip(vectors, sizes)
    ], axis=1)


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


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


def _language_model(weights_path, folder, vectors_path):
    """
    Returns (user and news model, encode_texts, saved settings, news ids,
    article vectors) of a model with a pretrained language model.
    """

    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    from mind.pretrained import TEXT_TOKENS, PretrainedRecommender, tokenize

    saved = torch.load(weights_path, map_location="cpu", weights_only=True)
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = PretrainedRecommender(
        AutoModel.from_config(AutoConfig.from_pretrained(folder))
    )
    model.load_state_dict(
        {name: value.float() for name, value in saved.pop("weights").items()}
    )
    model.eval()

    def encode_texts(texts):
        # The same text as in training (mind/pretrained.py).
        tokens, mask = tokenize(
            tokenizer, [f"{category}, {subcategory}: {title}"
                        for category, subcategory, title in texts],
            saved.get("text_tokens", TEXT_TOKENS)
        )

        with torch.no_grad():
            return model.encode_news(tokens, mask).numpy()

    with np.load(vectors_path) as data:
        return model, encode_texts, saved, data["news_ids"], data["vectors"]


def _load_pretrained():
    model, encode_texts, saved, news_ids, vectors = _language_model(
        PRETRAINED_PATH, LANGUAGE_MODEL_DIR, PRETRAINED_VECTORS_PATH
    )

    return NeuralRecommender(
        model, lambda *text: encode_texts([text])[0], saved["history"],
        news_ids, vectors, name=f"neural ({saved['language_model']})",
        encode_texts=encode_texts, blend=Blend.load(),
        summaries=saved.get("summaries", False),
    )


def _load_pair():
    with open(os.path.join(SECOND_MODEL_DIR, "pair.json"), encoding="utf-8") as f:
        pair = json.load(f)

    if pair["first_vectors"] != file_hash(PRETRAINED_VECTORS_PATH):
        raise ImportError(
            "models/pretrained.pt has changed; run python -m mind.pair_models again"
        )

    parts = [
        _language_model(PRETRAINED_PATH, LANGUAGE_MODEL_DIR, PRETRAINED_VECTORS_PATH),
        _language_model(
            os.path.join(SECOND_MODEL_DIR, "pretrained.pt"),
            os.path.join(SECOND_MODEL_DIR, "language_model"),
            os.path.join(SECOND_MODEL_DIR, "vectors.npz")
        ),
    ]
    models, encoders, saved, ids, vectors = zip(*parts)

    if ids[0].tolist() != ids[1].tolist():
        raise ImportError("The two models have vectors of different articles")

    return PairRecommender(
        models, encoders, saved, ids[0], vectors, pair["sizes"], pair["spreads"],
        Blend.load(os.path.join(SECOND_MODEL_DIR, "blend.json"))
    )


@functools.lru_cache(maxsize=1)
def _load():
    pair = [
        os.path.join(SECOND_MODEL_DIR, name)
        for name in ("pair.json", "pretrained.pt", "vectors.npz", "language_model")
    ]
    versions = [
        ((PRETRAINED_PATH, LANGUAGE_MODEL_DIR, PRETRAINED_VECTORS_PATH, *pair),
         _load_pair),
        ((PRETRAINED_PATH, LANGUAGE_MODEL_DIR, PRETRAINED_VECTORS_PATH),
         _load_pretrained),
        ((MODEL_PATH, VECTORS_PATH), _load_words),
    ]

    if os.environ.get("NEWSSPHERE_SMALL_MODEL") == "1":
        del versions[0]

    for paths, load in versions:
        if not all(os.path.exists(path) for path in paths):
            continue

        try:
            recommender = load()
        except ImportError as e:
            logger.warning("Cannot load %s: %s", paths[-1], e)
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
