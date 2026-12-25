"""
Extra signals added to the neural model's score, used by the site and by
the evaluation (mind/blend_study.py), so both compute them the same way:

    model    the dot product of the user and article vectors
    match    how close the article is to the most similar articles the
             reader opened; the user vector alone averages interests away
    topic    how much more the reader opens this subcategory than others do
    clicks   recent clicks on the article compared with what is expected
             if every article of a list had the same chance

The weights are in models/blend.json. Only numpy is needed.
"""

import json
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

SIGNALS = ("model", "match", "topic", "clicks")

BLEND_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models", "blend.json"
)

HISTORY = 50
# How strongly the match looks at the closest read articles only.
SHARPNESS = 10.0
# Articles read by an average reader, added to every history.
TOPIC_SMOOTHING = 5.0
# Clicks at the expected rate, added to every article: a few clicks on a
# quiet site move the score only a little.
CLICK_SMOOTHING = 5.0


def unit(vectors, center):
    """
    Remove the direction all articles share, then scale to length one.
    """

    moved = np.asarray(vectors, dtype=np.float32) - center
    lengths = np.linalg.norm(moved, axis=-1, keepdims=True)

    return moved / np.maximum(lengths, 1e-9)


def match(candidates, history):
    """
    Args:
        candidates, history: Rows from unit(); the history not empty.
    """

    similar = candidates @ history[-HISTORY:].T
    weights = np.exp(SHARPNESS * (similar - similar.max(axis=1, keepdims=True)))

    return (weights * similar).sum(axis=1) / weights.sum(axis=1)


def topic(read, total, usual):
    """
    Args:
        read: How many of the `total` read articles are in the topic.
        usual: Share of the topic among all readers.
    """

    return np.log(
        (read + TOPIC_SMOOTHING * usual) / ((total + TOPIC_SMOOTHING) * usual)
    )


def clicks(clicked, expected):
    return np.log(
        (np.asarray(clicked, dtype=float) + CLICK_SMOOTHING)
        / (np.asarray(expected, dtype=float) + CLICK_SMOOTHING)
    )


@dataclass
class Reader:
    """
    What the blend needs to know about one reader.

    Args:
        vectors, topics: Vector and subcategory of every article they
            read, oldest first. Empty for a reader known only by their
            chosen topics: the signals were not measured for those.
        topic_of: Function (news_id, live article or None) -> subcategory.
        clicks (dict): news_id -> (clicked, expected), see
            user_store.recent_clicks.
        history_share: How far to trust the reading history, 0 to 1.
    """

    vectors: list
    topics: list
    topic_of: Callable
    clicks: dict = field(default_factory=dict)
    history_share: float = 1.0


class Blend:
    """
    Args:
        weights (dict): One weight per name in SIGNALS.
        usual (dict): Subcategory -> share of all articles read.
    """

    def __init__(self, weights, usual):
        self.weights = {name: float(weights[name]) for name in SIGNALS}
        self.usual = usual
        self.rare = min(usual.values()) if usual else 1.0

    @classmethod
    def load(cls, path=BLEND_PATH):
        """None if there is no such file: the model's score is used alone."""

        try:
            with open(path, encoding="utf-8") as f:
                saved = json.load(f)
        except FileNotFoundError:
            return None

        return cls(saved["weights"], saved["usual"])

    def score(self, model_scores, candidates, topics, history, read_topics,
              live_clicks, history_share=1.0):
        """
        Args:
            model_scores: One dot product per candidate.
            candidates, history: Article vectors from unit().
            topics, read_topics: The subcategory of each of them.
            live_clicks: (clicked, expected) per candidate.
            history_share: Multiplies the match and topic signals.
        """

        total = self.weights["model"] * np.asarray(model_scores, dtype=float)

        if len(history):
            read = Counter(read_topics)
            usual = np.array([self.usual.get(t, self.rare) for t in topics])
            total = total + history_share * (
                self.weights["match"] * match(candidates, history)
                + self.weights["topic"] * topic(
                    np.array([read[t] for t in topics]), len(read_topics), usual
                )
            )

        clicked, expected = np.asarray(live_clicks, dtype=float).reshape(-1, 2).T

        return total + self.weights["clicks"] * clicks(clicked, expected)
