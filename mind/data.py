"""
Loading and splitting the prepared MIND-small data.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .prepare import NEWS_PATH, impressions_path
from .time_order import find_last_day, impression_times


MAX_HISTORY = 50


@dataclass
class Impressions:
    """
    Articles shown to users. See mind/prepare.py for the layout.
    """

    candidates: np.ndarray
    clicks: np.ndarray
    offsets: np.ndarray
    users: np.ndarray
    histories: list  # user -> array of article rows, oldest first

    def __len__(self):
        return len(self.users)

    @property
    def groups(self):
        """Impression number of every candidate."""
        return np.repeat(np.arange(len(self)), np.diff(self.offsets))

    def select(self, chosen):
        """Keep only the impressions where the mask is true."""
        sizes = np.diff(self.offsets)
        rows = np.repeat(chosen, sizes)

        return Impressions(
            self.candidates[rows],
            self.clicks[rows],
            np.append(0, np.cumsum(sizes[chosen])),
            self.users[chosen],
            self.histories
        )

    def take(self, order):
        """Put the impressions in the given order."""
        sizes = np.diff(self.offsets)[order]
        offsets = np.append(0, np.cumsum(sizes))
        rows = (
            np.repeat(self.offsets[order] - offsets[:-1], sizes)
            + np.arange(offsets[-1])
        )

        return Impressions(
            self.candidates[rows],
            self.clicks[rows],
            offsets,
            self.users[order],
            self.histories
        )


def load_impressions(name):
    with np.load(impressions_path(name)) as data:
        return Impressions(
            data["candidates"],
            data["clicks"],
            data["offsets"],
            data["users"],
            np.split(data["histories"], data["history_offsets"][1:-1])
        )


def load_news():
    return pd.read_pickle(NEWS_PATH)


def load_hours(name):
    with np.load(impressions_path(name)) as data:
        return data["hours"]


@dataclass
class TrainingDays:
    """
    early       training days before the last; fits the base models
    blend       70% of the last day's users; trains the ranker
    validation  30% of the last day's users; chooses settings
    full        the whole training period; base models are fitted on it
                again before predicting the test day
    """

    early: Impressions
    blend: Impressions
    validation: Impressions
    full: Impressions


def load_training_days(seed=0):
    """
    Split the training period by day, so that choosing settings is the
    same task as the final test: predicting the following day.
    """

    train = load_impressions("train")
    times = impression_times(train, load_impressions("test"))
    last_day, uncertain = find_last_day(times, load_hours("train"))

    # The last day comes after everything else, also where the recovered
    # times overlap slightly.
    times = np.where(last_day, times + 10, times)
    order = np.argsort(np.nan_to_num(times, nan=-np.inf), kind="stable")
    full = train.take(order)
    last_day, uncertain = last_day[order], uncertain[order]
    in_blend = (
        np.random.default_rng(seed).random(len(full.histories)) < 0.7
    )[full.users]

    return TrainingDays(
        early=full.select(~last_day & ~uncertain),
        blend=full.select(last_day & in_blend),
        validation=full.select(last_day & ~in_blend),
        full=full
    )


def sample_batches(fit, batch_size, n_negatives, rng):
    """
    Pair every click with random unclicked articles from the same
    impression. Yields (users, candidates), with the click first.

    Users come in random order with their clicks next to each other, so
    that each history only has to be encoded once per batch.
    """

    positions = np.flatnonzero(fit.clicks == 1)
    groups = fit.groups[positions]

    unclicked = np.flatnonzero(fit.clicks == 0)
    counts = np.bincount(fit.groups[unclicked], minlength=len(fit))
    starts = np.append(0, np.cumsum(counts))

    usable = counts[groups] > 0
    positions, groups = positions[usable], groups[usable]
    user_order = rng.permutation(len(fit.histories))
    order = np.argsort(user_order[fit.users[groups]], kind="stable")

    for start in range(0, len(order), batch_size):
        chosen = order[start:start + batch_size]
        group = groups[chosen]
        draws = (
            rng.random((len(chosen), n_negatives))
            * counts[group][:, None]
        ).astype(np.int64)
        negatives = unclicked[starts[group][:, None] + draws]

        yield (
            fit.users[group],
            fit.candidates[
                np.column_stack([positions[chosen], negatives])
            ]
        )
