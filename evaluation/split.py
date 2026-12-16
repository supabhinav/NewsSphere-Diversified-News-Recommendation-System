"""
Leave-one-out split of the reading histories.
"""

from dataclasses import dataclass

import numpy as np


# Users need this many articles left for training to be evaluated.
MIN_TRAIN_HISTORY = 5


@dataclass
class Split:
    train: dict    # user_id -> list of news IDs, for every user
    targets: dict  # user_id -> the hidden news ID, for evaluated users


def leave_one_out(histories, split, n_users=None, seed=0):
    """
    Hide one article per user; everything before it is training data.

    "test" hides the last article. "validation" removes the last article
    completely and hides the one before it, so settings can be chosen
    without ever looking at the test articles.

    Histories are in reading order but have no timestamps, so the split
    is in time order within a user, not between users.
    """

    if split not in ("validation", "test"):
        raise ValueError(f"Unknown split: {split}")

    n_hidden = 1 if split == "test" else 2

    train = {}
    targets = {}

    for user_id, history in histories.items():
        # Same users in both splits.
        if len(history) < MIN_TRAIN_HISTORY + 2:
            # Too short to evaluate, so all of it is training data.
            train[user_id] = list(history)
            continue

        train[user_id] = list(history[:-n_hidden])
        targets[user_id] = history[-n_hidden]

    if n_users is not None and n_users < len(targets):
        user_ids = sorted(targets)
        chosen = np.random.default_rng(seed).choice(
            len(user_ids),
            n_users,
            replace=False
        )
        targets = {
            user_ids[i]: targets[user_ids[i]]
            for i in sorted(chosen)
        }

    return Split(train, targets)
