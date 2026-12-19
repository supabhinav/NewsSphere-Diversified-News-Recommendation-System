"""
A LightGBM ranker that combines the base models.
"""

import lightgbm
import numpy as np

from .baselines import Content, Popularity, click_counts


# feature -> whether a higher value may only raise the score. Without
# this limit the ranker recognizes single articles by their statistics
# and memorizes which were popular that day (see mind/ranker_study.py).
FEATURES = {
    "neural": True,
    "neural_cosine": True,
    "als": True,
    "content": True,
    "click_rate": True,
    "recent_click_rate": True,
    "category_share": True,
    "subcategory_share": True,
    "history_length": False,
    "candidates": False
}

# Unknown for articles that were not shown in training.
NEEDS_TRAINING_DATA = ["als", "click_rate", "recent_click_rate"]

# Roughly the last day.
RECENT_IMPRESSIONS = 30_000

N_TREES = 50


def within_impression(impressions, values):
    """
    Standardize within each impression, as only the order there matters.
    """

    groups = impressions.groups
    sizes = np.diff(impressions.offsets)
    means = np.bincount(groups, values) / sizes
    spread = np.sqrt(
        np.bincount(groups, (values - means[groups]) ** 2) / sizes
    )

    return (values - means[groups]) / np.maximum(spread[groups], 1e-6)


def category_share(impressions, categories):
    """
    Share of the user's history in the candidate's category.
    """

    wanted = categories[impressions.candidates]
    n = categories.max() + 1
    result = np.zeros(len(wanted), dtype=np.float32)
    starts = impressions.offsets

    for i, user in enumerate(impressions.users):
        history = impressions.histories[user]

        if len(history):
            share = np.bincount(categories[history], minlength=n)
            part = slice(starts[i], starts[i + 1])
            result[part] = share[wanted[part]] / len(history)

    return result


class FeatureBuilder:
    """
    Features from models and statistics that were fitted on `fit` only.
    The impressions in `fit` must be in time order.
    """

    def __init__(self, fit, news, neural, factors, vectors, smoothing=100):
        self.neural = neural
        self.neural_content = Content(neural.news.numpy())
        self.factors = factors
        self.content = Content(vectors)
        self.categories = np.unique(
            news["cat"], return_inverse=True
        )[1]
        self.subcategories = np.unique(
            news["cat"] + "/" + news["sub_cat"], return_inverse=True
        )[1]

        self.shown, _ = click_counts(fit, len(news))
        self.rate = Popularity(fit, len(news), smoothing).rate

        recent = fit.select(
            np.arange(len(fit)) >= len(fit) - RECENT_IMPRESSIONS
        )
        self.recent_rate = Popularity(recent, len(news), smoothing).rate

    def build(self, impressions):
        """
        Returns:
            array with one row per candidate, columns as in FEATURES.
            NaN means that the article is new, which LightGBM handles
            directly.
        """

        candidates = impressions.candidates
        unseen = self.shown[candidates] == 0

        neural = self.neural.score(impressions)
        columns = {
            "neural": within_impression(impressions, neural),
            "neural_cosine": self.neural_content.score(impressions),
            "als": self.factors.score(impressions),
            "content": self.content.score(impressions),
            "click_rate": self.rate[candidates],
            "recent_click_rate": self.recent_rate[candidates],
            "category_share": category_share(
                impressions, self.categories
            ),
            "subcategory_share": category_share(
                impressions, self.subcategories
            ),
            "history_length": np.array([
                len(impressions.histories[user])
                for user in impressions.users
            ])[impressions.groups],
            "candidates": np.diff(
                impressions.offsets
            )[impressions.groups]
        }

        for name in NEEDS_TRAINING_DATA:
            columns[name] = np.where(unseen, np.nan, columns[name])

        return np.column_stack(
            [columns[name] for name in FEATURES]
        ).astype(np.float32)


def train_ranker(features, impressions, limited=True, n_trees=N_TREES):
    """
    Train on the day after the data that the base models were fitted on,
    so that new articles are as common as when the ranker is used.

    Args:
        features (np.ndarray): From FeatureBuilder.build(impressions).
        limited (bool): Apply the limits in FEATURES.
    """

    return lightgbm.train(
        {
            "objective": "lambdarank",
            "learning_rate": 0.05,
            "num_leaves": 15,
            "min_data_in_leaf": 1000,
            "monotone_constraints": [
                int(limited and rising) for rising in FEATURES.values()
            ],
            "seed": 0,
            "deterministic": True,
            "verbose": -1
        },
        lightgbm.Dataset(
            features,
            label=impressions.clicks,
            group=np.diff(impressions.offsets),
            feature_name=list(FEATURES)
        ),
        num_boost_round=n_trees
    )


class Ranker:
    def __init__(self, builder, booster):
        self.builder = builder
        self.booster = booster

    def score(self, impressions):
        return self.booster.predict(self.builder.build(impressions))
