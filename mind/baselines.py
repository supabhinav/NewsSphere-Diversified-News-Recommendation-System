"""
Simple scorers. Each takes the impressions to score and returns one
score per candidate, using only what is known from the fit data.
"""

import numpy as np

from backend.collaborative import CollaborativeModel
from backend.content_based import normalize_rows
from backend.hybrid import ALPHA, min_max


def click_counts(fit, n_news):
    shown = np.bincount(fit.candidates, minlength=n_news)
    clicked = np.bincount(
        fit.candidates[fit.clicks == 1],
        minlength=n_news
    )
    return shown, clicked


class Random:
    def __init__(self, seed=0):
        self.seed = seed

    def score(self, impressions):
        return np.random.default_rng(self.seed).random(
            len(impressions.candidates)
        )


class Popularity:
    """
    Click-through rate in the fit data. Rarely shown articles are pulled
    towards the average; unseen ones get exactly the average.
    """

    def __init__(self, fit, n_news, smoothing=100):
        shown, clicked = click_counts(fit, n_news)
        average = clicked.sum() / shown.sum()
        self.rate = (
            (clicked + smoothing * average) / (shown + smoothing)
        )

    def score(self, impressions):
        return self.rate[impressions.candidates]


def mean_vector(vectors, history):
    return (
        vectors[history].mean(axis=0)
        if len(history)
        else np.zeros(vectors.shape[1], dtype=np.float32)
    )


class Content:
    """
    Cosine similarity to the average embedding of the history.
    """

    def __init__(self, vectors):
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.unit = normalize_rows(vectors)

    def score(self, impressions):
        profiles = normalize_rows([
            mean_vector(self.vectors, history)
            for history in impressions.histories
        ])
        users = impressions.users[impressions.groups]

        return np.einsum(
            "ij,ij->i",
            profiles[users],
            self.unit[impressions.candidates]
        )


def readers(fit):
    """
    user -> every article read before or clicked during the fit period.
    """

    clicked = fit.clicks == 1
    result = {
        user: set(fit.histories[user].tolist())
        for user in np.unique(fit.users)
    }

    for user, news in zip(
        fit.users[fit.groups[clicked]].tolist(),
        fit.candidates[clicked].tolist()
    ):
        result[user].add(news)

    return result


class ItemFactors:
    """
    ALS article factors. Users are represented by solving for the vector
    that best explains their history, so new users work too.
    """

    def __init__(self, als, n_news):
        factors = als.articles.shape[1]

        self.articles = np.zeros((n_news, factors), dtype=np.float32)
        self.articles[als.news_ids] = als.articles
        self.regularization = als.regularization
        self.confidence = als.confidence
        self.base = (
            als.articles.T @ als.articles
            + als.regularization * np.eye(factors, dtype=np.float32)
        )

    def user_vector(self, history):
        vectors = self.articles[np.unique(history)]

        return np.linalg.solve(
            self.base + self.confidence * (vectors.T @ vectors),
            (1 + self.confidence) * vectors.sum(axis=0)
        )

    def score(self, impressions):
        users = np.unique(impressions.users)
        vectors = np.zeros(
            (len(impressions.histories), self.articles.shape[1]),
            dtype=np.float32
        )

        for user in users:
            vectors[user] = self.user_vector(impressions.histories[user])

        return np.einsum(
            "ij,ij->i",
            vectors[impressions.users[impressions.groups]],
            self.articles[impressions.candidates]
        )


class AppHybrid:
    """
    The scoring of the app's original hybrid (backend/hybrid.py).
    """

    def __init__(self, fit_readers, vectors, alpha=ALPHA):
        self.collaborative = CollaborativeModel(fit_readers)
        self.content = Content(vectors)
        self.alpha = alpha

    def score(self, impressions):
        similarity = self.content.score(impressions)
        result = np.empty(len(impressions.candidates))
        cache = {}

        for i, user in enumerate(impressions.users.tolist()):
            if user not in cache:
                cache[user] = self.collaborative.scores(
                    impressions.histories[user].tolist()
                )

            part = slice(
                impressions.offsets[i],
                impressions.offsets[i + 1]
            )
            result[part] = (
                self.alpha * min_max([
                    cache[user].get(news, 0.0)
                    for news in impressions.candidates[part].tolist()
                ])
                + (1 - self.alpha) * min_max(similarity[part])
            )

        return result
