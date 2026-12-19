"""
Recommenders to compare. Each one is built from the training histories
and provides recommend(user_id, history, k) -> list of news IDs.
"""

from collections import Counter

import numpy as np

from backend.collaborative import N_NEIGHBOURS, CollaborativeModel
from backend.hybrid import (
    ALPHA,
    LAMBDA_DIV,
    hybrid_recommendations
)


class Random:
    def __init__(self, data, train, seed=0):
        self.news_ids = data.index.news_ids
        self.rng = np.random.default_rng(seed)

    def recommend(self, user_id, history, k):
        seen = set(history)
        rows = self.rng.choice(
            len(self.news_ids),
            min(k + len(seen), len(self.news_ids)),
            replace=False
        )
        unread = [
            self.news_ids[row]
            for row in rows
            if self.news_ids[row] not in seen
        ]
        return unread[:k]


class Popularity:
    """
    Articles with the most readers.
    """

    def __init__(self, data, train):
        readers = Counter(
            news_id
            for history in train.values()
            for news_id in history
        )
        self.ranking = [
            news_id
            for news_id, _ in readers.most_common()
            if news_id in data.index
        ]

    def recommend(self, user_id, history, k):
        seen = set(history)
        result = []

        for news_id in self.ranking:
            if news_id not in seen:
                result.append(news_id)

                if len(result) == k:
                    break

        return result


class Hybrid:
    """
    The recommender used by the app, on historical articles.

    alpha=0 is content-based only and alpha=1 is collaborative only
    (content similarity still breaks ties between candidates).
    """

    def __init__(
        self,
        data,
        train,
        alpha=ALPHA,
        lambda_div=LAMBDA_DIV,
        n_neighbours=N_NEIGHBOURS
    ):
        self.data = data
        self.n_neighbours = n_neighbours
        self.alpha = alpha
        self.lambda_div = lambda_div
        self.collaborative = (
            CollaborativeModel(train) if alpha > 0 else None
        )

    def recommend(self, user_id, history, k):
        profile, _ = self.data.profile(history)

        scores = (
            self.collaborative.scores(
                history,
                exclude_user=user_id,
                n_neighbours=self.n_neighbours
            )
            if self.collaborative
            else {}
        )

        return [
            news_id
            for news_id, _ in hybrid_recommendations(
                profile,
                set(history),
                scores,
                [self.data.index],
                top_k=k,
                alpha=self.alpha,
                lambda_div=self.lambda_div
            )
        ]


class ALS:
    """
    Matrix factorization for implicit feedback
    (Hu, Koren and Volinsky, 2008).
    """

    def __init__(
        self,
        data,
        train,
        factors=128,
        regularization=100.0,
        confidence=40.0,
        iterations=10,
        seed=0
    ):
        interactions = CollaborativeModel(train)

        self.regularization = regularization
        self.confidence = confidence

        self.user_rows = interactions.user_rows
        self.news_columns = interactions.news_columns
        self.news_ids = interactions.news_ids

        by_user = interactions.matrix
        by_article = by_user.T.tocsr()

        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(factors)

        self.users = np.zeros((by_user.shape[0], factors), np.float32)
        self.articles = rng.normal(
            0,
            scale,
            (by_user.shape[1], factors)
        ).astype(np.float32)

        for _ in range(iterations):
            self._solve(
                by_user, self.users, self.articles,
                regularization, confidence
            )
            self._solve(
                by_article, self.articles, self.users,
                regularization, confidence
            )

        if data is not None:
            self.displayable = np.array([
                news_id in data.index
                for news_id in self.news_ids
            ])

    @staticmethod
    def _solve(matrix, target, fixed, regularization, confidence):
        """
        Update every row of target while the other side is fixed.
        """

        base = (
            fixed.T @ fixed
            + regularization * np.eye(fixed.shape[1], dtype=np.float32)
        )

        for row in range(matrix.shape[0]):
            start, end = matrix.indptr[row], matrix.indptr[row + 1]

            if start == end:
                target[row] = 0.0
                continue

            vectors = fixed[matrix.indices[start:end]]

            target[row] = np.linalg.solve(
                base + confidence * (vectors.T @ vectors),
                (1.0 + confidence) * vectors.sum(axis=0)
            )

    def recommend(self, user_id, history, k):
        scores = self.articles @ self.users[self.user_rows[user_id]]
        scores[~self.displayable] = -np.inf
        scores[[
            self.news_columns[news_id]
            for news_id in history
        ]] = -np.inf

        best = np.argpartition(-scores, k)[:k]
        best = best[np.argsort(-scores[best])]

        return [
            self.news_ids[column]
            for column in best
            if np.isfinite(scores[column])
        ]


# Name -> function(data, train) returning a fitted recommender.
MODELS = {
    "random": Random,
    "popularity": Popularity,
    "content": lambda data, train: Hybrid(
        data, train, alpha=0.0, lambda_div=0.0
    ),
    "collaborative": lambda data, train: Hybrid(
        data, train, alpha=1.0, lambda_div=0.0
    ),
    "als": ALS,
    "hybrid_no_diversity": lambda data, train: Hybrid(
        data, train, lambda_div=0.0
    ),
    # The app's settings.
    "hybrid": Hybrid,
    # The app's settings before tuning.
    "hybrid_untuned": lambda data, train: Hybrid(
        data, train, alpha=0.5, lambda_div=0.5, n_neighbours=9
    ),
}
