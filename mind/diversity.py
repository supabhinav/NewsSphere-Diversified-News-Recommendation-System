"""
Diversity re-ranking methods and the metrics to judge them.
"""

import numpy as np

from backend.diversity_ReRank import diversity_re_rank
from backend.hybrid import min_max


TOP_K = 10


def mmr(relevance, vectors, weight):
    """
    The app's re-ranking: relevance minus similarity to the articles
    already chosen.
    """

    items = [(i, float(r)) for i, r in enumerate(relevance)]

    # It starts from the most relevant article.
    items.sort(key=lambda item: -item[1])

    return [
        i for i, _ in diversity_re_rank(items, vectors, TOP_K, weight)
    ]


def dpp(relevance, vectors, weight):
    """
    Greedy determinantal point process (Chen et al., 2018). Chooses
    articles that are relevant and span different directions.
    """

    if weight >= 1:
        raise ValueError("DPP needs a weight below 1")

    quality = np.exp((1 - weight) / max(weight, 1e-6) * relevance / 2)
    quality = np.minimum(quality, 1e6)
    similarity = (1 + vectors @ vectors.T) / 2
    kernel = quality[:, None] * similarity * quality[None, :]

    gains = np.diag(kernel).copy()
    basis = np.zeros((TOP_K, len(relevance)))
    chosen = []

    for step in range(min(TOP_K, len(relevance))):
        best = int(np.argmax(gains))

        if gains[best] <= 1e-10:
            break

        chosen.append(best)
        row = (
            kernel[best] - basis[:step, best] @ basis[:step]
        ) / np.sqrt(gains[best])
        basis[step] = row
        gains = gains - row ** 2
        gains[chosen] = -np.inf

    return chosen


def interest_breadth(history, categories, n_categories):
    """
    0 if the user reads one category only, 1 if all of them equally.
    """

    if len(history) == 0:
        return 0.5

    share = np.bincount(categories[history], minlength=n_categories)
    share = share[share > 0] / len(history)

    return float(-(share * np.log(share)).sum() / np.log(n_categories))


def re_rank(impressions, scores, vectors, method, weights):
    """
    Re-rank the top of every impression.

    Args:
        vectors: Unit-length article vectors used to judge similarity.
        weights: Diversity weight of each impression.

    Returns:
        (scores, tops): new scores with the same order as the new
        ranking, and the top articles of each impression.
    """

    result = np.empty(len(scores))
    tops = []

    for i in range(len(impressions)):
        part = slice(impressions.offsets[i], impressions.offsets[i + 1])
        articles = impressions.candidates[part]
        relevance = min_max(scores[part])
        order = np.argsort(-relevance, kind="stable")

        if weights[i] > 0:
            top = method(relevance, vectors[articles], weights[i])
            chosen = set(top)
            order = np.array(
                top + [j for j in order.tolist() if j not in chosen]
            )

        ranking = np.empty(len(order))
        ranking[order] = -np.arange(len(order))
        result[part] = ranking
        tops.append(articles[order[:TOP_K]])

    return result, tops


def list_metrics(tops, vectors, categories):
    """
    Diversity of the recommended lists: average cosine distance between
    pairs, and number of different categories.
    """

    distances, counts = [], []

    for top in tops:
        n = len(top)
        similarity = vectors[top] @ vectors[top].T
        distances.append(
            1 - (similarity.sum() - np.trace(similarity)) / (n * (n - 1))
        )
        counts.append(len(np.unique(categories[top])))

    return {
        "diversity": np.array(distances),
        "categories": np.array(counts, dtype=float)
    }
