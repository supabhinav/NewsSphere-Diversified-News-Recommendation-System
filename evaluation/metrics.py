"""
Ranking, diversity, novelty and coverage metrics.

With one hidden article per user, Recall@K is the hit rate at K.
"""

import numpy as np


def ranking_metrics(recommended, target, cutoffs=(5, 10)):
    rank = (
        recommended.index(target) + 1
        if target in recommended
        else None
    )
    result = {}

    for k in cutoffs:
        hit = rank is not None and rank <= k
        result[f"recall@{k}"] = float(hit)
        result[f"ndcg@{k}"] = 1.0 / np.log2(rank + 1) if hit else 0.0

    k = max(cutoffs)
    result[f"mrr@{k}"] = (
        1.0 / rank if rank is not None and rank <= k else 0.0
    )

    return result


def intra_list_diversity(vectors):
    """
    Average cosine distance between all pairs. Rows are unit length.
    """

    n = len(vectors)

    if n < 2:
        return 0.0

    similarity = vectors @ vectors.T
    pairs = (similarity.sum() - np.trace(similarity)) / (n * (n - 1))

    return float(1.0 - pairs)


def novelty(recommended, readers, n_users):
    """
    Average self-information in bits. Higher means less widely read.
    """

    return float(np.mean([
        -np.log2((readers.get(news_id, 0) + 1) / (n_users + 1))
        for news_id in recommended
    ])) if recommended else 0.0


def mean_and_margin(values):
    """
    Mean and the half-width of its 95% confidence interval.
    """

    values = np.asarray(values, dtype=np.float64)

    if len(values) < 2:
        return float(values.mean()), float("nan")

    margin = 1.96 * values.std(ddof=1) / np.sqrt(len(values))

    return float(values.mean()), float(margin)
