"""
The standard MIND metrics: AUC, MRR, NDCG@5 and NDCG@10.

Each is computed within an impression, over the articles that were
shown, and then averaged over impressions.
"""

import numpy as np


def ranks_in_impression(impressions, scores, seed=0):
    """
    Rank (1 = best) of every candidate. Ties are broken at random.
    """

    groups = impressions.groups
    noise = np.random.default_rng(seed).random(len(scores))
    order = np.lexsort((noise, -np.asarray(scores), groups))

    ranks = np.empty(len(scores), dtype=np.int64)
    ranks[order] = (
        np.arange(len(scores)) - impressions.offsets[groups] + 1
    )

    return ranks


def impression_metrics(impressions, scores):
    """
    Return metric name -> one value per impression. Impressions in which
    everything or nothing was clicked are left out.
    """

    if not np.all(np.isfinite(scores)):
        raise ValueError("Scores must be finite")

    ranks = ranks_in_impression(impressions, scores)
    groups = impressions.groups
    clicked = impressions.clicks == 1
    n = len(impressions)

    def total(values):
        return np.bincount(groups[clicked], values[clicked], minlength=n)

    positives = np.bincount(groups[clicked], minlength=n)
    negatives = np.diff(impressions.offsets) - positives
    usable = (positives > 0) & (negatives > 0)

    with np.errstate(divide="ignore", invalid="ignore"):
        # Share of (clicked, not clicked) pairs in the right order.
        misplaced = total(ranks) - positives * (positives + 1) / 2
        result = {
            "auc": 1 - misplaced / (positives * negatives),
            "mrr": total(1 / ranks) / positives
        }

        for k in (5, 10):
            gain = np.where(ranks <= k, 1 / np.log2(ranks + 1), 0.0)
            ideal = np.append(
                0,
                np.cumsum(1 / np.log2(np.arange(2, k + 2)))
            )
            result[f"ndcg@{k}"] = (
                total(gain) / ideal[np.minimum(positives, k)]
            )

    return {name: values[usable] for name, values in result.items()}
