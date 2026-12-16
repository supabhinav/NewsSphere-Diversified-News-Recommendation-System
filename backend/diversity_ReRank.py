import numpy as np


def diversity_re_rank(
    recommendations,
    vectors,
    top_k=10,
    lambda_div=0.5
):
    """
    MMR-style re-ranking of one user's recommendations.

    Args:
        recommendations (list): [(news_id, relevance between 0 and 1), ...].
        vectors (dict): news_id -> unit-length embedding.
        top_k (int): Number of recommendations to retain.
        lambda_div (float):
            Weight assigned to diversity.
            0 = relevance only, 1 = diversity only.

    Returns:
        list: [(news_id, relevance), ...] in the new order.
    """

    if not recommendations:
        return []

    lambda_div = max(0.0, min(1.0, lambda_div))

    relevance = np.array([score for _, score in recommendations])
    matrix = np.stack([vectors[news_id] for news_id, _ in recommendations])
    similarity = matrix @ matrix.T

    # Highest similarity of each candidate to anything selected so far.
    max_similarity = np.zeros(len(recommendations))
    available = np.ones(len(recommendations), dtype=bool)
    selected = []

    for _ in range(min(top_k, len(recommendations))):
        combined = (
            (1 - lambda_div) * relevance
            + lambda_div * (1.0 - max_similarity)
        )
        combined[~available] = -np.inf

        best = int(np.argmax(combined))
        available[best] = False

        max_similarity = (
            similarity[best]
            if not selected
            else np.maximum(max_similarity, similarity[best])
        )

        selected.append(recommendations[best])

    return selected
