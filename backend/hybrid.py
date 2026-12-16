import numpy as np

from .diversity_ReRank import diversity_re_rank


# Chosen on validation data, see results/tuning.md.
ALPHA = 0.8
LAMBDA_DIV = 0.2


def min_max(values):
    """
    Rescale to 0-1 so that different scores can be added together.
    """

    values = np.asarray(values, dtype=np.float64)
    spread = values.max() - values.min()

    if spread <= 0:
        return np.zeros_like(values)

    return (values - values.min()) / spread


def top_items(scores, count):
    return sorted(
        scores,
        key=lambda item: item[1],
        reverse=True
    )[:count]


def hybrid_recommendations(
    profile,
    seen,
    collaborative_scores,
    indexes,
    top_k=10,
    alpha=ALPHA,
    lambda_div=LAMBDA_DIV
):
    """
    Recommend unread articles to one user.

    Args:
        profile (np.ndarray or None): User embedding.
        seen (set): News IDs the user has already read.
        collaborative_scores (dict): news_id -> collaborative score.
        indexes (list): ArticleIndex objects (historical, live).
        top_k (int): Number of recommendations.
        alpha (float): Weight of the collaborative score.
        lambda_div (float): Weight of diversity in the re-ranking.

    Returns:
        list: [(news_id, hybrid score), ...].
    """

    alpha = max(0.0, min(1.0, alpha))
    top_k = max(1, int(top_k))
    pool_size = top_k * 2

    # Only articles that can actually be displayed have an index entry.
    vectors = {}

    def add_candidates(news_ids):
        for news_id in news_ids:
            for index in indexes:
                if news_id in index:
                    vectors[news_id] = index.vector(news_id)
                    break

    has_profile = profile is not None and np.any(profile)

    if has_profile:
        unit_profile = profile / np.linalg.norm(profile)

        content = [
            item
            for index in indexes
            for item in index.search(profile, pool_size, seen)
        ]
        add_candidates(
            news_id
            for news_id, _ in top_items(content, pool_size)
        )

    # Many articles share the same collaborative score, so ties are
    # broken by content similarity.
    collaborative = []

    for news_id, score in collaborative_scores.items():
        if news_id in seen:
            continue

        for index in indexes:
            if news_id in index:
                similarity = (
                    float(index.vector(news_id) @ unit_profile)
                    if has_profile
                    else 0.0
                )
                collaborative.append((news_id, (score, similarity)))
                break

    add_candidates(
        news_id
        for news_id, _ in top_items(collaborative, pool_size)
    )

    if not vectors:
        return []

    # Every candidate gets both scores, whichever method proposed it.
    news_ids = list(vectors)

    collaborative_part = min_max([
        collaborative_scores.get(news_id, 0.0)
        for news_id in news_ids
    ])

    content_part = (
        min_max([
            vectors[news_id] @ unit_profile
            for news_id in news_ids
        ])
        if has_profile
        else np.zeros(len(news_ids))
    )

    combined = alpha * collaborative_part + (1 - alpha) * content_part

    ranked = top_items(
        [
            (news_id, float(score))
            for news_id, score in zip(news_ids, combined)
        ],
        pool_size
    )

    return diversity_re_rank(
        ranked,
        vectors,
        top_k=top_k,
        lambda_div=lambda_div
    )
