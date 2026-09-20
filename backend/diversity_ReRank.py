import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def diversity_re_rank(
    hybrid_recs,
    news_embeddings,
    top_k=10,
    lambda_div=0.5
):
    """
    Re-rank hybrid recommendations to improve diversity.

    Args:
        hybrid_recs (dict):
            Hybrid recommendations in the form:
            {
                user_id: [(news_id, relevance_score), ...]
            }

        news_embeddings (dict):
            News embeddings in the form:
            {
                news_id: embedding
            }

        top_k (int):
            Number of recommendations to retain.

        lambda_div (float):
            Weight assigned to diversity.
            0 = relevance only
            1 = diversity only

    Returns:
        dict:
            Re-ranked recommendations:
            {
                user_id: [news_id, ...]
            }
    """

    # Validate diversity weight
    lambda_div = max(
        0.0,
        min(1.0, lambda_div)
    )

    re_ranked_recs = {}

    # Process each user
    for user_id, recommendations in hybrid_recs.items():

        if not recommendations:
            re_ranked_recs[user_id] = []
            continue

        selected_news = []

        # Keep candidates as (news_id, relevance_score)
        candidates = [
            (news_id, score)
            for news_id, score in recommendations
        ]

        # Don't request more items than available
        target_k = min(
            top_k,
            len(candidates)
        )

        # --------------------------------------------------
        # Iterative MMR-style re-ranking
        # --------------------------------------------------

        while len(selected_news) < target_k and candidates:

            candidate_scores = []

            for news_id, relevance_score in candidates:

                # First article has maximum diversity
                if not selected_news:

                    diversity_score = 1.0

                else:

                    similarities = []

                    # Compare candidate with selected articles
                    if news_id in news_embeddings:

                        candidate_embedding = np.asarray(
                            news_embeddings[news_id]
                        ).reshape(1, -1)

                        for selected_id in selected_news:

                            if selected_id not in news_embeddings:
                                continue

                            selected_embedding = np.asarray(
                                news_embeddings[selected_id]
                            ).reshape(1, -1)

                            similarity = cosine_similarity(
                                candidate_embedding,
                                selected_embedding
                            )[0, 0]

                            similarities.append(
                                similarity
                            )

                    # High similarity means low diversity
                    if similarities:
                        diversity_score = (
                            1.0 - max(similarities)
                        )
                    else:
                        diversity_score = 1.0

                # --------------------------------------------------
                # Combine relevance and diversity
                # --------------------------------------------------

                combined_score = (
                    (1 - lambda_div) * relevance_score
                    + lambda_div * diversity_score
                )

                candidate_scores.append(
                    (
                        news_id,
                        combined_score
                    )
                )

            # --------------------------------------------------
            # Select candidate with highest combined score
            # --------------------------------------------------

            best_news_id, _ = max(
                candidate_scores,
                key=lambda x: x[1]
            )

            selected_news.append(
                best_news_id
            )

            # Remove selected news from candidates
            candidates = [
                (news_id, score)
                for news_id, score in candidates
                if news_id != best_news_id
            ]

        # Store final recommendations
        re_ranked_recs[user_id] = selected_news

    return re_ranked_recs