import pickle
import faiss
import numpy as np
from tqdm import tqdm


def load_combined_embeddings(
    historical_embeddings_path,
    live_embeddings_path
):
    """
    Load historical and live news embeddings
    into one combined embedding pool.
    """

    # Historical embeddings
    with open(historical_embeddings_path, "rb") as f:
        historical_data = pickle.load(f)

    historical_ids = historical_data["news_ids"]

    historical_embeddings = np.asarray(
        historical_data["embeddings"],
        dtype=np.float32
    )

    # Live embeddings
    try:
        with open(live_embeddings_path, "rb") as f:
            live_data = pickle.load(f)
    except FileNotFoundError:
        live_data = {}

    live_ids = list(live_data.keys())

    if live_ids:
        live_embeddings = np.asarray(
            [
                live_data[news_id]
                for news_id in live_ids
            ],
            dtype=np.float32
        )
    else:
        live_embeddings = np.empty(
            (0, historical_embeddings.shape[1]),
            dtype=np.float32
        )

    # Combine both
    combined_ids = (
        list(historical_ids)
        + live_ids
    )

    combined_embeddings = np.vstack(
        [
            historical_embeddings,
            live_embeddings
        ]
    )

    return (
        combined_ids,
        combined_embeddings
    )


def content_based_recommendations(
    historical_embeddings_path,
    live_embeddings_path,
    user_profiles,
    top_k=30
):
    """
    Generate content-based recommendations
    using both historical and live news.
    """

    (
        news_ids,
        news_embeddings
    ) = load_combined_embeddings(
        historical_embeddings_path,
        live_embeddings_path
    )

    if len(news_ids) == 0:
        return {}

    if news_embeddings.ndim != 2:
        raise ValueError(
            "News embeddings must be a 2-dimensional array."
        )

    if len(news_ids) != len(news_embeddings):
        raise ValueError(
            "Number of news IDs does not match "
            "number of news embeddings."
        )

    top_k = min(
        top_k,
        len(news_embeddings)
    )

    embedding_dimension = (
        news_embeddings.shape[1]
    )

    index = faiss.IndexFlatL2(
        embedding_dimension
    )

    index.add(
        news_embeddings
    )

    recommendations = {}

    for user_id, user_embedding in tqdm(
        user_profiles.items(),
        desc="Content-Based Filtering"
    ):

        user_embedding = np.asarray(
            user_embedding,
            dtype=np.float32
        ).reshape(1, -1)

        if (
            user_embedding.shape[1]
            != embedding_dimension
        ):
            continue

        distances, similar_indices = (
            index.search(
                user_embedding,
                top_k
            )
        )

        similarity_scores = (
            1.0 / (1.0 + distances[0])
        )

        user_recommendations = []

        for idx, score in zip(
            similar_indices[0],
            similarity_scores
        ):

            if (
                idx < 0
                or idx >= len(news_ids)
            ):
                continue

            user_recommendations.append(
                (
                    news_ids[idx],
                    float(score)
                )
            )

        recommendations[user_id] = (
            user_recommendations
        )

    return recommendations