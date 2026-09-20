import pickle
import numpy as np
from tqdm import tqdm

from .content_based import (
    content_based_recommendations,
    load_combined_embeddings
)
from .collaborative import collaborative_recommendations
from .diversity_ReRank import diversity_re_rank


def create_user_profiles(
    filtered_behaviour_data,
    news_embeddings_path
):
    with open(news_embeddings_path, "rb") as f:
        embedding_data = pickle.load(f)

    news_id_to_embedding = dict(
        zip(
            embedding_data["news_ids"],
            embedding_data["embeddings"]
        )
    )

    embeddings = np.asarray(
        embedding_data["embeddings"],
        dtype=np.float32
    )

    if len(embeddings) == 0:
        return {}

    embedding_dimension = embeddings.shape[1]
    user_profiles = {}

    for _, row in tqdm(
        filtered_behaviour_data.iterrows(),
        total=filtered_behaviour_data.shape[0],
        desc="Creating User Profiles"
    ):
        user_id = row["user_id"]
        news_history = row["Train_History"]

        if isinstance(news_history, str):
            try:
                news_history = eval(news_history)
            except Exception:
                news_history = []

        if not isinstance(news_history, list):
            news_history = []

        history_embeddings = [
            news_id_to_embedding[news_id]
            for news_id in news_history
            if news_id in news_id_to_embedding
        ]

        if history_embeddings:
            user_profiles[user_id] = np.mean(
                np.asarray(
                    history_embeddings,
                    dtype=np.float32
                ),
                axis=0
            )
        else:
            user_profiles[user_id] = np.zeros(
                embedding_dimension,
                dtype=np.float32
            )

    return user_profiles


def hybrid_recommendations(
    behavior_data,
    filtered_data,
    user_profiles,
    news_embeddings_path,
    live_embeddings_path,
    similar_users_path,
    top_k=10,
    alpha=0.5
):
    alpha = max(
        0.0,
        min(1.0, alpha)
    )

    top_k = max(
        1,
        int(top_k)
    )

    # ----------------------------------------
    # Load similar users
    # ----------------------------------------

    with open(
        similar_users_path,
        "rb"
    ) as f:
        similar_users = pickle.load(f)

    selected_user = {
        user_id: similar_users[user_id]
        for user_id in filtered_data["user_id"]
        if user_id in similar_users
    }

    selected_user_profile = {
        user_id: user_profiles[user_id]
        for user_id in filtered_data["user_id"]
        if user_id in user_profiles
    }

    # ----------------------------------------
    # Collaborative filtering
    #
    # This remains based on historical
    # user behaviour.
    # ----------------------------------------

    cf_recs = collaborative_recommendations(
        selected_user,
        behavior_data,
        news_embeddings_path,
        user_profiles,
        top_k=max(
            20,
            top_k * 2
        )
    )

    # ----------------------------------------
    # Content-based filtering
    #
    # This now uses BOTH historical
    # and live news embeddings.
    # ----------------------------------------

    cb_recs = content_based_recommendations(
        news_embeddings_path,
        live_embeddings_path,
        selected_user_profile,
        top_k=top_k * 2
    )

    # ----------------------------------------
    # Combine CF + CB
    # ----------------------------------------

    hybrid_recs = {}

    for user_id in selected_user_profile.keys():

        combined_scores = {}

        # Collaborative score
        for news_id, score in cf_recs.get(
            user_id,
            []
        ):
            combined_scores[news_id] = (
                alpha * float(score)
            )

        # Content-based score
        for news_id, score in cb_recs.get(
            user_id,
            []
        ):
            combined_scores[news_id] = (
                combined_scores.get(
                    news_id,
                    0.0
                )
                + (
                    (1 - alpha)
                    * float(score)
                )
            )

        sorted_recommendations = sorted(
            combined_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        hybrid_recs[user_id] = (
            sorted_recommendations[
                :top_k * 2
            ]
        )

    # ----------------------------------------
    # Load combined embeddings for diversity
    # ----------------------------------------

    (
        combined_news_ids,
        combined_news_embeddings
    ) = load_combined_embeddings(
        news_embeddings_path,
        live_embeddings_path
    )

    combined_embeddings = dict(
        zip(
            combined_news_ids,
            combined_news_embeddings
        )
    )

    # ----------------------------------------
    # Diversity re-ranking
    # ----------------------------------------

    hybrid_recs = diversity_re_rank(
        hybrid_recs,
        combined_embeddings,
        top_k=top_k,
        lambda_div=0.5
    )

    return hybrid_recs