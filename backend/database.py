import os
import json
import ast
import pickle

import pandas as pd
import numpy as np

from .hybrid import hybrid_recommendations
from .news_fetcher import fetch_live_news, get_live_news


# ============================================================
# BASE DIRECTORY
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


# ============================================================
# DATA PATHS
# ============================================================

BEHAVIOUR_DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "behaviour_data.csv"
)

NEWS_DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "news_data.csv"
)

NEWS_EMBEDDINGS_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed_data",
    "news_embeddings.pkl"
)

LIVE_NEWS_EMBEDDINGS_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed_data",
    "live_news_embeddings.pkl"
)

USER_PROFILES_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed_data",
    "user_profile.pkl"
)

NEWS_FREQUENCY_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed_data",
    "news_to_frequency.json"
)

SIMILAR_USERS_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed_data",
    "similar_users_faiss.pkl"
)

USERS_PATH = os.path.join(
    BASE_DIR,
    "data",
    "users.json"
)


# ============================================================
# LOAD DATA
# ============================================================

try:
    behaviour_data = pd.read_csv(
        BEHAVIOUR_DATA_PATH
    )
except Exception as e:
    print("Error loading behaviour data:", e)
    behaviour_data = pd.DataFrame()


try:
    news_data = pd.read_csv(
        NEWS_DATA_PATH
    )
except Exception as e:
    print("Error loading news data:", e)
    news_data = pd.DataFrame()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def parse_history(history):

    if isinstance(history, list):
        return history

    if history is None:
        return []

    if isinstance(history, float) and pd.isna(history):
        return []

    if isinstance(history, str):

        try:
            parsed = ast.literal_eval(history)

            if isinstance(parsed, list):
                return parsed

        except Exception:
            return []

    return []


def load_user_profiles():

    if not os.path.exists(
        USER_PROFILES_PATH
    ):
        return {}

    try:

        with open(
            USER_PROFILES_PATH,
            "rb"
        ) as f:

            return pickle.load(f)

    except Exception as e:

        print(
            "Error loading user profiles:",
            e
        )

        return {}


def save_user_profiles(
    user_profiles
):

    try:

        os.makedirs(
            os.path.dirname(
                USER_PROFILES_PATH
            ),
            exist_ok=True
        )

        with open(
            USER_PROFILES_PATH,
            "wb"
        ) as f:

            pickle.dump(
                user_profiles,
                f
            )

        return True

    except Exception as e:

        print(
            "Error saving user profiles:",
            e
        )

        return False


# ============================================================
# TRENDING NEWS
# ============================================================

def get_trending_news(
    limit=10
):

    try:

        live_news = get_live_news()

        if live_news.empty:

            live_news = fetch_live_news(
                max_per_category=5
            )

    except Exception as e:

        print(
            "Error getting live news:",
            e
        )

        return []

    if live_news.empty:
        return []

    if "Title" not in live_news.columns:
        return []

    live_news = live_news[
        live_news["Title"].notna()
    ]

    live_news = live_news[
        live_news["Title"]
        .astype(str)
        .str.strip()
        != ""
    ]

    return live_news.head(
        limit
    ).to_dict(
        orient="records"
    )


# ============================================================
# RECOMMENDED NEWS
# ============================================================

def get_recommended_news(
    user_id,
    top_k=10
):

    global behaviour_data
    global news_data

    if not user_id:

        return get_trending_news(
            top_k
        )

    user_id = str(
        user_id
    )

    user_profiles = (
        load_user_profiles()
    )

    if user_id not in user_profiles:

        return get_trending_news(
            top_k
        )

    if behaviour_data.empty:

        return get_trending_news(
            top_k
        )

    filtered_behavior = (
        behaviour_data[
            behaviour_data["user_id"]
            .astype(str)
            == user_id
        ]
    )

    if filtered_behavior.empty:

        return get_trending_news(
            top_k
        )

    # ========================================================
    # HYBRID RECOMMENDATION
    # ========================================================

    try:

        recommendations = (
            hybrid_recommendations(

                behaviour_data,

                filtered_behavior,

                user_profiles,

                NEWS_EMBEDDINGS_PATH,

                LIVE_NEWS_EMBEDDINGS_PATH,

                SIMILAR_USERS_PATH,

                top_k=top_k,

                alpha=0.5
            )
        )

    except Exception as e:

        print(
            "Recommendation error:",
            e
        )

        return get_trending_news(
            top_k
        )

    user_recommendations = (
        recommendations.get(
            user_id,
            []
        )
    )

    if not user_recommendations:

        return get_trending_news(
            top_k
        )

    # ========================================================
    # LOAD LIVE NEWS
    # ========================================================

    try:

        live_news = get_live_news()

        if live_news.empty:

            live_news = fetch_live_news(
                max_per_category=5
            )

    except Exception:

        live_news = pd.DataFrame()

    # ========================================================
    # HISTORICAL LOOKUP
    # ========================================================

    historical_lookup = {}

    if not news_data.empty:

        for _, row in news_data.iterrows():

            news_id = str(
                row.get(
                    "News_ID",
                    ""
                )
            )

            if news_id:

                historical_lookup[
                    news_id
                ] = row.to_dict()

    # ========================================================
    # LIVE LOOKUP
    # ========================================================

    live_lookup = {}

    if not live_news.empty:

        for _, row in live_news.iterrows():

            news_id = str(
                row.get(
                    "News_ID",
                    ""
                )
            )

            if news_id:

                live_lookup[
                    news_id
                ] = row.to_dict()

    # ========================================================
    # CONVERT RECOMMENDATIONS
    # ========================================================

    recommended_news = []

    for recommendation in user_recommendations:

        # ----------------------------------------------------
        # Tuple / List
        # ----------------------------------------------------

        if isinstance(
            recommendation,
            (list, tuple)
        ):

            if len(recommendation) >= 2:

                news_id = str(
                    recommendation[0]
                )

                try:

                    score = float(
                        recommendation[1]
                    )

                except Exception:

                    score = 0.0

            elif len(recommendation) == 1:

                news_id = str(
                    recommendation[0]
                )

                score = 0.0

            else:

                continue

        # ----------------------------------------------------
        # Dictionary
        # ----------------------------------------------------

        elif isinstance(
            recommendation,
            dict
        ):

            news_id = str(
                recommendation.get(
                    "News_ID",
                    recommendation.get(
                        "news_id",
                        ""
                    )
                )
            )

            try:

                score = float(
                    recommendation.get(
                        "score",
                        recommendation.get(
                            "Score",
                            0.0
                        )
                    )
                )

            except Exception:

                score = 0.0

        # ----------------------------------------------------
        # Plain ID
        # ----------------------------------------------------

        else:

            news_id = str(
                recommendation
            )

            score = 0.0

        if not news_id:
            continue

        # ====================================================
        # LIVE NEWS
        # ====================================================

        if news_id in live_lookup:

            article = dict(
                live_lookup[
                    news_id
                ]
            )

            article[
                "Recommendation_Score"
            ] = score

            article[
                "Is_Live"
            ] = True

            recommended_news.append(
                article
            )

        # ====================================================
        # HISTORICAL NEWS
        # ====================================================

        elif news_id in historical_lookup:

            article = dict(
                historical_lookup[
                    news_id
                ]
            )

            article[
                "Recommendation_Score"
            ] = score

            article[
                "Is_Live"
            ] = False

            recommended_news.append(
                article
            )

        if len(
            recommended_news
        ) >= top_k:

            break

    # ========================================================
    # FALLBACK
    # ========================================================

    if not recommended_news:

        return get_trending_news(
            top_k
        )

    return recommended_news[
        :top_k
    ]


# ============================================================
# GET NEWS BY ID
# ============================================================

def get_news_by_id(
    news_id
):

    if not news_id:
        return None

    news_id = str(
        news_id
    )

    # ========================================================
    # LIVE NEWS
    # ========================================================

    try:

        live_news = get_live_news()

        if live_news.empty:

            live_news = fetch_live_news(
                max_per_category=5
            )

    except Exception:

        live_news = pd.DataFrame()

    if not live_news.empty:

        matches = live_news[
            live_news["News_ID"]
            .astype(str)
            == news_id
        ]

        if not matches.empty:

            article = matches.iloc[
                0
            ].to_dict()

            article[
                "Is_Live"
            ] = True

            return article

    # ========================================================
    # HISTORICAL NEWS
    # ========================================================

    if not news_data.empty:

        matches = news_data[
            news_data["News_ID"]
            .astype(str)
            == news_id
        ]

        if not matches.empty:

            article = matches.iloc[
                0
            ].to_dict()

            article[
                "Is_Live"
            ] = False

            return article

    return None


# ============================================================
# TRACK NEWS CLICK
# ============================================================

def track_news_click(
    user_id,
    news_id
):

    global behaviour_data

    if not user_id or not news_id:
        return False

    user_id = str(
        user_id
    )

    news_id = str(
        news_id
    )

    if behaviour_data.empty:
        return False

    user_rows = behaviour_data[
        behaviour_data["user_id"]
        .astype(str)
        == user_id
    ]

    if user_rows.empty:
        return False

    index = user_rows.index[0]

    history = parse_history(
        behaviour_data.loc[
            index,
            "Train_History"
        ]
    )

    if news_id not in history:

        history.append(
            news_id
        )

    behaviour_data.at[
        index,
        "Train_History"
    ] = str(
        history
    )

    behaviour_data.at[
        index,
        "News_ID"
    ] = news_id

    # ========================================================
    # SAVE BEHAVIOUR
    # ========================================================

    try:

        behaviour_data.to_csv(
            BEHAVIOUR_DATA_PATH,
            index=False
        )

    except Exception as e:

        print(
            "Error saving behaviour data:",
            e
        )

    # ========================================================
    # NEWS FREQUENCY
    # ========================================================

    frequency = {}

    if os.path.exists(
        NEWS_FREQUENCY_PATH
    ):

        try:

            with open(
                NEWS_FREQUENCY_PATH,
                "r",
                encoding="utf-8"
            ) as f:

                frequency = json.load(
                    f
                )

        except Exception:

            frequency = {}

    frequency[news_id] = (
        int(
            frequency.get(
                news_id,
                0
            )
        )
        + 1
    )

    try:

        os.makedirs(
            os.path.dirname(
                NEWS_FREQUENCY_PATH
            ),
            exist_ok=True
        )

        with open(
            NEWS_FREQUENCY_PATH,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                frequency,
                f,
                indent=2
            )

    except Exception as e:

        print(
            "Error saving news frequency:",
            e
        )

    # ========================================================
    # UPDATE USER PROFILE
    # ========================================================

    try:

        user_profiles = (
            load_user_profiles()
        )

        # ----------------------------------------------------
        # Historical embeddings
        # ----------------------------------------------------

        historical_embeddings = {}

        if os.path.exists(
            NEWS_EMBEDDINGS_PATH
        ):

            with open(
                NEWS_EMBEDDINGS_PATH,
                "rb"
            ) as f:

                historical_data = (
                    pickle.load(f)
                )

            historical_embeddings = dict(
                zip(
                    historical_data[
                        "news_ids"
                    ],
                    historical_data[
                        "embeddings"
                    ]
                )
            )

        # ----------------------------------------------------
        # Live embeddings
        # ----------------------------------------------------

        live_embeddings = {}

        if os.path.exists(
            LIVE_NEWS_EMBEDDINGS_PATH
        ):

            with open(
                LIVE_NEWS_EMBEDDINGS_PATH,
                "rb"
            ) as f:

                live_embeddings = (
                    pickle.load(f)
                )

        # ----------------------------------------------------
        # Find clicked article
        # ----------------------------------------------------

        clicked_embedding = None

        if news_id in historical_embeddings:

            clicked_embedding = np.asarray(
                historical_embeddings[
                    news_id
                ],
                dtype=np.float32
            )

        elif news_id in live_embeddings:

            clicked_embedding = np.asarray(
                live_embeddings[
                    news_id
                ],
                dtype=np.float32
            )

        # ----------------------------------------------------
        # Update profile
        # ----------------------------------------------------

        if clicked_embedding is not None:

            if user_id in user_profiles:

                old_profile = np.asarray(
                    user_profiles[
                        user_id
                    ],
                    dtype=np.float32
                )

                if (
                    old_profile.shape
                    == clicked_embedding.shape
                ):

                    user_profiles[
                        user_id
                    ] = (
                        0.8 * old_profile
                        + 0.2 * clicked_embedding
                    )

            else:

                user_profiles[
                    user_id
                ] = clicked_embedding

            save_user_profiles(
                user_profiles
            )

    except Exception as e:

        print(
            "Error updating user profile:",
            e
        )

    return True


# ============================================================
# USER AUTHENTICATION
# ============================================================

def load_users():

    if not os.path.exists(
        USERS_PATH
    ):
        return {}

    try:

        with open(
            USERS_PATH,
            "r",
            encoding="utf-8"
        ) as f:

            return json.load(f)

    except Exception as e:

        print(
            "Error loading users:",
            e
        )

        return {}


def save_users(
    users
):

    try:

        os.makedirs(
            os.path.dirname(
                USERS_PATH
            ),
            exist_ok=True
        )

        with open(
            USERS_PATH,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                users,
                f,
                indent=4
            )

        return True

    except Exception as e:

        print(
            "Error saving users:",
            e
        )

        return False


def authenticate_user(
    username,
    password
):
    """
    users.json format:

        {
            "Abhinav": "abhinav",
            "Happy": "happy"
        }

    Returns the username on successful login.
    Returns None on failure.
    """

    users = load_users()

    if username not in users:

        return None

    stored_password = users[
        username
    ]

    if str(
        stored_password
    ) == str(
        password
    ):

        return username

    return None


def register_user(
    username,
    password
):
    """
    Register a new user.
    """

    users = load_users()

    if username in users:

        return False

    users[
        username
    ] = str(
        password
    )

    return save_users(
        users
    )