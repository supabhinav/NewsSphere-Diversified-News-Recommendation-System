"""
What should a new user see before they have read anything?

    python -m mind.cold_start

A new account picks a few topics when it signs up. To test that without
real sign-ups, each test user's history is hidden and only the three
categories they read most are kept, as the topics they would have
picked. Four ways to rank with only those topics are compared:

    popularity        click-through rate, the same for everyone
    topic_popularity  popularity, raised for articles in the topics
    neural_seeded     the neural model, given the most popular articles
                      of each topic as a stand-in history
    neural_k          the neural model with the user's k most recent
                      real clicks, to show how fast it warms up

The topic weight is chosen on the validation day; the test day is used
for the report.
"""

import numpy as np

from evaluation.metrics import mean_and_margin

from .baselines import Popularity
from .data import Impressions, load_impressions, load_news, load_training_days
from .metrics import impression_metrics
from .model import NeuralScorer, load_model
from .run import write_report
from .train import EARLY_MODEL_PATH, MODEL_PATH


N_TOPICS = 3
SEED_PER_TOPIC = 3
TOPIC_WEIGHTS = (0.25, 0.5, 1.0, 2.0, 4.0)
WARM_UP = (1, 3, 5, 10)


def user_topics(histories, categories, n_topics=N_TOPICS):
    """
    The categories each user read most, as a list of sets.
    """

    topics = []

    for history in histories:
        names, counts = np.unique(categories[history], return_counts=True)
        topics.append(set(names[np.argsort(-counts, kind="stable")][:n_topics]))

    return topics


def with_histories(impressions, histories):
    return Impressions(
        impressions.candidates,
        impressions.clicks,
        impressions.offsets,
        impressions.users,
        histories
    )


def topic_popularity(popularity, categories, topics, impressions, weight):
    """
    log(click-through rate), plus `weight` for articles in the topics.
    """

    users = impressions.users[impressions.groups]
    in_topics = np.fromiter(
        (
            categories[candidate] in topics[user]
            for candidate, user in zip(impressions.candidates, users)
        ),
        dtype=bool,
        count=len(users)
    )

    return np.log(popularity.score(impressions)) + weight * in_topics


def seed_histories(popularity, categories, topics, per_topic=SEED_PER_TOPIC):
    """
    For every set of topics, the most popular articles of each topic,
    taken in turn so that no topic comes last every time.
    """

    order = np.argsort(-popularity.rate, kind="stable")
    best = {
        topic: order[categories[order] == topic][:per_topic]
        for topic in set(categories)
    }
    cache = {}
    histories = []

    for chosen in topics:
        key = tuple(sorted(chosen))

        if key not in cache:
            columns = [best[topic] for topic in key]
            cache[key] = np.array(
                [
                    column[i]
                    for i in range(per_topic)
                    for column in columns
                    if i < len(column)
                ],
                dtype=np.int64
            )

        histories.append(cache[key])

    return histories


def auc(impressions, scores):
    values = impression_metrics(impressions, scores)["auc"]
    return values[np.isfinite(values)]


def evaluate(fit, impressions, neural, categories, weight=None):
    """
    Returns (method -> AUC values, chosen topic weight).
    """

    # Users who had read nothing have no topics to pick from.
    known = np.array([len(h) > 0 for h in impressions.histories])
    impressions = impressions.select(known[impressions.users])
    topics = user_topics(impressions.histories, categories)
    popularity = Popularity(fit, len(categories))

    weights = TOPIC_WEIGHTS if weight is None else (weight,)
    by_weight = {
        w: auc(
            impressions,
            topic_popularity(popularity, categories, topics, impressions, w)
        )
        for w in weights
    }
    weight = max(by_weight, key=lambda w: by_weight[w].mean())

    results = {
        "popularity": auc(impressions, popularity.score(impressions)),
        "topic_popularity": by_weight[weight],
        "neural_seeded": auc(
            impressions,
            neural.score(with_histories(
                impressions,
                seed_histories(popularity, categories, topics)
            ))
        )
    }

    for k in WARM_UP:
        results[f"neural_{k}"] = auc(
            impressions,
            neural.score(with_histories(
                impressions, [h[-k:] for h in impressions.histories]
            ))
        )

    results["neural_all"] = auc(impressions, neural.score(impressions))

    return results, weight


def neural_scorer(path, news):
    model, vocabulary, length = load_model(path)
    return NeuralScorer(model, vocabulary.encode_news(news), length)


def report(results, weight):
    rows = {}

    for name, values in results.items():
        mean, margin = mean_and_margin(values)
        rows[name] = {"auc": mean, "margin": margin, "impressions": len(values)}

    lines = [
        "# Cold start",
        "",
        "Each test user's history is hidden except for their three most "
        "read categories, which stand in for the topics a new user picks "
        "at sign-up. `neural_k` uses the k most recent real clicks.",
        "",
        f"Topic weight chosen on the validation day: {weight}.",
        "",
        "| Method | AUC | Impressions |",
        "|---|---|---|",
    ]
    lines += [
        f"| {name} | {row['auc']:.4f} ± {row['margin']:.4f} | "
        f"{row['impressions']:,} |"
        for name, row in rows.items()
    ]

    return {"topic_weight": weight, "methods": rows}, "\n".join(lines) + "\n"


def main():
    news = load_news()
    categories = news["cat"].to_numpy()
    days = load_training_days()

    _, weight = evaluate(
        days.early, days.validation,
        neural_scorer(EARLY_MODEL_PATH, news), categories
    )
    results, _ = evaluate(
        days.full, load_impressions("test"),
        neural_scorer(MODEL_PATH, news), categories, weight
    )

    data, markdown = report(results, weight)
    write_report("cold_start", data, markdown)


if __name__ == "__main__":
    main()
