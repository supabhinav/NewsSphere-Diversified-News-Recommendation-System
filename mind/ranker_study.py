"""
Does the ranker learn how to combine models, or does it memorize which
articles were popular that day?

    python -m mind.ranker_study

The ranker is trained on half of the articles and tested, for other
users, on the same half and on the other half. Repeated for several
random halves.
"""

import numpy as np

from .data import Impressions, load_news, load_training_days
from .metrics import impression_metrics
from .ranker import train_ranker
from .run import Models, load_original_vectors, write_report
from .train import EARLY_MODEL_PATH


SEEDS = (0, 1, 2)
TREES = (50, 200)


def keep_articles(impressions, features, articles):
    """
    Remove the other articles, and then the impressions that no longer
    have both clicked and unclicked articles.
    """

    rows = articles[impressions.candidates]
    groups = impressions.groups
    n = len(impressions)
    sizes = np.bincount(groups[rows], minlength=n)
    clicked = np.bincount(
        groups[rows], impressions.clicks[rows], minlength=n
    )
    usable = (clicked > 0) & (clicked < sizes)
    rows &= usable[groups]

    return Impressions(
        impressions.candidates[rows],
        impressions.clicks[rows],
        np.append(0, np.cumsum(sizes[usable])),
        impressions.users[usable],
        impressions.histories
    ), features[rows]


def to_markdown(rows):
    lines = [
        "# Does the ranker memorize articles?",
        "",
        "AUC on the validation day, for users that the ranker was not "
        "trained on. The ranker was trained on half of the articles.",
        "",
        "| Model | Same articles | Other articles |",
        "|---|---|---|"
    ]

    for name, (same, other) in rows.items():
        lines.append(f"| {name} | {same:.4f} | {other:.4f} |")

    return "\n".join(lines) + "\n"


def main():
    days = load_training_days()
    news = load_news()
    builder = Models(
        days.early, news, load_original_vectors(news), EARLY_MODEL_PATH
    ).builder
    blend = builder.build(days.blend)
    validation = builder.build(days.validation)
    results = {}

    for seed in SEEDS:
        half = np.random.default_rng(seed).random(len(news)) < 0.5
        training, training_features = keep_articles(
            days.blend, blend, half
        )
        tests = [
            keep_articles(days.validation, validation, articles)
            for articles in (half, ~half)
        ]

        def record(name, score):
            results.setdefault(name, []).append([
                impression_metrics(part, score(features))["auc"].mean()
                for part, features in tests
            ])

        record("neural model alone", lambda features: features[:, 0])

        for limited in (False, True):
            for n_trees in TREES:
                booster = train_ranker(
                    training_features, training, limited, n_trees
                )
                kind = "limited" if limited else "free"
                record(
                    f"{kind} ranker, {n_trees} trees", booster.predict
                )

    rows = {
        name: np.mean(values, axis=0).tolist()
        for name, values in results.items()
    }
    write_report("ranker_study", rows, to_markdown(rows))


if __name__ == "__main__":
    main()
