"""
Choose 10 articles out of everything that was shown on a day.

    python -m mind.catalogue

This is closer to the app than mind/run.py, which orders the short list
of articles that MSN had already picked for the user. It is also harder:
a click on an article can only happen if MSN showed it.

Settings are chosen on the validation day and reported on the test day.
"""

import numpy as np

from backend.collaborative import CollaborativeModel
from backend.content_based import normalize_rows
from evaluation.metrics import mean_and_margin

from .baselines import Popularity, mean_vector, readers
from .data import load_impressions, load_news, load_training_days
from .model import NeuralScorer, encode_all_users, load_model
from .run import load_original_vectors, write_report
from .train import EARLY_MODEL_PATH, MODEL_PATH


N_USERS = 5_000
TOP_K = 10
WEIGHTS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def user_targets(impressions, seed=0):
    """
    user -> set of articles clicked that day, for a sample of users with
    a history.
    """

    clicked = impressions.clicks == 1
    targets = {}

    for user, news in zip(
        impressions.users[impressions.groups[clicked]].tolist(),
        impressions.candidates[clicked].tolist()
    ):
        if len(impressions.histories[user]):
            targets.setdefault(user, set()).add(news)

    users = np.array(sorted(targets))
    chosen = np.random.default_rng(seed).permutation(users)[:N_USERS]

    return {int(user): targets[int(user)] for user in chosen}


def scale(scores):
    """0-1 per user."""
    low = scores.min(axis=1, keepdims=True)
    spread = scores.max(axis=1, keepdims=True) - low
    return (scores - low) / np.where(spread > 0, spread, 1)


class DayScores:
    """
    Scores of every user for every article shown that day.
    """

    def __init__(self, fit, impressions, news, vectors, neural_path):
        self.targets = user_targets(impressions)
        self.articles = np.unique(impressions.candidates)
        users = list(self.targets)
        self.histories = [impressions.histories[user] for user in users]

        n_news = len(news)
        model, vocabulary, length = load_model(neural_path)
        neural = NeuralScorer(
            model, vocabulary.encode_news(news), length
        )
        user_vectors = encode_all_users(
            model, neural.news, self.histories, length
        ).numpy()

        collaborative = CollaborativeModel(readers(fit))
        shared = np.zeros(
            (len(users), len(self.articles)), dtype=np.float32
        )

        for i, history in enumerate(self.histories):
            found = collaborative.scores(history.tolist())
            shared[i] = [
                found.get(article, 0.0)
                for article in self.articles.tolist()
            ]

        profiles = normalize_rows([
            mean_vector(vectors, history) for history in self.histories
        ])
        rate = Popularity(fit, n_news).rate[self.articles]

        self.scores = {
            "popularity": scale(np.tile(rate, (len(users), 1))),
            "content": scale(
                profiles @ normalize_rows(vectors[self.articles]).T
            ),
            "collaborative": scale(shared),
            "neural": scale(
                user_vectors @ neural.news.numpy()[self.articles].T
            )
        }

        # Articles already read are never recommended.
        self.read = np.array([
            np.isin(self.articles, history) for history in self.histories
        ])

    def evaluate(self, scores):
        scores = np.where(self.read, -np.inf, scores)
        top = np.argsort(-scores, axis=1, kind="stable")[:, :TOP_K]
        discounts = 1 / np.log2(np.arange(2, TOP_K + 2))
        recall, ndcg = [], []

        for row, target in zip(self.articles[top], self.targets.values()):
            hits = np.array([article in target for article in row])
            possible = min(len(target), TOP_K)
            recall.append(hits.sum() / possible)
            ndcg.append(
                (hits * discounts).sum() / discounts[:possible].sum()
            )

        recall_mean, recall_margin = mean_and_margin(recall)
        ndcg_mean, ndcg_margin = mean_and_margin(ndcg)

        return {
            "recall@10": recall_mean,
            "recall@10_margin": recall_margin,
            "ndcg@10": ndcg_mean,
            "ndcg@10_margin": ndcg_margin,
            "coverage": len(np.unique(top)) / len(self.articles)
        }

    def mix(self, weights):
        return sum(
            weight * self.scores[name]
            for name, weight in weights.items()
        )


def label(weights):
    return " + ".join(
        f"{weight:g} {name}" for name, weight in weights.items() if weight
    )


def blends():
    """
    The app's mix, with the original content score or the neural one.
    """

    for content in ("content", "neural"):
        for alpha in WEIGHTS:
            yield content, {
                "collaborative": alpha,
                content: round(1 - alpha, 1)
            }


def to_markdown(report):
    lines = [
        "# Choosing 10 articles from a whole day",
        "",
        "Weights were chosen on the validation day by NDCG@10. "
        "± is the 95% confidence interval."
    ]

    for split in ("validation", "test"):
        part = report[split]
        lines += [
            "",
            f"## {split.capitalize()} day: {part['users']:,} users, "
            f"{part['articles']:,} articles",
            "",
            "| Scores | Recall@10 | NDCG@10 | Coverage |",
            "|---|---|---|---|"
        ]

        for name, row in part["rows"].items():
            lines.append(
                f"| {name} "
                f"| {row['recall@10']:.4f} ± {row['recall@10_margin']:.4f} "
                f"| {row['ndcg@10']:.4f} ± {row['ndcg@10_margin']:.4f} "
                f"| {row['coverage']:.1%} |"
            )

    return "\n".join(lines) + "\n"


def main():
    days = load_training_days()
    news = load_news()
    vectors = load_original_vectors(news)

    day = DayScores(
        days.early, days.validation, news, vectors, EARLY_MODEL_PATH
    )
    rows = {"popularity": day.evaluate(day.scores["popularity"])}
    best = {}

    for content, weights in blends():
        result = day.evaluate(day.mix(weights))
        rows[label(weights)] = result

        if (
            content not in best
            or result["ndcg@10"] > best[content][0]
        ):
            best[content] = (result["ndcg@10"], weights)

    report = {
        "validation": {
            "users": len(day.targets),
            "articles": len(day.articles),
            "rows": rows
        },
        "chosen": {name: weights for name, (_, weights) in best.items()}
    }

    day = DayScores(
        days.full, load_impressions("test"), news, vectors, MODEL_PATH
    )
    report["test"] = {
        "users": len(day.targets),
        "articles": len(day.articles),
        "rows": {
            "popularity": day.evaluate(day.scores["popularity"]),
            **{
                label(weights): day.evaluate(day.mix(weights))
                for weights in (
                    {"content": 1.0},
                    {"collaborative": 1.0},
                    {"neural": 1.0},
                    {"collaborative": 0.8, "content": 0.2},
                    *report["chosen"].values()
                )
            }
        }
    }

    write_report("catalogue", report, to_markdown(report))


if __name__ == "__main__":
    main()
