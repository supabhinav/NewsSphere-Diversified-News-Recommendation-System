"""
Compare all models on MIND-small.

    python -m mind.run --split validation
    python -m mind.run --split test

Needs data/mind (mind/prepare.py) and the neural model (mind/train.py).
"""

import argparse
import json
import os
import pickle
import time

import numpy as np

from backend.database import BASE_DIR, NEWS_EMBEDDINGS_PATH
from evaluation.metrics import mean_and_margin
from evaluation.models import ALS

from .baselines import (
    AppHybrid,
    Content,
    ItemFactors,
    Popularity,
    Random,
    readers
)
from .data import load_impressions, load_news, load_training_days
from .metrics import impression_metrics
from .model import NeuralScorer, load_model
from .ranker import FEATURES, FeatureBuilder, Ranker, train_ranker
from .train import EARLY_MODEL_PATH, MODEL_PATH


RESULTS_DIR = os.path.join(BASE_DIR, "results", "mind")
RANKER_PATH = os.path.join(BASE_DIR, "models", "ranker.txt")

METRICS = [
    ("auc", "AUC"),
    ("mrr", "MRR"),
    ("ndcg@5", "NDCG@5"),
    ("ndcg@10", "NDCG@10")
]
REFERENCE = "ranker"

VALIDATION_NOTE = [
    "",
    "The ranker was trained on other users of this same day, so its "
    "result here is too good. See ranker_study.md for a fair check and "
    "test.md for the final result."
]


def load_original_vectors(news):
    """
    The 300-dimensional article embeddings the app started with.
    """

    with open(NEWS_EMBEDDINGS_PATH, "rb") as f:
        data = pickle.load(f)

    rows = {str(i): row for row, i in enumerate(data["news_ids"])}
    vectors = np.asarray(data["embeddings"], dtype=np.float32)

    return vectors[[rows[i] for i in news["news_id"]]]


class Models:
    """
    Every model, with the base models fitted on `fit` only.
    """

    def __init__(self, fit, news, vectors, neural_path, neural=None):
        """
        Args:
            neural: A scorer to use instead of the model at neural_path.
        """

        self.fit = fit
        self.news = news
        self.vectors = vectors

        read = readers(fit)

        if neural is None:
            model, vocabulary, history = load_model(neural_path)
            neural = NeuralScorer(model, vocabulary.encode_news(news), history)

        self.neural = neural
        factors = ItemFactors(ALS(None, read), len(news))
        self.builder = FeatureBuilder(
            fit, news, self.neural, factors, vectors
        )
        self.scorers = {
            "random": Random(),
            "popularity": Popularity(fit, len(news)),
            "content": Content(vectors),
            "als": factors,
            "hybrid": AppHybrid(read, vectors),
            "neural": self.neural
        }


def load_models(split):
    """
    The ranker is always trained on the last training day, on top of
    base models that have not seen that day. For the test day the base
    models are then fitted again on the whole training period.

    Returns:
        (models, booster, impressions to evaluate).
    """

    days = load_training_days()
    news = load_news()
    vectors = load_original_vectors(news)

    models = Models(days.early, news, vectors, EARLY_MODEL_PATH)
    booster = train_ranker(
        models.builder.build(days.blend), days.blend
    )
    impressions = days.validation

    if split == "test":
        models = Models(days.full, news, vectors, MODEL_PATH)
        impressions = load_impressions("test")

    models.scorers["ranker"] = Ranker(models.builder, booster)

    return models, booster, impressions


def new_article_clicks(impressions, fit, n_news):
    """
    Mask of impressions in which every clicked article is new.
    """

    shown = np.bincount(fit.candidates, minlength=n_news)
    clicked = impressions.clicks == 1
    old_clicks = np.bincount(
        impressions.groups[clicked],
        shown[impressions.candidates[clicked]] > 0,
        minlength=len(impressions)
    )

    return old_clicks == 0


def to_markdown(report):
    lines = [
        f"# MIND-small: {report['split']} split",
        "",
        f"{report['impressions']:,} impressions. ± is the 95% "
        "confidence interval.",
        *(VALIDATION_NOTE if report["split"] == "validation" else []),
        "",
        "| Model | AUC | MRR | NDCG@5 | NDCG@10 "
        "| AUC, only new articles clicked |",
        "|---|---|---|---|---|---|"
    ]

    for name, values in report["models"].items():
        cells = [
            f"{values[key]['mean']:.4f}"
            + (
                f" ± {values[key]['margin']:.4f}"
                if key in ("auc", "ndcg@10") else ""
            )
            for key, _ in METRICS
        ]
        lines.append(
            f"| {name} | " + " | ".join(cells)
            + f" | {values['auc_new']['mean']:.4f} |"
        )

    lines += [
        "",
        f"## AUC compared with {REFERENCE}",
        "",
        "| Model | Difference |",
        "|---|---|"
    ]

    for name, values in report["models"].items():
        if name != REFERENCE:
            difference = values["auc"]["difference"]
            margin = values["auc"]["difference_margin"]
            lines.append(f"| {name} | {difference:+.4f} ± {margin:.4f} |")

    lines += [
        "",
        "## What the ranker relies on",
        "",
        "| Feature | Share of total gain |",
        "|---|---|"
    ]

    for name, share in sorted(
        report["ranker_features"].items(), key=lambda item: -item[1]
    ):
        lines.append(f"| {name} | {share:.1%} |")

    return "\n".join(lines) + "\n"


def summary(values):
    mean, margin = mean_and_margin(values)
    return {"mean": mean, "margin": margin}


def compare(models, booster, impressions, split):
    results = {}

    for name, scorer in models.scorers.items():
        start = time.time()
        results[name] = impression_metrics(
            impressions, scorer.score(impressions)
        )
        print(
            f"{name}: AUC {results[name]['auc'].mean():.4f}, "
            f"NDCG@10 {results[name]['ndcg@10'].mean():.4f}, "
            f"{time.time() - start:.0f} s",
            flush=True
        )

    # Every impression in MIND has a clicked and an unclicked article,
    # so no impression is left out of the metrics.
    new = new_article_clicks(impressions, models.fit, len(models.news))
    assert len(new) == len(results["random"]["auc"])

    gain = booster.feature_importance("gain")
    report = {
        "split": split,
        "impressions": len(impressions),
        "ranker_features": dict(
            zip(FEATURES, (gain / gain.sum()).tolist())
        ),
        "models": {}
    }

    for name, values in results.items():
        report["models"][name] = {
            key: summary(values[key]) for key, _ in METRICS
        }
        report["models"][name]["auc_new"] = summary(values["auc"][new])

        if name != REFERENCE:
            mean, margin = mean_and_margin(
                values["auc"] - results[REFERENCE]["auc"]
            )
            report["models"][name]["auc"].update(
                difference=mean,
                difference_margin=margin
            )

    return report


def write_report(name, report, markdown):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, name)

    with open(path + ".json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    with open(path + ".md", "w", encoding="utf-8") as f:
        f.write(markdown)

    print("\n" + markdown)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation"
    )
    arguments = parser.parse_args()

    models, booster, impressions = load_models(arguments.split)
    report = compare(models, booster, impressions, arguments.split)
    write_report(arguments.split, report, to_markdown(report))
    booster.save_model(RANKER_PATH)


if __name__ == "__main__":
    main()
