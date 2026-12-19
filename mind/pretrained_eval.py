"""
Check the model trained on a GPU (notebooks/train_on_gpu.ipynb) here, on
the CPU, and compare it with the models in results/mind/test.json.

    python -m mind.pretrained_eval [folder with the notebook's output]

The exported files hold the vectors of all MIND articles, so only the
user encoder runs here: the language model is not needed.

The LightGBM ranker is also trained again on top of this model, the same
way as in mind/run.py: on the last training day with pretrained_early.pt,
then applied to the test day with pretrained.pt.
"""

import json
import os
import sys

import numpy as np
import torch

from evaluation.metrics import mean_and_margin

from .data import load_impressions
from .metrics import impression_metrics
from .model import Encoder, NeuralScorer, UserModel
from .run import RESULTS_DIR, write_report


DEFAULT_FOLDER = "gpu_results"

METRICS = ("auc", "mrr", "ndcg@5", "ndcg@10")


def load_scorer(path, size=256, heads=8):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = UserModel(Encoder(size, heads, dropout=0.0))
    model.user_encoder.load_state_dict({
        name[len("user_encoder."):]: value.float()
        for name, value in state["weights"].items()
        if name.startswith("user_encoder.")
    })
    model.eval()

    return NeuralScorer(
        model, None, state["history"], state["article_vectors"].float()
    ), state["language_model"]


def paired_difference(first, second):
    """
    Mean difference per impression, with its 95% margin. Both models
    are scored on the same impressions, so this is tighter than
    comparing the two intervals.
    """

    usable = np.isfinite(first) & np.isfinite(second)
    return mean_and_margin(first[usable] - second[usable])


def main(folder=DEFAULT_FOLDER):
    from .data import load_news, load_training_days
    from .model import load_model
    from .ranker import Ranker, train_ranker
    from .run import Models, load_original_vectors
    from .train import EARLY_MODEL_PATH, MODEL_PATH

    test = load_impressions("test")
    news = load_news()
    vectors = load_original_vectors(news)
    days = load_training_days()

    early, _ = load_scorer(os.path.join(folder, "pretrained_early.pt"))
    scorer, language_model = load_scorer(os.path.join(folder, "pretrained.pt"))
    scores = {"pretrained": impression_metrics(test, scorer.score(test))}

    model, vocabulary, history = load_model(MODEL_PATH)
    current = NeuralScorer(model, vocabulary.encode_news(news), history)
    scores["neural"] = impression_metrics(test, current.score(test))

    booster = train_ranker(
        Models(days.early, news, vectors, EARLY_MODEL_PATH, neural=early)
        .builder.build(days.blend),
        days.blend
    )
    ranker = Ranker(
        Models(days.full, news, vectors, MODEL_PATH, neural=scorer).builder,
        booster
    )
    scores["pretrained_ranker"] = impression_metrics(test, ranker.score(test))

    report = {"language_model": language_model, "impressions": len(test)}

    for name, values in scores.items():
        report[name] = {}

        for metric in METRICS:
            mean, margin = mean_and_margin(
                values[metric][np.isfinite(values[metric])]
            )
            report[name][metric] = {"mean": mean, "margin": margin}

    difference, margin = paired_difference(
        scores["pretrained"]["auc"], scores["neural"]["auc"]
    )
    report["auc_difference"] = {"mean": difference, "margin": margin}
    ranker_gain, ranker_margin = paired_difference(
        scores["pretrained_ranker"]["auc"], scores["pretrained"]["auc"]
    )
    report["ranker_auc_difference"] = {
        "mean": ranker_gain, "margin": ranker_margin
    }

    with open(os.path.join(RESULTS_DIR, "test.json"), encoding="utf-8") as f:
        earlier = json.load(f)["models"]

    lines = [
        "# Pretrained language model (GPU)",
        "",
        f"News encoder: {language_model}, fine-tuned on a T4 GPU with "
        "notebooks/train_on_gpu.ipynb. Scored here on the test day "
        f"({len(test):,} impressions); ± is a 95% confidence interval.",
        "",
        "| Model | AUC | MRR | NDCG@5 | NDCG@10 |",
        "|---|---|---|---|---|",
    ]

    rows = [
        ("Popularity", earlier["popularity"]),
        ("Neural, words learned from MIND", report["neural"]),
        ("Neural + LightGBM ranker", earlier["ranker"]),
        (f"Neural, {language_model}", report["pretrained"]),
        (f"Neural, {language_model} + LightGBM ranker",
         report["pretrained_ranker"]),
    ]

    for label, row in rows:
        lines.append(
            f"| {label} | {row['auc']['mean']:.4f} ± {row['auc']['margin']:.4f} | "
            + " | ".join(f"{row[m]['mean']:.4f}" for m in METRICS[1:])
            + " |"
        )

    lines += [
        "",
        f"AUC gain over the earlier neural model, on the same impressions: "
        f"{difference:+.4f} ± {margin:.4f}.",
        "",
        f"AUC gain of the ranker over {language_model} alone: "
        f"{ranker_gain:+.4f} ± {ranker_margin:.4f}.",
    ]

    write_report("pretrained", report, "\n".join(lines) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
