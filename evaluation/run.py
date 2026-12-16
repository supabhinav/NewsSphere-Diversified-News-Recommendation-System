"""
Compare recommenders on hidden clicks.

    python -m evaluation.run --split validation
    python -m evaluation.run --split test

Choose settings on the validation split. Use the test split only for
the final comparison.
"""

import argparse
import json
import os
import time
from collections import Counter

import numpy as np

from backend.database import BASE_DIR, historical_data

from .metrics import (
    intra_list_diversity,
    mean_and_margin,
    novelty,
    ranking_metrics
)
from .models import MODELS
from .split import leave_one_out


RESULTS_DIR = os.path.join(BASE_DIR, "results")
REFERENCE = "hybrid"
K = 10

COLUMNS = [
    ("recall@5", "Recall@5", 4),
    ("recall@10", "Recall@10", 4),
    ("ndcg@5", "NDCG@5", 4),
    ("ndcg@10", "NDCG@10", 4),
    ("mrr@10", "MRR@10", 4),
    ("diversity", "Diversity", 3),
    ("categories", "Categories", 1),
    ("novelty", "Novelty", 1),
]


def evaluate(model, data, split, k=K):
    """
    Returns:
        (per_user, coverage): metric name -> one value per user, and the
        share of all articles recommended to at least one user.
    """

    readers = Counter(
        news_id
        for history in split.train.values()
        for news_id in history
    )
    per_user = {name: [] for name, _, _ in COLUMNS}
    recommended_articles = set()

    for user_id, target in split.targets.items():
        history = split.train[user_id]
        recommended = model.recommend(user_id, history, k)

        if set(recommended) & set(history):
            raise AssertionError("Recommended an article already read")

        if len(set(recommended)) != len(recommended):
            raise AssertionError("Recommended the same article twice")

        recommended_articles.update(recommended)

        values = ranking_metrics(recommended, target)
        values["diversity"] = intra_list_diversity(
            np.array([data.index.vector(i) for i in recommended])
        )
        values["categories"] = len({
            data.categories[news_id] for news_id in recommended
        })
        values["novelty"] = novelty(
            recommended,
            readers,
            len(split.train)
        )

        for name, value in values.items():
            per_user[name].append(value)

    coverage = len(recommended_articles) / len(data.index.news_ids)

    return per_user, coverage


def summarize(per_user, coverage, reference=None):
    summary = {"coverage": coverage}

    for name, values in per_user.items():
        mean, margin = mean_and_margin(values)
        summary[name] = {"mean": mean, "margin": margin}

        if reference is not None:
            # The same users are compared, so test the differences.
            mean, margin = mean_and_margin(
                np.subtract(values, reference[name])
            )
            summary[name]["difference"] = mean
            summary[name]["difference_margin"] = margin

    return summary


def to_markdown(report):
    names = [title for _, title, _ in COLUMNS] + ["Coverage"]
    lines = [
        f"# Results: {report['split']} split",
        "",
        f"{report['users']:,} users, one hidden article each, "
        f"top {K} recommendations. ± is the 95% confidence interval.",
        "",
        "| Model | " + " | ".join(names) + " |",
        "|---" * (len(names) + 1) + "|",
    ]

    for model, summary in report["models"].items():
        cells = []

        for name, _, digits in COLUMNS:
            cell = f"{summary[name]['mean']:.{digits}f}"

            if name in ("recall@10", "ndcg@10"):
                cell += f" ± {summary[name]['margin']:.{digits}f}"

            cells.append(cell)

        cells.append(f"{summary['coverage']:.1%}")
        lines.append(f"| {model} | " + " | ".join(cells) + " |")

    compared = [
        (model, summary["ndcg@10"])
        for model, summary in report["models"].items()
        if "difference" in summary["ndcg@10"]
    ]

    if compared:
        lines += [
            "",
            f"## NDCG@10 compared with {REFERENCE}",
            "",
            "| Model | Difference | Verdict |",
            "|---|---|---|",
        ]

        for model, value in compared:
            difference = value["difference"]
            margin = value["difference_margin"]
            verdict = (
                "no clear difference"
                if abs(difference) <= margin
                else "better" if difference > 0 else "worse"
            )
            lines.append(
                f"| {model} | {difference:+.4f} ± {margin:.4f} "
                f"| {verdict} |"
            )

    return "\n".join(lines) + "\n"


def run(data, split_name, model_names, n_users=None, seed=0):
    split = leave_one_out(data.histories, split_name, n_users, seed)
    split.targets = {
        user_id: target
        for user_id, target in split.targets.items()
        if target in data.index
    }

    results = {}

    for name in model_names:
        start = time.perf_counter()
        model = MODELS[name](data, split.train)
        fitted = time.perf_counter()
        results[name] = evaluate(model, data, split)
        print(
            f"{name}: fit {fitted - start:.0f} s, "
            f"evaluate {time.perf_counter() - fitted:.0f} s",
            flush=True
        )

    reference = results.get(REFERENCE, (None, None))[0]

    return {
        "split": split_name,
        "users": len(split.targets),
        "seed": seed,
        "models": {
            name: summarize(
                per_user,
                coverage,
                None if name == REFERENCE else reference
            )
            for name, (per_user, coverage) in results.items()
        }
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS),
        default=list(MODELS)
    )
    parser.add_argument(
        "--users",
        type=int,
        help="evaluate a random sample of this many users (default: all)"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=RESULTS_DIR)
    arguments = parser.parse_args()

    report = run(
        historical_data(),
        arguments.split,
        arguments.models,
        arguments.users,
        arguments.seed
    )
    markdown = to_markdown(report)
    print("\n" + markdown)

    os.makedirs(arguments.output, exist_ok=True)
    path = os.path.join(arguments.output, arguments.split)

    with open(path + ".json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    with open(path + ".md", "w", encoding="utf-8") as f:
        f.write(markdown)


if __name__ == "__main__":
    main()
