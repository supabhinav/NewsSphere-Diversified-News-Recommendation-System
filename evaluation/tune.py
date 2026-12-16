"""
Try settings for the hybrid and ALS on the validation split.

    python -m evaluation.tune
"""

import os

from backend.database import historical_data

from .models import ALS, Hybrid
from .run import RESULTS_DIR, evaluate, summarize
from .split import leave_one_out


USERS = 5000
SEED = 1

GRID = [
    (Hybrid, {"n_neighbours": n, "alpha": alpha, "lambda_div": 0.0})
    for n in (9, 30, 100, 300, 1000)
    for alpha in (0.5, 0.8, 1.0)
] + [
    (Hybrid, {"n_neighbours": 300, "alpha": 0.8, "lambda_div": weight})
    for weight in (0.2, 0.5)
] + [
    (ALS, {"factors": f, "regularization": r, "confidence": c})
    for f, r, c in [
        (32, 10, 10), (64, 10, 10), (128, 10, 10), (64, 100, 10),
        (64, 10, 2), (64, 10, 40), (32, 100, 2), (128, 100, 40)
    ]
]


def main():
    data = historical_data()
    split = leave_one_out(data.histories, "validation", USERS, SEED)
    split.targets = {
        user_id: target
        for user_id, target in split.targets.items()
        if target in data.index
    }

    lines = [
        "# Tuning on the validation split",
        "",
        f"{len(split.targets):,} users.",
        "",
        "| Model | Settings | Recall@10 | NDCG@10 | Diversity | Coverage |",
        "|---|---|---|---|---|---|",
    ]

    for model, settings in GRID:
        summary = summarize(
            *evaluate(model(data, split.train, **settings), data, split)
        )
        text = ", ".join(f"{k}={v}" for k, v in settings.items())
        ndcg = summary["ndcg@10"]

        lines.append(
            f"| {model.__name__} | {text} "
            f"| {summary['recall@10']['mean']:.4f} "
            f"| {ndcg['mean']:.4f} ± {ndcg['margin']:.4f} "
            f"| {summary['diversity']['mean']:.3f} "
            f"| {summary['coverage']:.1%} |"
        )
        print(lines[-1], flush=True)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    with open(
        os.path.join(RESULTS_DIR, "tuning.md"),
        "w",
        encoding="utf-8"
    ) as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
