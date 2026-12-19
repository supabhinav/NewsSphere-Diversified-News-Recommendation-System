"""
How much accuracy does diversity cost?

    python -m mind.diversity_study

The ranker's lists are re-ranked with three methods at several weights.
The setting is chosen on the validation day: the most diverse one that
loses at most MAX_LOSS of NDCG@10. The test day is used for the report.
"""

import os

import numpy as np

from backend.content_based import normalize_rows
from evaluation.metrics import mean_and_margin

from .diversity import dpp, interest_breadth, list_metrics, mmr, re_rank
from .metrics import impression_metrics
from .run import RESULTS_DIR, load_models, write_report


WEIGHTS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
MAX_LOSS = 0.02

# With fewer candidates the top 10 is nearly the whole list.
MIN_CANDIDATES = 20
SAMPLE = 15_000

METHODS = {
    "MMR": (mmr, False),
    "MMR, personal": (mmr, True),
    "DPP": (dpp, False)
}


def choose_sample(impressions, seed=0):
    large = np.flatnonzero(
        np.diff(impressions.offsets) >= MIN_CANDIDATES
    )
    rng = np.random.default_rng(seed)
    kept = rng.choice(large, min(SAMPLE, len(large)), replace=False)
    mask = np.zeros(len(impressions), dtype=bool)
    mask[kept] = True

    return impressions.select(mask)


def personal_weights(impressions, weight, categories):
    """
    More diversity for users who read many categories, less for users
    with one interest. The average stays close to `weight`.
    """

    n_categories = categories.max() + 1
    breadth = np.array([
        interest_breadth(
            impressions.histories[user], categories, n_categories
        )
        for user in impressions.users
    ])

    return np.clip(weight * breadth / breadth.mean(), 0, 0.95)


def study(split):
    models, _, impressions = load_models(split)
    impressions = choose_sample(impressions)
    scores = models.scorers["ranker"].score(impressions)
    vectors = normalize_rows(models.vectors)
    categories = models.builder.categories
    rows = []

    def measure(method, weight, new_scores, tops):
        accuracy = impression_metrics(impressions, new_scores)
        lists = list_metrics(tops, vectors, categories)
        row = {"method": method, "weight": weight}

        for name, values in {
            "ndcg@10": accuracy["ndcg@10"],
            "auc": accuracy["auc"],
            **lists
        }.items():
            mean, margin = mean_and_margin(values)
            row[name] = mean
            row[name + "_margin"] = margin

        rows.append(row)
        print(
            split, method, weight,
            *(f"{row[k]:.4f}" for k in ("ndcg@10", "diversity")),
            flush=True
        )

    zeros = np.zeros(len(impressions))
    measure("none", 0.0, *re_rank(impressions, scores, vectors, mmr, zeros))

    for name, (method, personal) in METHODS.items():
        for weight in WEIGHTS:
            weights = (
                personal_weights(impressions, weight, categories)
                if personal
                else np.full(len(impressions), weight)
            )
            measure(
                name,
                weight,
                *re_rank(impressions, scores, vectors, method, weights)
            )

    return {"impressions": len(impressions), "rows": rows}


def choose(rows):
    limit = (1 - MAX_LOSS) * rows[0]["ndcg@10"]

    return max(
        (row for row in rows if row["ndcg@10"] >= limit),
        key=lambda row: row["diversity"]
    )


def to_markdown(report):
    chosen = report["chosen"]
    lines = [
        "# Accuracy against diversity",
        "",
        "The top 10 of the learned ranker, re-ranked for diversity. "
        f"Impressions with at least {MIN_CANDIDATES} articles.",
        "",
        f"**Chosen on the validation day: {chosen['method']}, weight "
        f"{chosen['weight']}** (most diverse setting that loses at most "
        f"{MAX_LOSS:.0%} of NDCG@10).",
        "",
        "- NDCG@10 ± is the 95% confidence interval.",
        "- Diversity: average cosine distance between the 10 articles.",
        "- Categories: number of different categories in the 10.",
        "",
        "![Accuracy against diversity](diversity.png)"
    ]

    for split in ("validation", "test"):
        part = report[split]
        lines += [
            "",
            f"## {split.capitalize()} day, "
            f"{part['impressions']:,} impressions",
            "",
            "| Method | Weight | NDCG@10 | Diversity | Categories |",
            "|---|---|---|---|---|"
        ]

        for row in part["rows"]:
            mark = (
                "**"
                if (row["method"], row["weight"])
                == (chosen["method"], chosen["weight"])
                else ""
            )
            lines.append(
                f"| {mark}{row['method']}{mark} | {row['weight']} "
                f"| {row['ndcg@10']:.4f} ± {row['ndcg@10_margin']:.4f} "
                f"| {row['diversity']:.4f} | {row['categories']:.2f} |"
            )

    return "\n".join(lines) + "\n"


def draw(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(zip(METHODS, ("#257de0", "#f47230", "#00b894")))
    markers = dict(zip(METHODS, "osD"))
    rows = report["test"]["rows"]
    start, chosen = rows[0], report["chosen"]

    plt.rcParams["font.family"] = ["Segoe UI", "Arial", "DejaVu Sans"]
    figure, axes = plt.subplots(figsize=(8, 5), dpi=150)

    for name, color in colors.items():
        points = [start] + [row for row in rows if row["method"] == name]
        axes.plot(
            [row["diversity"] for row in points],
            [row["ndcg@10"] for row in points],
            color=color, linewidth=2, marker=markers[name], markersize=8,
            markeredgecolor="white", markeredgewidth=1.5, label=name
        )

        for row in points:
            if (name, row["weight"]) == (
                chosen["method"], chosen["weight"]
            ):
                axes.annotate(
                    "Chosen setting",
                    (row["diversity"], row["ndcg@10"]),
                    xytext=(0, 30), textcoords="offset points",
                    ha="center", color="#191919",
                    arrowprops={"arrowstyle": "-", "color": "#666666"}
                )

    axes.plot(
        start["diversity"], start["ndcg@10"], "o", color="#191919",
        markersize=9, markeredgecolor="white", markeredgewidth=1.5,
        zorder=5
    )
    axes.annotate(
        "Ranker alone", (start["diversity"], start["ndcg@10"]),
        xytext=(10, 8), textcoords="offset points", color="#191919"
    )
    axes.margins(y=0.15)
    axes.set_title(
        "Accuracy against diversity, test day", loc="left",
        color="#191919", fontweight="bold"
    )
    axes.set_xlabel(
        "Diversity (average distance between the 10 articles)",
        color="#666666"
    )
    axes.set_ylabel("Accuracy (NDCG@10)", color="#666666")
    axes.grid(color="#e7e7e7", linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(colors="#666666", length=0)

    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color("#c2c2c2")

    axes.legend(frameon=False, labelcolor="#191919", loc="lower left")
    figure.tight_layout()
    figure.savefig(path)


def main():
    report = {"validation": study("validation")}
    report["chosen"] = choose(report["validation"]["rows"])
    report["test"] = study("test")

    write_report("diversity", report, to_markdown(report))
    draw(report, os.path.join(RESULTS_DIR, "diversity.png"))


if __name__ == "__main__":
    main()
