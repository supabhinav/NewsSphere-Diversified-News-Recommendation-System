"""
How much do the signals in backend/blend.py add to the neural model?

    python -m mind.blend_study

Writes models/blend.json (weights for the site) and results/mind/blend.*.

Weights are fitted on half of the test day's readers and applied to the
other half, and the other way round, so no reader is scored with weights
that saw their clicks. Clicks of the day are used as a running site has
them: an impression only sees clicks from EARLIER HOURS. That is more than
the usual MIND test gives a model, so those rows must not be compared with
published MIND results.
"""

import json
import os

import numpy as np
from scipy.optimize import minimize

from backend import blend
from evaluation.metrics import mean_and_margin

from .metrics import impression_metrics

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "mind"
)
METRICS = ("auc", "mrr", "ndcg@5", "ndcg@10")
RIDGE = 20.0

# name -> (label, signals, delay of the clicks in hours)
VARIANTS = {
    "model": ("Neural model alone", ("model",), 0),
    "history": ("+ match and topic (past data only)",
                ("model", "match", "topic"), 0),
    "site": ("+ clicks of earlier hours (used by the site)", blend.SIGNALS, 0),
    "late": ("The same, clicks one hour older", blend.SIGNALS, 1),
}


def earlier_hours(impressions, hours, values, delay=0):
    """
    Per candidate row, the sum of `values` over the rows of the same
    article in earlier hours of the day (`delay` more hours are hidden).
    """

    hour = hours[impressions.groups].astype(int)
    rows = np.zeros((26 + delay, impressions.candidates.max() + 1))
    np.add.at(rows, (hour + 1 + delay, impressions.candidates), values)

    return rows.cumsum(axis=0)[hour, impressions.candidates]


def expected_clicks(impressions):
    """The clicks of each impression, spread evenly over what it showed."""

    groups = impressions.groups
    clicked = np.bincount(groups, impressions.clicks, minlength=len(impressions))

    return (clicked / np.diff(impressions.offsets))[groups]


def usual_topics(impressions, topics):
    read = np.concatenate([impressions.histories[u] for u in np.unique(impressions.users)])
    counts = np.bincount(topics[read], minlength=topics.max() + 1) + 1.0
    return counts / counts.sum()


def build_signals(impressions, hours, scores, vectors, topics, usual):
    """
    Returns signal name -> one value per candidate ("late" holds the
    clicks with the longer delay).
    """

    articles = blend.unit(vectors, vectors.mean(axis=0))
    near = np.zeros(len(scores))
    favourite = np.zeros(len(scores))

    for i, user in enumerate(impressions.users):
        history = impressions.histories[user]

        if len(history):
            part = slice(impressions.offsets[i], impressions.offsets[i + 1])
            shown = impressions.candidates[part]
            near[part] = blend.match(articles[shown], articles[history[-blend.HISTORY:]])
            read = np.bincount(topics[history], minlength=len(usual))
            favourite[part] = blend.topic(
                read[topics[shown]], len(history), usual[topics[shown]]
            )

    expected = expected_clicks(impressions)

    def recent(delay):
        return blend.clicks(
            earlier_hours(impressions, hours, impressions.clicks, delay),
            earlier_hours(impressions, hours, expected, delay),
        )

    return {"model": np.asarray(scores, dtype=float), "match": near,
            "topic": favourite, "clicks": recent(0), "late": recent(1)}


def fit(columns, impressions):
    """
    Weights that make the clicked articles the likely choice within each
    impression (a softmax, as in training the neural model).
    """

    groups, starts = impressions.groups, impressions.offsets[:-1]
    spread = columns.std(axis=0) + 1e-9
    data = columns / spread
    target = impressions.clicks / np.bincount(groups, impressions.clicks)[groups]

    def loss(weights):
        score = data @ weights
        score -= np.maximum.reduceat(score, starts)[groups]
        odds = np.exp(score)
        total = np.add.reduceat(odds, starts)[groups]
        value = -(target * (score - np.log(total))).sum() + RIDGE * weights @ weights
        return value, data.T @ (odds / total - target) + 2 * RIDGE * weights

    found = minimize(loss, np.zeros(data.shape[1]), jac=True, method="L-BFGS-B")

    return found.x / spread


def columns_of(signals, names, delay):
    return np.column_stack([
        signals["late" if name == "clicks" and delay else name] for name in names
    ])


def cross_fitted(signals, impressions, names, delay, seed=1):
    """
    Scores from weights fitted on the other half of the readers, and the
    mask of impressions in the first half.
    """

    half = np.random.default_rng(seed).random(impressions.users.max() + 1) < 0.5
    first = half[impressions.users]
    columns = columns_of(signals, names, delay)
    scores = np.empty(len(columns))

    for fitted in (first, ~first):
        rows = fitted[impressions.groups]
        weights = fit(columns[rows], impressions.select(fitted))
        scores[~rows] = columns[~rows] @ weights

    return scores, first


def study(impressions, hours, scores, vectors, topics):
    """
    Args:
        scores: The neural model's score per candidate.
        topics: Topic number per article.

    Returns (report, weights for the site, usual share per topic).
    """

    usual = usual_topics(impressions, topics)
    signals = build_signals(impressions, hours, scores, vectors, topics, usual)
    alone = impression_metrics(impressions, signals["model"])["auc"]
    report = {"impressions": len(impressions), "variants": {}}

    for key, (label, names, delay) in VARIANTS.items():
        final, first = (
            (signals["model"], None) if key == "model"
            else cross_fitted(signals, impressions, names, delay)
        )
        values = impression_metrics(impressions, final)
        entry = {"label": label}

        for metric in METRICS:
            mean, margin = mean_and_margin(values[metric])
            entry[metric] = {"mean": mean, "margin": margin}

        if key != "model":
            mean, margin = mean_and_margin(values["auc"] - alone)
            entry["auc_gain"] = {"mean": mean, "margin": margin}
            # The signals were chosen by looking at the first half only.
            untouched = impression_metrics(
                impressions.select(~first), final[~first[impressions.groups]]
            )["auc"]
            entry["auc_second_half"] = float(untouched.mean())

        report["variants"][key] = entry

    weights = fit(columns_of(signals, blend.SIGNALS, 0), impressions)

    return report, dict(zip(blend.SIGNALS, map(float, weights))), usual


def to_markdown(report):
    lines = [
        "# Signals added to the neural model",
        "",
        f"{report['impressions']:,} impressions of the MIND-small test day. ± is the 95% "
        "confidence interval; gains are measured on the same impressions.",
        "",
        "| Score | AUC | Gain | MRR | NDCG@5 | NDCG@10 |",
        "|---|---|---|---|---|---|",
    ]

    for entry in report["variants"].values():
        gain = entry.get("auc_gain")
        lines.append(
            f"| {entry['label']} | {entry['auc']['mean']:.4f} ± {entry['auc']['margin']:.4f} | "
            + (f"{gain['mean']:+.4f} ± {gain['margin']:.4f}" if gain else "")
            + "".join(f" | {entry[m]['mean']:.4f}" for m in METRICS[1:]) + " |"
        )

    lines += [
        "",
        "Weights are fitted on half of the readers and applied to the other half, and the "
        "other way round. They are fitted on the test day itself, as the neural model has "
        "already seen every training day. The signals were chosen on the first half only; on "
        "the second half the AUC is "
        + ", ".join(
            f"{entry['auc_second_half']:.4f} ({key})"
            for key, entry in report["variants"].items() if key != "model"
        ) + ".",
        "",
        "The rows with clicks use what a running site knows: clicks from earlier hours of the "
        "same day. The usual MIND test does not allow that, so do not compare them with "
        "published results. A site with few readers has few such clicks, and stays near the "
        "row without them.",
    ]

    return "\n".join(lines) + "\n"


def save(report, weights, usual, names, blend_path=blend.BLEND_PATH,
         results_dir=RESULTS_DIR, name="blend", text=None):
    """
    Args:
        names: The subcategory of each topic number.
        name, text: Name of the result files, and the text of the .md one.
    """

    with open(blend_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({
            "weights": {k: round(v, 5) for k, v in weights.items()},
            "usual": {str(n): float(f"{s:.3g}") for n, s in zip(names, usual)},
        }, f, indent=1)

    os.makedirs(results_dir, exist_ok=True)

    with open(os.path.join(results_dir, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    with open(os.path.join(results_dir, f"{name}.md"), "w", encoding="utf-8") as f:
        f.write(text or to_markdown(report))


def site_scorer(news):
    """The single model in models/, with vectors of all MIND articles."""

    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    from backend.neural import LANGUAGE_MODEL_DIR, PRETRAINED_PATH

    from . import pretrained

    saved = torch.load(PRETRAINED_PATH, map_location="cpu", weights_only=True)
    model = pretrained.PretrainedRecommender(
        AutoModel.from_config(AutoConfig.from_pretrained(LANGUAGE_MODEL_DIR))
    )
    model.load_state_dict({k: v.float() for k, v in saved["weights"].items()})
    tokens, mask = pretrained.tokenize(
        AutoTokenizer.from_pretrained(LANGUAGE_MODEL_DIR),
        pretrained.article_texts(news, saved.get("summaries", False)),
        saved.get("text_tokens", pretrained.TEXT_TOKENS)
    )

    return pretrained.make_scorer(model, tokens, mask, saved["history"])


def main():
    from .data import load_hours, load_impressions, load_news

    news = load_news()
    test = load_impressions("test")
    scorer = site_scorer(news)
    names, topics = np.unique(news["sub_cat"], return_inverse=True)
    save(*study(test, load_hours("test"), scorer.score(test), scorer.news.numpy(), topics),
         names)


if __name__ == "__main__":
    main()
