"""
Use the model trained with notebooks/train_on_gpu.ipynb together with the
one in models/, instead of replacing it: the average of two models that
make different mistakes is better than either.

    python -m mind.pair_models newssphere_gpu_results.zip

Needs the MIND data and PyTorch: the first model encodes all MIND articles
on the CPU, which takes some minutes. Writes models/second/ (the site then
uses both models) and results/mind/pair.*. Delete models/second to go back
to the first model alone.
"""

import argparse
import io
import json
import os
import shutil
import zipfile

import numpy as np

from backend import neural

from . import blend_study
from .metrics import impression_metrics

FILES = {
    "pretrained.pt": "pretrained.pt",
    "language_model/config.json": "language_model/config.json",
    "language_model/tokenizer.json": "language_model/tokenizer.json",
    "language_model/tokenizer_config.json": "language_model/tokenizer_config.json",
}


def vector_size(vectors):
    """The usual length of an article vector, without the shared direction."""
    vectors = np.asarray(vectors, dtype=np.float32)
    return float(np.linalg.norm(vectors - vectors.mean(axis=0), axis=1).mean())


def compare(impressions, hours, topics, first, second):
    """
    Args:
        first, second: (score per candidate, vector per article).

    Returns (report, blend weights, usual topics, sizes, spreads).
    """

    sizes = [vector_size(vectors) for _, vectors in (first, second)]
    spreads = [float(np.std(scores)) for scores, _ in (first, second)]
    scores = sum(
        np.asarray(part, dtype=float) / spread
        for (part, _), spread in zip((first, second), spreads)
    )
    joined = neural.join_vectors([first[1], second[1]], sizes)
    report, weights, usual = blend_study.study(impressions, hours, scores, joined, topics)
    together = impression_metrics(impressions, scores)
    report["models"] = []

    for part, _ in (first, second):
        alone = impression_metrics(impressions, part)
        entry = {}

        for metric in blend_study.METRICS:
            mean, margin = blend_study.mean_and_margin(alone[metric])
            gain, gain_margin = blend_study.mean_and_margin(together[metric] - alone[metric])
            entry[metric] = {"mean": mean, "margin": margin}
            entry[metric + "_gain"] = {"mean": gain, "margin": gain_margin}

        report["models"].append(entry)

    return report, weights, usual, sizes, spreads


def to_markdown(report):
    lines = [
        "# Two models together",
        "",
        "Each model's score is divided by its spread and added; nothing else is tuned. "
        "± is the 95% confidence interval; gains are measured on the same impressions.",
        "",
        "| Model | AUC | NDCG@10 | AUC gain of both over it |",
        "|---|---|---|---|",
    ]

    for name, entry in zip(report["names"], report["models"]):
        lines.append(
            f"| {name} | {entry['auc']['mean']:.4f} ± {entry['auc']['margin']:.4f} | "
            f"{entry['ndcg@10']['mean']:.4f} | "
            f"{entry['auc_gain']['mean']:+.4f} ± {entry['auc_gain']['margin']:.4f} |"
        )

    both = report["variants"]["model"]
    lines += [
        f"| **Both** | **{both['auc']['mean']:.4f} ± {both['auc']['margin']:.4f}** | "
        f"**{both['ndcg@10']['mean']:.4f}** | |",
        "",
        # The signals on top of both models.
        blend_study.to_markdown(report).replace("# Signals added to the neural model",
                                                "## Signals added to both models"),
    ]

    return "\n".join(lines)


def first_name(root):
    """The language model of the model in models/."""

    folder = os.path.join(root, "results", "mind")

    try:
        with open(os.path.join(folder, "gpu_run.json"), encoding="utf-8") as f:
            return json.load(f)["settings"]["language_model"]
    except FileNotFoundError:
        with open(os.path.join(folder, "pretrained.json"), encoding="utf-8") as f:
            return json.load(f)["language_model"]


def install(path, first, impressions, hours, news, root=neural.BASE_DIR):
    """
    Args:
        first: (score per candidate, vector per article) of the model in
            models/, for the test day and all MIND articles.
    """

    with zipfile.ZipFile(path) as archive:
        settings = json.loads(archive.read("metrics.json"))["settings"]

        if settings["quick_trial"]:
            raise ValueError("This is a quick trial, trained on a part of the data")

        with np.load(io.BytesIO(archive.read("vectors.npz"))) as data:
            news_ids, vectors, scores = (
                data["news_ids"], data["vectors"], data["test_scores"]
            )

        if news_ids.tolist() != news["news_id"].tolist() or len(scores) != len(first[0]):
            raise ValueError("The file was made from other data")

        names, topics = np.unique(news["sub_cat"], return_inverse=True)
        report, weights, usual, sizes, spreads = compare(
            impressions, hours, topics, first, (scores, vectors)
        )

        if min(entry["auc_gain"]["mean"] - entry["auc_gain"]["margin"]
               for entry in report["models"]) <= 0:
            raise ValueError("Both together are not clearly better than one of them")

        first_vectors = os.path.join(root, "models", "pretrained_vectors.npz")

        with np.load(first_vectors) as data:
            shown = data["news_ids"]

        row = {news_id: i for i, news_id in enumerate(news_ids.tolist())}

        if not set(shown.tolist()) <= set(row):
            raise ValueError("The file lacks articles that the site shows")

        folder = os.path.join(root, "models", "second")
        new = folder + ".new"
        shutil.rmtree(new, ignore_errors=True)
        os.makedirs(os.path.join(new, "language_model"))

        for name, place in FILES.items():
            with archive.open(name) as source, open(os.path.join(new, place), "wb") as f:
                shutil.copyfileobj(source, f)

    # The same articles in the same order as the first model's file.
    np.savez(os.path.join(new, "vectors.npz"), news_ids=shown,
             vectors=vectors[[row[i] for i in shown.tolist()]])

    with open(os.path.join(new, "pair.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({
            "sizes": sizes, "spreads": spreads,
            "first_vectors": neural.file_hash(first_vectors),
        }, f, indent=1)

    report["names"] = [first_name(root), settings["language_model"]]
    results = os.path.join(root, "results", "mind")
    blend_study.save(report, weights, usual, names,
                     blend_path=os.path.join(new, "blend.json"), results_dir=results,
                     name="pair", text=to_markdown(report))

    shutil.rmtree(folder, ignore_errors=True)
    os.replace(new, folder)

    return report


def main():
    from .data import load_hours, load_impressions, load_news

    parser = argparse.ArgumentParser(description="Use a second model as well")
    parser.add_argument("path", help="newssphere_gpu_results.zip")
    path = parser.parse_args().path
    news, test = load_news(), load_impressions("test")
    scorer = blend_study.site_scorer(news)

    try:
        report = install(path, (scorer.score(test), scorer.news.numpy()), test,
                         load_hours("test"), news)
    except ValueError as e:
        raise SystemExit(f"Nothing was changed. {e}.")

    print(to_markdown(report))
    print("Restart the site to use both models.")


if __name__ == "__main__":
    main()
