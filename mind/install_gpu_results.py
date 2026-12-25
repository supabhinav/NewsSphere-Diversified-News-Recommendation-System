"""
Put the model trained with notebooks/train_on_gpu.ipynb in place.

    python -m mind.install_gpu_results newssphere_gpu_results.zip

Replaces the model, its article vectors and the blend's weights together,
as they only work with each other. Does not need PyTorch. The files it
replaces are in Git, so `git checkout models results/mind` undoes it.
To keep the model in place and use both, see mind/pair_models.py.
"""

import argparse
import csv
import io
import json
import os
import shutil
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Name in the zip file -> place in the project.
REQUIRED = {
    "pretrained.pt": "models/pretrained.pt",
    "language_model/config.json": "models/language_model/config.json",
    "language_model/tokenizer.json": "models/language_model/tokenizer.json",
    "language_model/tokenizer_config.json": "models/language_model/tokenizer_config.json",
    "blend_weights.json": "models/blend.json",
    "blend.json": "results/mind/blend.json",
    "blend.md": "results/mind/blend.md",
    "metrics.json": "results/mind/gpu_run.json",
}
VECTORS = "models/pretrained_vectors.npz"


def shown_articles(root):
    with open(os.path.join(root, "data", "news_data.csv"), encoding="utf-8", newline="") as f:
        return {row["News_ID"] for row in csv.DictReader(f)}


def current_auc(root):
    """AUC of the model in place: of the last installed run, if any."""

    folder = os.path.join(root, "results", "mind")

    try:
        with open(os.path.join(folder, "gpu_run.json"), encoding="utf-8") as f:
            return json.load(f)["test"]["auc"]["mean"]
    except FileNotFoundError:
        with open(os.path.join(folder, "pretrained.json"), encoding="utf-8") as f:
            return json.load(f)["pretrained"]["auc"]["mean"]


def install(path, root=ROOT, anyway=False):
    """
    Returns (AUC before, AUC of the new model). Raises ValueError, and
    changes nothing, if the file should not be used.
    """

    with zipfile.ZipFile(path) as archive:
        missing = {*REQUIRED, "vectors.npz"} - set(archive.namelist())

        if missing:
            raise ValueError(f"Not a complete result: {', '.join(sorted(missing))} missing")

        metrics = json.loads(archive.read("metrics.json"))
        before, after = current_auc(root), metrics["test"]["auc"]["mean"]

        if metrics["settings"]["quick_trial"]:
            raise ValueError("This is a quick trial, trained on a part of the data")

        if after <= before and not anyway:
            raise ValueError(
                f"Test AUC {after:.4f} is not better than {before:.4f}, the model in use. "
                "Add --anyway to install it regardless"
            )

        with np.load(io.BytesIO(archive.read("vectors.npz"))) as data:
            news_ids, vectors = data["news_ids"], data["vectors"]

        keep = np.isin(news_ids, list(shown_articles(root)))

        if not keep.any() or len(news_ids) != len(vectors) or not np.isfinite(vectors).all():
            raise ValueError("The article vectors are damaged")

        # Everything is written next to its place first, so a full disk or
        # a damaged zip file cannot leave half of a new model.
        written = []

        try:
            for name, place in REQUIRED.items():
                target = os.path.join(root, *place.split("/"))
                os.makedirs(os.path.dirname(target), exist_ok=True)
                written.append(target)

                with archive.open(name) as source, open(target + ".new", "wb") as f:
                    shutil.copyfileobj(source, f)

            target = os.path.join(root, *VECTORS.split("/"))
            written.append(target)

            with open(target + ".new", "wb") as f:
                np.savez(f, news_ids=news_ids[keep], vectors=vectors[keep])
        except BaseException:
            for target in written:
                if os.path.exists(target + ".new"):
                    os.remove(target + ".new")
            raise

        for target in written:
            os.replace(target + ".new", target)

    return before, after


def main():
    parser = argparse.ArgumentParser(description="Use a model trained on a GPU")
    parser.add_argument("path", help="newssphere_gpu_results.zip")
    parser.add_argument("--anyway", action="store_true", help="also if it is not better")
    arguments = parser.parse_args()

    try:
        before, after = install(arguments.path, anyway=arguments.anyway)
    except ValueError as e:
        raise SystemExit(f"Nothing was changed. {e}.")

    print(f"Installed. Test AUC of the model alone: {before:.4f} -> {after:.4f}")
    print("Restart the site to use it.")


if __name__ == "__main__":
    main()
