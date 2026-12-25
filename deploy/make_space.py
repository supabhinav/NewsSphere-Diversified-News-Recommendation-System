"""
Collect the files for a Hugging Face Space in build/space.

    python -m deploy.make_space            # Gradio Space (free on ZeroGPU)
    python -m deploy.make_space --docker   # Docker Space (paid hardware)
    python -m deploy.make_space --fetch-model   # the site downloads the large model files

Only what the website needs is included: no training data, no evaluation
code and none of the precomputed files that are no longer read.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET = os.path.join(ROOT, "build", "space")

FILES = {
    "deploy/Dockerfile": "Dockerfile",
    "deploy/requirements.txt": "requirements.txt",
    "deploy/SPACE_README.md": "README.md",
    "models/pretrained.pt": "models/pretrained.pt",
    "models/pretrained_vectors.npz": "models/pretrained_vectors.npz",
    "models/blend.json": "models/blend.json",
    "models/language_model/config.json": "models/language_model/config.json",
    "models/language_model/tokenizer.json": "models/language_model/tokenizer.json",
    "models/language_model/tokenizer_config.json":
        "models/language_model/tokenizer_config.json",
    # The smaller model, used if RoBERTa cannot be loaded.
    "models/news_model.pt": "models/news_model.pt",
    "models/article_vectors.npz": "models/article_vectors.npz",
    "data/news_data.csv": "data/news_data.csv",
    "data/behaviour_data.csv": "data/behaviour_data.csv",
    "data/live_news.csv": "data/live_news.csv",
    "data/processed_data/news_embeddings.pkl":
        "data/processed_data/news_embeddings.pkl",
    "data/processed_data/live_news_embeddings.pkl":
        "data/processed_data/live_news_embeddings.pkl",
    "data/processed_data/news_to_frequency.json":
        "data/processed_data/news_to_frequency.json",
    "results/mind/test.json": "results/mind/test.json",
    "results/mind/cold_start.json": "results/mind/cold_start.json",
    "results/mind/pretrained.json": "results/mind/pretrained.json",
    "results/mind/diversity.png": "results/mind/diversity.png",
    "results/stories.json": "results/stories.json",
    "results/search.json": "results/search.json",
    "results/hindi.json": "results/hindi.json",
}
# Copied when present: the multilingual model is downloaded separately
# (python -m backend.multilingual --download). Without it, Hindi news is
# recommended by topic. The second model is made by mind/pair_models.py.
OPTIONAL_FOLDERS = ["models/multilingual", "models/second"]
# Written by mind/install_gpu_results.py and mind/pair_models.py.
OPTIONAL_FILES = ["results/mind/gpu_run.json", "results/mind/pair.json"]
FOLDERS = ["backend", "frontend", "mind"]

# Large files that Hugging Face stores with Git LFS.
GITATTRIBUTES = "".join(
    f"{pattern} filter=lfs diff=lfs merge=lfs -text\n"
    for pattern in ("*.csv", "*.pkl", "*.pt", "*.npz", "*.safetensors", "*.model")
)


# On a Gradio Space the site runs inside the Gradio server (gradio_app.py),
# and Hugging Face installs requirements.txt itself.
GRADIO_HEADER = """sdk: gradio
sdk_version: {gradio}
python_version: "3.10.13"
app_file: app.py"""


def gradio_space():
    os.remove(os.path.join(TARGET, "Dockerfile"))
    shutil.copy2(os.path.join(ROOT, "deploy", "gradio_app.py"), os.path.join(TARGET, "app.py"))

    with open(os.path.join(ROOT, "deploy", "requirements-gradio.txt"), encoding="utf-8") as f:
        extra = f.read()

    gradio = re.search(r"gradio==(\S+)", extra).group(1)

    with open(os.path.join(TARGET, "requirements.txt"), "a", encoding="utf-8") as f:
        f.write("\n" + extra)

    readme = os.path.join(TARGET, "README.md")

    with open(readme, encoding="utf-8") as f:
        text = f.read()

    text = re.sub(r"sdk: docker\napp_port: 7860", GRADIO_HEADER.format(gradio=gradio), text)

    with open(readme, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


# Too large for the storage of a free Space next to their older versions.
FETCHED = ["models/pretrained.pt", "models/pretrained_vectors.npz"]
WITH_FETCHED = ["models/blend.json", "models/language_model"]
LARGE_FILE_ADDRESS = (
    "https://media.githubusercontent.com/media/supabhinav/"
    "NewsSphere-Diversified-News-Recommendation-System/{commit}/{path}"
)


def fetch_model_at_start():
    """
    Leave the large model files out; the site downloads them from the
    commit on GitHub that is checked out here (backend/fetch_model.py).
    """

    commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", *FETCHED], cwd=ROOT, text=True
    ).strip()
    fetch = os.path.join(TARGET, "models", "fetch")
    os.makedirs(fetch)
    files = {}

    for path in FETCHED:
        with open(os.path.join(TARGET, path), "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()

        os.remove(os.path.join(TARGET, path))
        files[os.path.basename(path)] = {
            "url": LARGE_FILE_ADDRESS.format(commit=commit, path=path), "sha256": digest
        }

    for path in WITH_FETCHED:
        shutil.move(os.path.join(TARGET, path), fetch)

    with open(os.path.join(fetch, "files.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(files, f, indent=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch-model", action="store_true",
                        help="the site downloads the large model files from GitHub")
    parser.add_argument("--docker", action="store_true",
                        help="a Docker Space instead of a Gradio one")
    arguments = parser.parse_args()
    docker = arguments.docker
    shutil.rmtree(TARGET, ignore_errors=True)

    for source, target in FILES.items():
        path = os.path.join(TARGET, target)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        shutil.copy2(os.path.join(ROOT, source), path)

    for source in OPTIONAL_FILES:
        if os.path.exists(os.path.join(ROOT, source)):
            shutil.copy2(os.path.join(ROOT, source), os.path.join(TARGET, source))

    for folder in FOLDERS:
        shutil.copytree(
            os.path.join(ROOT, folder),
            os.path.join(TARGET, folder),
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )

    for folder in OPTIONAL_FOLDERS:
        if os.path.isdir(os.path.join(ROOT, folder)):
            shutil.copytree(os.path.join(ROOT, folder), os.path.join(TARGET, folder))
        else:
            print(f"Not included (not there): {folder}")

    if not docker:
        gradio_space()

    if arguments.fetch_model:
        fetch_model_at_start()

    with open(os.path.join(TARGET, ".gitattributes"), "w") as f:
        f.write(GITATTRIBUTES)

    size = sum(
        os.path.getsize(os.path.join(folder, name))
        for folder, _, names in os.walk(TARGET)
        for name in names
    )
    print(f"{TARGET}: {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
