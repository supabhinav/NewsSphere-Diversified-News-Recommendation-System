"""
Build train_on_gpu.ipynb, which contains copies of the modules it needs.

    python -m notebooks.build

Run this again after changing one of them.
"""

import json
import os


FOLDER = os.path.dirname(os.path.abspath(__file__))
MODULES = [
    "prepare", "time_order", "data", "metrics", "words", "model",
    "pretrained"
]


def markdown(text):
    return "markdown", text.strip()


def code(text):
    return "code", text.strip()


INTRO = markdown("""
# NewsSphere: train the pretrained news model on a GPU

Fine-tunes a pretrained language model on MIND-small clicks, tests it on the
following day, and saves one zip file to bring back to the project.

**Kaggle (recommended)**
1. *Create* > *New Notebook* > *File* > *Import Notebook*, and upload this file.
2. In the right-hand panel: *Accelerator* > **GPU T4 x2**, and *Internet* > **On**
   (Kaggle asks for a verified phone number the first time).
3. *Save Version* > **Save & Run All**. It keeps running when you close the browser.
4. When it has finished, open the version's *Output* tab and download
   `newssphere_gpu_results.zip`.

**Google Colab**
1. *File* > *Upload notebook*, and upload this file.
2. *Runtime* > *Change runtime type* > **T4 GPU**.
3. *Runtime* > *Run all*, and allow access to Google Drive when asked. Progress is saved
   there, in the folder `newssphere`, because Colab can disconnect.
4. If it disconnects, choose *Run all* again: it continues from the last finished epoch.
5. Keep about 8 GB of Google Drive free. Afterwards, download `newssphere_gpu_results.zip`
   and empty the Drive trash.

No password or API key is needed.
""")

SETTINGS = code("""
# A pretrained language model from huggingface.co
LANGUAGE_MODEL = "distilbert-base-uncased"
EPOCHS = 3
BATCH_SIZE = 128
HISTORY = 50

# Number of users, for a quick trial run (for example 1000).
# None uses all the data.
QUICK_TRIAL = None
""")

PLATFORM = code("""
import os, shutil, sys, tempfile
import torch

# Steps between checkpoints. There is always one after each epoch.
SAVE_EVERY = 300

if os.path.isdir("/kaggle/working"):
    OUTPUT = "/kaggle/working"
elif "google.colab" in sys.modules:
    from google.colab import drive
    drive.mount("/content/drive")
    OUTPUT = "/content/drive/MyDrive/newssphere"
    # Google Drive keeps replaced files in its trash, so save less often.
    SAVE_EVERY = 10**9
else:
    OUTPUT = os.path.abspath("gpu_output")

if QUICK_TRIAL:
    OUTPUT = os.path.join(OUTPUT, "trial")

os.makedirs(OUTPUT, exist_ok=True)
PROJECT = os.path.join(tempfile.gettempdir(), "newssphere_project")

if torch.cuda.is_available():
    # Fails here, and not after the data preparation, if this version of
    # PyTorch does not support the GPU.
    (torch.ones(8, 8, device="cuda") @ torch.ones(8, 8, device="cuda")).sum().item()
    DEVICE = "cuda"
    print("GPU:", torch.cuda.get_device_name(0))
elif QUICK_TRIAL:
    DEVICE = "cpu"
    print("No GPU: only suitable for a quick trial")
else:
    raise RuntimeError("No GPU. Turn it on in the settings, see the top of this notebook.")

print("Output folder:", OUTPUT)
""")

PREPARE = code("""
import hashlib, urllib.request

URL = "https://huggingface.co/datasets/reczoo/MIND_small_x1/resolve/main/MIND_small_x1.zip"
SHA256 = "5429bae7263208b8e68c1edc31b5a09b8cbea9473df2b1e61d1dc4d8c96586b7"

sys.path.insert(0, PROJECT)
from mind import prepare

def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()

os.makedirs(prepare.MIND_DIR, exist_ok=True)

if not os.path.exists(prepare.impressions_path("test")):
    if not os.path.exists(prepare.ARCHIVE_PATH):
        print("Downloading MIND-small (258 MB)")
        urllib.request.urlretrieve(URL, prepare.ARCHIVE_PATH + ".part")
        os.replace(prepare.ARCHIVE_PATH + ".part", prepare.ARCHIVE_PATH)

    assert sha256(prepare.ARCHIVE_PATH) == SHA256, "The download is damaged"
    prepare.main()
""")

LOAD = code("""
import numpy as np
from mind.data import load_impressions, load_news, load_training_days

news = load_news()
days = load_training_days()
test = load_impressions("test")

def some_users(impressions):
    if not QUICK_TRIAL:
        return impressions
    users = np.unique(impressions.users)[:QUICK_TRIAL]
    return impressions.select(np.isin(impressions.users, users))

early, validation, full, test = map(
    some_users, (days.early, days.validation, days.full, test)
)
for name, part in dict(early=early, validation=validation, full=full, test=test).items():
    print(f"{name}: {len(part):,} impressions")
""")

MODEL = code("""
from transformers import AutoModel, AutoTokenizer
from mind import pretrained

tokenizer = AutoTokenizer.from_pretrained(LANGUAGE_MODEL)
tokens, mask = pretrained.tokenize(tokenizer, pretrained.article_texts(news))

def new_model():
    torch.manual_seed(0)
    return pretrained.PretrainedRecommender(
        AutoModel.from_pretrained(LANGUAGE_MODEL).float()
    ).to(DEVICE)

# A checkpoint is only used again with the same settings.
RUN = f"{LANGUAGE_MODEL.split('/')[-1]}_{EPOCHS}_{BATCH_SIZE}_{HISTORY}.pt"
EARLY_CHECKPOINT = os.path.join(OUTPUT, "checkpoint_early_" + RUN)
FULL_CHECKPOINT = os.path.join(OUTPUT, "checkpoint_full_" + RUN)

# Continue from an earlier Kaggle version if its output was added as input.
for folder, _, files in os.walk("/kaggle/input"):
    for file in files:
        target = os.path.join(OUTPUT, file)
        if file.startswith("checkpoint_") and not os.path.exists(target):
            print("Using", os.path.join(folder, file))
            shutil.copy(os.path.join(folder, file), target)

settings = dict(
    tokens=tokens, mask=mask, epochs=EPOCHS, batch_size=BATCH_SIZE, history=HISTORY,
    save_every=SAVE_EVERY
)
""")

EARLY = code("""
model = new_model()
best_epoch, early_log = pretrained.train(
    model, early, validation,
    checkpoint_path=EARLY_CHECKPOINT, **settings
)
print("Best epoch:", best_epoch)
pretrained.export(
    os.path.join(OUTPUT, "pretrained_early.pt"),
    model, tokens, mask, HISTORY, LANGUAGE_MODEL
)
del model
torch.cuda.empty_cache()
""")

FULL = code("""
model = new_model()
_, full_log = pretrained.train(
    model, full, None, stop_after=best_epoch,
    checkpoint_path=FULL_CHECKPOINT, **settings
)
pretrained.export(
    os.path.join(OUTPUT, "pretrained.pt"),
    model, tokens, mask, HISTORY, LANGUAGE_MODEL
)
""")

TEST = code("""
import json, zipfile
from mind.metrics import impression_metrics

scorer = pretrained.make_scorer(model, tokens, mask, HISTORY)
metrics = impression_metrics(test, scorer.score(test))
report = {
    "settings": {
        "language_model": LANGUAGE_MODEL, "epochs": EPOCHS, "best_epoch": best_epoch,
        "batch_size": BATCH_SIZE, "history": HISTORY, "quick_trial": QUICK_TRIAL
    },
    "impressions": {
        "early": len(early), "validation": len(validation),
        "full": len(full), "test": len(test)
    },
    "validation_by_epoch": early_log,
    "full_training": full_log,
    "test": {
        name: {
            "mean": float(values.mean()),
            "margin": float(1.96 * values.std(ddof=1) / len(values) ** 0.5)
        }
        for name, values in metrics.items()
    }
}

with open(os.path.join(OUTPUT, "metrics.json"), "w") as f:
    json.dump(report, f, indent=2)

RESULT = os.path.join(OUTPUT, "newssphere_gpu_results.zip")
with zipfile.ZipFile(RESULT, "w", zipfile.ZIP_DEFLATED) as archive:
    for file in ("metrics.json", "pretrained.pt", "pretrained_early.pt"):
        archive.write(os.path.join(OUTPUT, file), file)

# Only needed to continue an interrupted run.
for file in (EARLY_CHECKPOINT, FULL_CHECKPOINT):
    if os.path.exists(file):
        os.remove(file)

print("Test day:")
for name, value in report["test"].items():
    print(f"  {name}: {value['mean']:.4f} +/- {value['margin']:.4f}")
if not QUICK_TRIAL:
    print("For comparison, the model trained on a CPU: auc 0.6627, ndcg@10 0.4105")
print("Bring this file back to the project:", RESULT)
""")


def project_files():
    """
    A cell that writes the project's modules, so that the notebook does
    not depend on anything else.
    """

    files = {
        # The only thing the modules need from the app.
        "backend/__init__.py": "",
        "backend/database.py": (
            "import os\n\nBASE_DIR = os.path.dirname("
            "os.path.dirname(os.path.abspath(__file__)))\n"
        ),
        "mind/__init__.py": ""
    }

    for name in MODULES:
        path = os.path.join(FOLDER, "..", "mind", name + ".py")

        with open(path, encoding="utf-8") as f:
            files[f"mind/{name}.py"] = f.read()

    parts = ["FILES = {}"]

    for name, text in files.items():
        assert "'''" not in text
        parts.append(f"FILES[{name!r}] = r'''{text}'''")

    parts.append("""for name, text in FILES.items():
    path = os.path.join(PROJECT, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)""")

    return code("\n\n".join(parts))


def build():
    cells = [
        INTRO,
        markdown("## 1. Settings"),
        SETTINGS,
        PLATFORM,
        markdown("## 2. Project code\n\nCopied from the project's `mind/` folder."),
        project_files(),
        markdown("## 3. Data"),
        PREPARE,
        LOAD,
        markdown("## 4. Model"),
        MODEL,
        markdown(
            "## 5. Train without the last day\n\nThe last training day "
            "decides how many epochs are best."
        ),
        EARLY,
        markdown("## 6. Train on the whole training period"),
        FULL,
        markdown("## 7. Test on the following day and save the results"),
        TEST
    ]

    return {
        "cells": [
            {
                "cell_type": kind,
                "id": f"cell-{i}",
                "metadata": {},
                "source": text.splitlines(keepends=True),
                **(
                    {"execution_count": None, "outputs": []}
                    if kind == "code" else {}
                )
            }
            for i, (kind, text) in enumerate(cells)
        ],
        "metadata": {
            "accelerator": "GPU",
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {"name": "python"}
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }


def main():
    path = os.path.join(FOLDER, "train_on_gpu.ipynb")

    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(build(), f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
