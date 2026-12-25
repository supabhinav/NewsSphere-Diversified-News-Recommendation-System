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
    "article_text", "pretrained", "blend_study"
]
# Modules from other folders that those need.
OTHER_FILES = [
    "backend/blend.py", "evaluation/__init__.py", "evaluation/metrics.py"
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
5. Keep about 10 GB of Google Drive free. Afterwards, download `newssphere_gpu_results.zip`
   and empty the Drive trash.

Section 5 tries the largest batches and every step on a little data first and prints how long the whole run will
take, so a problem shows up within minutes. Then put the zip file in the project and run
`python -m mind.install_gpu_results newssphere_gpu_results.zip`.

No password or API key is needed.
""")

SETTINGS = code("""
# A pretrained language model from huggingface.co (BERT, RoBERTa or DistilBERT family).
# The site's first model was distilbert-base-uncased with TRAIN_LAYERS = 6, TEXT_TOKENS = 32
# and SUMMARIES = False: test AUC 0.6844. The settings below gave 0.6967
# (0.6857 with EPOCHS = 3), the model in use.
LANGUAGE_MODEL = "roberta-base"
# Only the last layers are fine-tuned. Fewer is faster and needs less memory.
TRAIN_LAYERS = 6
# Read the summary after the headline, up to this many tokens in total.
SUMMARIES = True
TEXT_TOKENS = 64
EPOCHS = 5
BATCH_SIZE = 128
HISTORY = 50

# Number of users, for a quick trial run (for example 1000).
# None uses all the data.
QUICK_TRIAL = None
""")

PLATFORM = code("""
import os, shutil, sys, tempfile
# Must be set before PyTorch is loaded. Leaves fewer gaps in the GPU's memory.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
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
from mind.data import load_hours, load_impressions, load_news, load_training_days

news = load_news()
days = load_training_days()
test = load_impressions("test")
test_hours = load_hours("test")

def some_users(impressions):
    if not QUICK_TRIAL:
        return np.ones(len(impressions), dtype=bool)
    return np.isin(impressions.users, np.unique(impressions.users)[:QUICK_TRIAL])

test_hours = test_hours[some_users(test)]
early, validation, full, test = (
    part.select(some_users(part))
    for part in (days.early, days.validation, days.full, test)
)
for name, part in dict(early=early, validation=validation, full=full, test=test).items():
    print(f"{name}: {len(part):,} impressions")
""")

MODEL = code("""
import transformers
from transformers import AutoModel, AutoTokenizer
from mind import pretrained

print("PyTorch", torch.__version__, "- Transformers", transformers.__version__)

tokenizer = AutoTokenizer.from_pretrained(LANGUAGE_MODEL)
texts = pretrained.article_texts(news, SUMMARIES)
tokens, mask = pretrained.tokenize(tokenizer, texts, TEXT_TOKENS)

def new_model():
    torch.manual_seed(0)
    language_model = AutoModel.from_pretrained(LANGUAGE_MODEL).float()
    pretrained.train_top_layers(language_model, TRAIN_LAYERS)
    return pretrained.PretrainedRecommender(language_model).to(DEVICE)

# A checkpoint is only used again with the same settings.
RUN = "_".join(map(str, (
    LANGUAGE_MODEL.split("/")[-1], TRAIN_LAYERS, TEXT_TOKENS, int(SUMMARIES),
    EPOCHS, BATCH_SIZE, HISTORY
))) + ".pt"
EARLY_CHECKPOINT = os.path.join(OUTPUT, "checkpoint_early_" + RUN)
FULL_CHECKPOINT = os.path.join(OUTPUT, "checkpoint_full_" + RUN)

# Continue from an earlier Kaggle version if its output was added as input.
for folder, _, files in os.walk("/kaggle/input"):
    for file in files:
        target = os.path.join(OUTPUT, file)
        if target in (EARLY_CHECKPOINT, FULL_CHECKPOINT) and not os.path.exists(target):
            print("Using", os.path.join(folder, file))
            shutil.copy(os.path.join(folder, file), target)

settings = dict(
    tokens=tokens, mask=mask, epochs=EPOCHS, batch_size=BATCH_SIZE, history=HISTORY,
    save_every=SAVE_EVERY
)

def export(path, model):
    pretrained.export(
        path, model, tokens, mask, HISTORY, LANGUAGE_MODEL, summaries=SUMMARIES
    )
""")

SELF_TEST = code("""
import time
from mind.data import sample_batches

def count_steps(part):
    return sum(1 for _ in sample_batches(part, BATCH_SIZE, 4, np.random.default_rng(0)))

def memory_test():
    # Batches differ in size, so try the largest ones of the whole run.
    model = new_model().train()
    torch.cuda.reset_peak_memory_stats()
    for part in (early, full):
        users, candidates = pretrained.largest_batch(part, mask, EPOCHS, BATCH_SIZE, HISTORY)
        pretrained.batch_loss(model, part, users, candidates, tokens, mask, HISTORY).backward()
        model.zero_grad()
    # Training also stores two numbers for every weight that it changes.
    extra = sum(8 * p.numel() for p in model.parameters() if p.requires_grad)
    needed = torch.cuda.max_memory_allocated() + extra
    available = torch.cuda.get_device_properties(0).total_memory
    print(f"GPU memory for the largest batch: {needed / 1e9:.1f} of {available / 1e9:.1f} GB")
    assert needed < 0.9 * available, "Too little GPU memory: lower BATCH_SIZE or TRAIN_LAYERS"

def self_test(steps=30):
    # All impressions of some random readers, as in real training.
    clicks = np.bincount(early.groups, early.clicks, minlength=len(early))
    per_reader = np.bincount(early.users, clicks, minlength=len(early.histories))
    order = np.random.default_rng(0).permutation(len(per_reader))
    chosen = order[np.cumsum(per_reader[order]) <= steps * BATCH_SIZE]
    small = early.select(np.isin(early.users, chosen))

    with tempfile.TemporaryDirectory() as folder:
        once = {**settings, "epochs": 1, "checkpoint_path": os.path.join(folder, "check.pt")}
        model = new_model()
        before = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
        _, log = pretrained.train(model, small, None, **once)
        assert np.isfinite(log[0]["loss"]), "The loss is not a number"

        changed = {
            name for name, p in model.named_parameters()
            if not torch.equal(before[name], p.detach().cpu())
        }
        trainable = {name for name, p in model.named_parameters() if p.requires_grad}
        assert changed <= trainable, "A frozen layer has changed"
        assert any(name.startswith("language_model.") for name in changed)
        assert any(name.startswith("user_encoder.") for name in changed)

        # A finished checkpoint is loaded, not trained again.
        again = new_model()
        pretrained.train(again, small, None, **once)
        assert all(
            torch.equal(a, b) for a, b in zip(model.state_dict().values(), again.state_dict().values())
        ), "The checkpoint does not restore the model"
        del again

        # The site loads these files and must get the same article vectors.
        export(os.path.join(folder, "full.pt"), model)
        pretrained.export_site(
            folder, os.path.join(folder, "full.pt"), os.path.join(folder, "vectors.npz"),
            tokenizer, news["news_id"], []
        )
        site, site_tokenizer, saved = pretrained.load_site(folder)
        with np.load(os.path.join(folder, "vectors.npz")) as data:
            expected = torch.from_numpy(data["vectors"][:64].astype(np.float32))
        with torch.no_grad():
            actual = site.encode_news(
                *pretrained.tokenize(site_tokenizer, texts[:64], saved["text_tokens"])
            )
            started = time.time()
            site.encode_news(
                *pretrained.tokenize(site_tokenizer, texts[:1], saved["text_tokens"])
            )
            one = time.time() - started
        closest = torch.nn.functional.cosine_similarity(expected, actual).min().item()
        assert closest > 0.99, f"The site would get other vectors ({closest:.3f})"

    print("Self-test passed.")
    print(f"One article on this machine's CPU: {one * 1000:.0f} ms")
    total = EPOCHS * (count_steps(early) + count_steps(full))
    hours = total * log[0]["seconds_per_step"] / 3600
    print(f"Training everything takes at most about {hours:.1f} hours, plus testing.")

if DEVICE == "cuda":
    memory_test()
self_test()
torch.cuda.empty_cache()
""")

EARLY = code("""
model = new_model()
best_epoch, early_log = pretrained.train(
    model, early, validation,
    checkpoint_path=EARLY_CHECKPOINT, **settings
)
print("Best epoch:", best_epoch)

# The same model trained for 3 epochs has 0.6810 on this day.
best_auc = max(entry["auc"] for entry in early_log)
if not QUICK_TRIAL and best_auc <= 0.6810:
    raise RuntimeError(f"Stopped to save GPU time: validation AUC is only {best_auc:.4f}")

export(os.path.join(OUTPUT, "pretrained_early.pt"), model)
del model
torch.cuda.empty_cache()
""")

FULL = code("""
model = new_model()
_, full_log = pretrained.train(
    model, full, None, stop_after=best_epoch,
    checkpoint_path=FULL_CHECKPOINT, **settings
)
export(os.path.join(OUTPUT, "pretrained.pt"), model)
""")

TEST = code("""
from mind.metrics import impression_metrics

scorer = pretrained.make_scorer(model, tokens, mask, HISTORY)
scores = scorer.score(test)
metrics = impression_metrics(test, scores)
report = {
    "settings": {
        "language_model": LANGUAGE_MODEL, "train_layers": TRAIN_LAYERS,
        "summaries": SUMMARIES, "text_tokens": TEXT_TOKENS,
        "epochs": EPOCHS, "best_epoch": best_epoch,
        "batch_size": BATCH_SIZE, "history": HISTORY, "quick_trial": QUICK_TRIAL
    },
    "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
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

print("Test day:")
for name, value in report["test"].items():
    print(f"  {name}: {value['mean']:.4f} +/- {value['margin']:.4f}")
if not QUICK_TRIAL:
    print("The model it would replace (RoBERTa, 5 epochs): auc 0.6967, ndcg@10 0.4418")
""")

SAVE = code("""
import json, zipfile
from mind import blend_study

SITE = os.path.join(OUTPUT, "site")
os.makedirs(SITE, exist_ok=True)

names, topics = np.unique(news["sub_cat"], return_inverse=True)
blend_report, weights, usual = blend_study.study(
    test, test_hours, scores, scorer.news.numpy(), topics
)
blend_study.save(
    blend_report, weights, usual, names,
    blend_path=os.path.join(SITE, "blend_weights.json"), results_dir=SITE
)
print(blend_study.to_markdown(blend_report))
if not QUICK_TRIAL:
    print("The same with the model it would replace: 0.6893 (past data), 0.7162 (with clicks)")

pretrained.export_site(
    SITE, os.path.join(OUTPUT, "pretrained.pt"), os.path.join(SITE, "vectors.npz"),
    tokenizer, news["news_id"], scores
)
with open(os.path.join(SITE, "metrics.json"), "w") as f:
    json.dump(report, f, indent=2)

RESULT = os.path.join(OUTPUT, "newssphere_gpu_results.zip")
with zipfile.ZipFile(RESULT, "w", zipfile.ZIP_DEFLATED) as archive:
    for folder, _, files in os.walk(SITE):
        for file in files:
            path = os.path.join(folder, file)
            archive.write(path, os.path.relpath(path, SITE))

# Only needed to continue an interrupted run.
for file in (EARLY_CHECKPOINT, FULL_CHECKPOINT):
    if os.path.exists(file):
        os.remove(file)
shutil.rmtree(SITE)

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

    for name in OTHER_FILES:
        with open(os.path.join(FOLDER, "..", *name.split("/")), encoding="utf-8") as f:
            files[name] = f.read()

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
            "## 5. Self-test\n\nTrains for a few steps, saves, loads the result the "
            "way the site does, and estimates the time for the whole run."
        ),
        SELF_TEST,
        markdown(
            "## 6. Train without the last day\n\nThe last training day "
            "decides how many epochs are best."
        ),
        EARLY,
        markdown("## 7. Train on the whole training period"),
        FULL,
        markdown("## 8. Test on the following day"),
        TEST,
        markdown(
            "## 9. Save the results\n\nAlso fits the weights of the signals that the "
            "site adds to the model's score (backend/blend.py) for this model."
        ),
        SAVE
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
