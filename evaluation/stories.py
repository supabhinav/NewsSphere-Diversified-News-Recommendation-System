"""
How well are live articles grouped into stories (backend/stories.py)?

Google News groups the reports of one event from different publishers.
Those groups are the labels:

    python -m evaluation.stories collect    # add today's groups to the data
    python -m evaluation.stories            # choose settings and report

collect can be run on several days to get more and harder examples. The
groups are split in two halves by a hash of their first headline: the
weight and threshold are chosen on one half and reported on the other.

Results: results/stories.json and results/stories.md.
"""

import hashlib
import html
import json
import os
import re
import sys
import urllib.request
import xml.etree.ElementTree as ElementTree

import numpy as np
from sklearn.metrics import adjusted_rand_score, average_precision_score

from backend import stories
from backend.database import BASE_DIR


DATA_PATH = os.path.join(BASE_DIR, "data", "story_clusters.json")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

TOPICS = ["WORLD", "NATION", "BUSINESS", "TECHNOLOGY", "ENTERTAINMENT",
          "SPORTS", "SCIENCE", "HEALTH"]
EDITIONS = [("en-IN", "IN", "IN:en"), ("en-US", "US", "US:en"),
            ("en-GB", "GB", "GB:en")]
FEED = ("https://news.google.com/news/rss/headlines/section/topic/{topic}"
        "?hl={language}&gl={country}&ceid={edition}")

ITEM = re.compile(r"<a [^>]*>(.*?)</a>(?:&nbsp;|\s)*<font[^>]*>(.*?)</font>", re.S)

WEIGHTS = [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
THRESHOLDS = np.round(np.arange(0.05, 0.71, 0.025), 3)


# ============================================================
# COLLECT
# ============================================================

def parse_groups(content, topic):
    groups = []

    for item in ElementTree.fromstring(content).iter("item"):
        reports = [
            {"title": html.unescape(title).strip(),
             "publisher": html.unescape(publisher).strip()}
            for title, publisher in ITEM.findall(item.findtext("description") or "")
        ]
        reports = list({r["title"]: r for r in reports if r["title"]}.values())

        if len(reports) >= 2:
            groups.append({
                "topic": topic,
                "date": item.findtext("pubDate"),
                "reports": reports,
            })

    return groups


def collect():
    try:
        with open(DATA_PATH, encoding="utf-8") as f:
            groups = json.load(f)
    except FileNotFoundError:
        groups = []

    known = {group["reports"][0]["title"] for group in groups}
    added = 0

    for language, country, edition in EDITIONS:
        for topic in TOPICS:
            url = FEED.format(topic=topic, language=language,
                              country=country, edition=edition)
            request = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0"}
            )

            try:
                with urllib.request.urlopen(request, timeout=20) as response:
                    found = parse_groups(response.read(), topic)
            except Exception as e:
                print(f"{edition} {topic}: {e}")
                continue

            for group in found:
                if group["reports"][0]["title"] not in known:
                    known.add(group["reports"][0]["title"])
                    groups.append(group)
                    added += 1

    with open(DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(groups, f, indent=1, ensure_ascii=False)

    print(f"Added {added} groups, {len(groups)} in all")


# ============================================================
# EVALUATE
# ============================================================

def flatten(groups):
    titles, labels, categories = [], [], []

    for number, group in enumerate(groups):
        for report in group["reports"]:
            titles.append(report["title"])
            labels.append(number)
            categories.append(group["topic"])

    return titles, np.array(labels), categories


def model_vectors(titles, categories):
    """
    The app's article vectors (the language model's, or the word model's).
    """

    from backend import neural

    recommender = neural.recommender()

    if recommender is None:
        return None, "none"

    vectors = np.stack([
        recommender.story_vector(None, {"Title": title, "Category": category})
        for title, category in zip(titles, categories)
    ])
    return vectors, recommender.name


def pair_scores(similar, labels):
    """
    Similarity and label of every pair of headlines.
    """

    upper = np.triu_indices(len(labels), k=1)
    same = (labels[:, None] == labels[None, :])[upper]
    return similar[upper], same


def clustering_scores(similar, labels, threshold):
    predicted = stories.group(similar, threshold=threshold)
    scores, same = pair_scores(np.equal.outer(predicted, predicted).astype(float), labels)
    grouped = scores > 0
    true_positive = np.sum(grouped & same)
    precision = true_positive / max(grouped.sum(), 1)
    recall = true_positive / max(same.sum(), 1)

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(2 * precision * recall / max(precision + recall, 1e-9)),
        "ari": float(adjusted_rand_score(labels, predicted)),
        "stories": int(len(np.unique(predicted))),
    }


def half(group):
    digest = hashlib.md5(group["reports"][0]["title"].encode()).digest()
    return digest[0] % 2


def evaluate():
    with open(DATA_PATH, encoding="utf-8") as f:
        groups = json.load(f)

    splits = {
        "validation": [g for g in groups if half(g) == 0],
        "test": [g for g in groups if half(g) == 1],
    }
    prepared = {}

    for name, part in splits.items():
        titles, labels, categories = flatten(part)
        vectors, model = model_vectors(titles, categories)
        prepared[name] = (titles, labels, vectors)
        print(f"{name}: {len(part)} groups, {len(titles)} headlines", flush=True)

    # Choose the weight and threshold by clustering F1 on validation.
    titles, labels, vectors = prepared["validation"]
    text = stories.text_similarity(titles)
    model_similar = stories.vector_similarity(vectors) if vectors is not None else None
    best = None

    for weight in WEIGHTS if model_similar is not None else [1.0]:
        similar = text if weight == 1.0 else weight * text + (1 - weight) * model_similar

        for threshold in THRESHOLDS:
            f1 = clustering_scores(similar, labels, threshold)["f1"]

            if best is None or f1 > best[0]:
                best = (f1, weight, float(threshold))

    _, weight, threshold = best
    print(f"Chosen: text weight {weight}, threshold {threshold}")

    # Report every method on test, each with its own best validation threshold.
    titles, labels, vectors = prepared["test"]
    test_text = stories.text_similarity(titles)
    test_model = stories.vector_similarity(vectors) if vectors is not None else None
    methods = {"Words (TF-IDF)": 1.0, f"Article vectors ({model})": 0.0,
               "Both (chosen)": weight,
               "Both (used by the site)": stories.TEXT_WEIGHT}
    report = {"model": model, "weight": weight, "threshold": threshold,
              "groups": {k: len(v) for k, v in splits.items()},
              "headlines": {k: len(v[0]) for k, v in prepared.items()},
              "methods": {}}

    for label, method_weight in methods.items():
        if method_weight < 1.0 and test_model is None:
            continue

        def mix(text_part, model_part):
            if method_weight == 1.0:
                return text_part
            if method_weight == 0.0:
                return model_part
            return method_weight * text_part + (1 - method_weight) * model_part

        validation_similar = mix(text, model_similar)
        method_threshold = stories.THRESHOLD if label == "Both (used by the site)" else max(
            THRESHOLDS,
            key=lambda t: clustering_scores(validation_similar, prepared["validation"][1], t)["f1"]
        )
        similar = mix(test_text, test_model)
        scores, same = pair_scores(similar, labels)
        report["methods"][label] = {
            "average_precision": float(average_precision_score(same, scores)),
            "threshold": float(method_threshold),
            **clustering_scores(similar, labels, method_threshold),
        }

    lines = [
        "# Grouping live articles into stories",
        "",
        "Labels: Google News's own groups of reports of one event by different "
        f"publishers. Settings chosen on {report['groups']['validation']} groups "
        f"({report['headlines']['validation']} headlines), reported on the other "
        f"{report['groups']['test']} groups ({report['headlines']['test']} headlines), "
        "all clustered together.",
        "",
        "| Similarity | Pair average precision | Precision | Recall | F1 | Adjusted Rand |",
        "|---|---|---|---|---|---|",
    ]

    for label, row in report["methods"].items():
        lines.append(
            f"| {label} | {row['average_precision']:.3f} | {row['precision']:.3f} | "
            f"{row['recall']:.3f} | {row['f1']:.3f} | {row['ari']:.3f} |"
        )

    lines += [
        "",
        f"Chosen: text weight {weight}, threshold {threshold}. Used by the site: "
        f"{stories.TEXT_WEIGHT} and {stories.THRESHOLD} (TEXT_WEIGHT and THRESHOLD in "
        "backend/stories.py); see there if they differ.",
        "Precision, recall and F1 are over pairs of headlines: is a pair put in "
        "the same story exactly when Google News put it in the same group?",
    ]

    os.makedirs(RESULTS_DIR, exist_ok=True)

    with open(os.path.join(RESULTS_DIR, "stories.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    with open(os.path.join(RESULTS_DIR, "stories.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1:] == ["collect"]:
        collect()
    else:
        evaluate()
