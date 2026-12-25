"""
Grouping and search for Hindi news.

Labels as in evaluation/stories.py: Google News's own groups of reports
of one event, here from its Hindi edition (hi-IN).

    python -m evaluation.hindi collect    # add today's Hindi groups
    python -m evaluation.hindi            # report

Compares splitting headlines into words with scikit-learn's default
pattern, which cuts Hindi words at their vowel signs, and with
language.TOKEN_PATTERN, which the app uses. Words only: the app's
article vectors are English.

Results: results/hindi.json and results/hindi.md.
"""

import json
import os
import sys
import urllib.request

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score

from backend import language

from .stories import (
    FEED, RESULTS_DIR, THRESHOLDS, TOPICS, clustering_scores, flatten, half,
    pair_scores, parse_groups,
)
from backend.database import BASE_DIR
from backend.stories import HINDI_THRESHOLD

DATA_PATH = os.path.join(BASE_DIR, "data", "story_clusters_hi.json")
EDITION = ("hi", "IN", "IN:hi")

USED = "Hindi-aware pattern (used)"
TOKENIZERS = {
    "Default pattern (cuts Hindi words)": {"token_pattern": r"(?u)\b\w\w+\b"},
    USED: {"token_pattern": language.TOKEN_PATTERN,
           "stop_words": language.STOP_WORDS},
}


def collect():
    try:
        with open(DATA_PATH, encoding="utf-8") as f:
            groups = json.load(f)
    except FileNotFoundError:
        groups = []

    known = {group["reports"][0]["title"] for group in groups}
    added = 0
    hl, country, edition = EDITION

    for topic in TOPICS:
        url = FEED.format(topic=topic, language=hl, country=country, edition=edition)
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})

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


def similarity(titles, options):
    vectors = TfidfVectorizer(sublinear_tf=True, **options).fit_transform(titles)
    return (vectors @ vectors.T).toarray()


def retrieval(groups, options, k=6):
    """
    One held-out headline per group as the query, as evaluation/search.py.
    """

    stories = [" ".join(r["title"] for r in g["reports"][1:]) for g in groups]
    queries = [g["reports"][0]["title"] for g in groups]
    vectorizer = TfidfVectorizer(sublinear_tf=True, **options)
    matrix = vectorizer.fit_transform(stories)
    scores = (vectorizer.transform(queries) @ matrix.T).toarray()
    ranks = np.array([int(np.sum(row > row[i])) + 1 for i, row in enumerate(scores)])

    return {"recall@1": float(np.mean(ranks <= 1)), f"recall@{k}": float(np.mean(ranks <= k))}


def evaluate():
    with open(DATA_PATH, encoding="utf-8") as f:
        groups = json.load(f)

    hindi = [g for g in groups if language.detect(g["reports"][0]["title"]) == "hi"]
    validation = [g for g in hindi if half(g) == 0]
    test = [g for g in hindi if half(g) == 1]
    report = {"groups": {"validation": len(validation), "test": len(test)}, "methods": {}}

    for name, options in TOKENIZERS.items():
        titles, labels, _ = flatten(validation)
        similar = similarity(titles, options)
        threshold = max(THRESHOLDS, key=lambda t: clustering_scores(similar, labels, t)["f1"])

        titles, labels, _ = flatten(test)
        similar = similarity(titles, options)
        scores, same = pair_scores(similar, labels)
        report["methods"][name] = {
            "threshold": float(threshold),
            "average_precision": float(average_precision_score(same, scores)),
            **clustering_scores(similar, labels, threshold),
            **retrieval(test, options),
        }

        if name == USED:
            report["site"] = {
                "threshold": HINDI_THRESHOLD,
                **clustering_scores(similar, labels, HINDI_THRESHOLD),
            }

        report["headlines"] = len(titles)

    lines = [
        "# Hindi news: grouping and search",
        "",
        f"Labels: Google News Hindi edition groups. Threshold chosen on "
        f"{len(validation)} groups, reported on the other {len(test)} "
        f"({report['headlines']} headlines). Words only (TF-IDF).",
        "",
        "| Word splitting | Pair average precision | F1 | Adjusted Rand | Search Recall@1 | Search Recall@6 |",
        "|---|---|---|---|---|---|",
    ]

    for name, row in report["methods"].items():
        lines.append(
            f"| {name} | {row['average_precision']:.3f} | {row['f1']:.3f} | "
            f"{row['ari']:.3f} | {row['recall@1']:.3f} | {row['recall@6']:.3f} |"
        )

    site = report["site"]
    lines += [
        "",
        f"The site uses the threshold {site['threshold']} instead of "
        f"{report['methods'][USED]['threshold']}: F1 {site['f1']:.3f}, precision "
        f"{site['precision']:.3f}, recall {site['recall']:.3f}. Every labelled headline belongs "
        "to a group; in the live feed most do not, and a lower threshold joins unrelated ones.",
    ]

    os.makedirs(RESULTS_DIR, exist_ok=True)

    with open(os.path.join(RESULTS_DIR, "hindi.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    with open(os.path.join(RESULTS_DIR, "hindi.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1:] == ["collect"]:
        collect()
    else:
        evaluate()
