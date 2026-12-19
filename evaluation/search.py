"""
How well does news search (backend/news_search.py) find the right story?

Uses the Google News groups from evaluation/stories.py. Each group is
one story; one of its headlines, held out, is the query. A hit is when
the group is among the first k results. k = 6 is what the assistant
reads (assistant.SOURCES).

    python -m evaluation.search

Results: results/search.json and results/search.md.
"""

import json
import os
from types import SimpleNamespace

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from backend import news_search

from .stories import DATA_PATH, RESULTS_DIR

CUTOFFS = (1, 3, 6)


def story_of(group, skip):
    articles = [
        {"News_ID": str(i), "Title": r["title"], "Publisher": r["publisher"]}
        for i, r in enumerate(group["reports"]) if i != skip
    ]
    return SimpleNamespace(articles=articles, last=None, publishers=["x"])


def evaluate(ngram_range):
    with open(DATA_PATH, encoding="utf-8") as f:
        groups = json.load(f)

    stories = [story_of(group, skip=0) for group in groups]
    queries = [group["reports"][0]["title"] for group in groups]

    vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True,
                                 ngram_range=ngram_range)
    matrix = vectorizer.fit_transform(news_search.story_text(s) for s in stories)
    scores = (vectorizer.transform(queries) @ matrix.T).toarray()
    ranks = np.array([
        int(np.sum(row > row[i])) + 1 for i, row in enumerate(scores)
    ])

    return {
        **{f"recall@{k}": float(np.mean(ranks <= k)) for k in CUTOFFS},
        "mrr": float(np.mean(1 / ranks)),
        "queries": len(queries),
        "stories": len(stories),
    }


def main():
    report = {
        "words (used)": evaluate((1, 1)),
        "words and word pairs": evaluate((1, 2)),
    }
    lines = [
        "# Finding the right story",
        "",
        f"{report['words (used)']['queries']} queries: one held-out headline of each Google News "
        f"group, searched among all {report['words (used)']['stories']} groups.",
        "",
        "| Index | Recall@1 | Recall@3 | Recall@6 | MRR |",
        "|---|---|---|---|---|",
    ]

    for name, row in report.items():
        lines.append(
            f"| {name} | {row['recall@1']:.3f} | {row['recall@3']:.3f} | "
            f"{row['recall@6']:.3f} | {row['mrr']:.3f} |"
        )

    os.makedirs(RESULTS_DIR, exist_ok=True)

    with open(os.path.join(RESULTS_DIR, "search.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    with open(os.path.join(RESULTS_DIR, "search.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
