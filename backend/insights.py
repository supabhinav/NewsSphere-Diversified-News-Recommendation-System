"""
Numbers for the insights page: offline results from results/mind and
what is happening on the site.
"""

import json
import os
import threading
import time
from collections import defaultdict, deque

import numpy as np

from . import user_store


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

RESULTS_DIR = os.path.join(BASE_DIR, "results", "mind")

# Names in results/mind/test.json, in the order shown.
MODELS = [
    ("random", "Random"),
    ("popularity", "Popularity"),
    ("content", "Content (embeddings)"),
    ("als", "Matrix factorisation (ALS)"),
    ("hybrid", "Previous app hybrid"),
    ("neural", "Neural (self-attention)"),
    ("ranker", "Neural + LightGBM ranker"),
]

COLD_START = [
    ("popularity", "Popularity"),
    ("topic_popularity", "Popularity in chosen topics"),
    ("neural_seeded", "Neural, seeded from topics (used)"),
    ("neural_1", "Neural, 1 real click"),
    ("neural_3", "Neural, 3 real clicks"),
    ("neural_10", "Neural, 10 real clicks"),
    ("neural_all", "Neural, full history"),
]

SOURCES = [
    ("model", "Personal model"),
    ("topics", "Chosen topics (new readers)"),
    ("about", "About me (new readers)"),
    ("explore", "Exploration"),
]


def _read(name):
    try:
        with open(os.path.join(RESULTS_DIR, name + ".json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def offline_results():
    test = _read("test") or {}
    models = test.get("models", {})
    cold = (_read("cold_start") or {}).get("methods", {})

    pretrained = _read("pretrained") or {}
    extra = [
        {
            "name": label.format(pretrained.get("language_model")),
            "auc": pretrained[key]["auc"]["mean"],
            "auc_margin": pretrained[key]["auc"]["margin"],
            "ndcg": pretrained[key]["ndcg@10"]["mean"],
        }
        for key, label in (
            ("pretrained", "Neural, {} (GPU, used by the site)"),
            ("pretrained_ranker", "Neural, {} + LightGBM ranker"),
        )
        if key in pretrained
    ]

    return {
        "impressions": test.get("impressions"),
        "models": [
            {
                "name": label,
                "auc": models[key]["auc"]["mean"],
                "auc_margin": models[key]["auc"]["margin"],
                "ndcg": models[key]["ndcg@10"]["mean"],
            }
            for key, label in MODELS if key in models
        ] + extra,
        "cold_start": [
            {"name": label, "auc": cold[key]["auc"], "auc_margin": cold[key]["margin"]}
            for key, label in COLD_START if key in cold
        ],
        "diversity_chart": os.path.exists(
            os.path.join(RESULTS_DIR, "diversity.png")
        ),
    }


def online_results():
    outcomes = user_store.source_outcomes()

    return {
        **user_store.activity(),
        "sources": [
            {
                "name": label,
                "shown": outcomes.get(key, (0, 0))[0],
                "clicked": outcomes.get(key, (0, 0))[1],
                "rate": (
                    outcomes[key][1] / outcomes[key][0]
                    if outcomes.get(key, (0, 0))[0] else None
                ),
            }
            for key, label in SOURCES
        ],
    }


class Timings:
    """
    Response times of the last `keep` requests of every page.
    """

    def __init__(self, keep=500):
        self.times = defaultdict(lambda: deque(maxlen=keep))
        self.lock = threading.Lock()
        self.started = time.time()

    def add(self, endpoint, seconds):
        with self.lock:
            self.times[endpoint].append(seconds)

    def summary(self):
        with self.lock:
            return [
                {
                    "page": endpoint,
                    "requests": len(values),
                    "median_ms": 1000 * float(np.median(values)),
                    "p95_ms": 1000 * float(np.percentile(values, 95)),
                }
                for endpoint, values in sorted(self.times.items())
            ]
