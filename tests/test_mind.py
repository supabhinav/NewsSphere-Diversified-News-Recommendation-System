import numpy as np
import pytest

from mind.data import Impressions
from mind.metrics import impression_metrics


def make_impressions(groups, histories=None):
    """groups: list of click lists, one per impression."""
    sizes = [len(group) for group in groups]
    return Impressions(
        np.arange(sum(sizes)),
        np.concatenate(groups),
        np.append(0, np.cumsum(sizes)),
        np.arange(len(groups)),
        histories or [np.array([0])] * len(groups)
    )


def test_metrics_by_hand():
    impressions = make_impressions([[0, 1, 0, 0], [1, 0]])
    # Clicked article is second of four, then first of two.
    values = impression_metrics(
        impressions, np.array([0.9, 0.8, 0.1, 0.2, 5.0, 1.0])
    )

    assert values["auc"] == pytest.approx([2 / 3, 1.0])
    assert values["mrr"] == pytest.approx([0.5, 1.0])
    assert values["ndcg@5"] == pytest.approx([1 / np.log2(3), 1.0])


def test_metrics_match_sklearn():
    from sklearn.metrics import ndcg_score, roc_auc_score

    rng = np.random.default_rng(0)
    groups = [
        np.append([0, 1], rng.integers(0, 2, rng.integers(1, 30)))
        for _ in range(50)
    ]
    impressions = make_impressions(groups)
    scores = rng.random(len(impressions.candidates))
    parts = np.split(scores, impressions.offsets[1:-1])
    values = impression_metrics(impressions, scores)

    assert values["auc"] == pytest.approx(
        [roc_auc_score(g, s) for g, s in zip(groups, parts)]
    )
    assert values["ndcg@10"] == pytest.approx(
        [ndcg_score([g], [s], k=10) for g, s in zip(groups, parts)]
    )


def test_equal_scores_are_chance_level():
    impressions = make_impressions([[1, 0, 0, 0]] * 4000)
    auc = impression_metrics(impressions, np.zeros(16000))["auc"].mean()
    assert auc == pytest.approx(0.5, abs=0.03)


def test_time_order_is_recovered():
    from mind.time_order import impression_times

    # Articles stay online for a while, so nearby impressions share some.
    rng = np.random.default_rng(0)
    n, size = 3000, 8
    shuffled = rng.permutation(n)
    candidates = np.concatenate([
        t // 30 + rng.choice(20, size, replace=False) for t in shuffled
    ])
    train = Impressions(
        candidates, np.zeros(n * size), np.arange(0, n * size + 1, size),
        np.zeros(n, dtype=int), [np.array([0])]
    )
    test = make_impressions([[1, 0]])
    test.candidates = np.arange(110, 120)

    times = impression_times(train, test)
    correlation = np.corrcoef(
        np.argsort(np.argsort(times)), shuffled
    )[0, 1]
    assert correlation > 0.95


def test_take_keeps_impressions_together():
    impressions = make_impressions([[1, 0, 0], [0, 1], [1, 0, 0, 0]])
    ordered = impressions.take(np.array([1, 2, 0]))

    assert ordered.users.tolist() == [1, 2, 0]
    assert ordered.candidates.tolist() == [3, 4, 5, 6, 7, 8, 0, 1, 2]
    assert ordered.clicks.tolist() == [0, 1, 1, 0, 0, 0, 1, 0, 0]
    assert ordered.offsets.tolist() == [0, 2, 6, 9]


def test_neural_model_learns():
    import pandas as pd

    from mind import train as training
    from mind.model import NeuralScorer, encode_all_news

    rng = np.random.default_rng(0)
    topics = ["tennis racket court", "stock market shares"]
    news = pd.DataFrame([
        {
            "cat": "news", "sub_cat": "news",
            "abstract": " ".join(f"filler{j}" for j in rng.integers(0, 40, 9)),
            "title": topics[i % 2] + " word" * (i % 5)
        }
        for i in range(60)
    ])

    # Every user reads and clicks one topic only.
    histories = [
        rng.choice(30, 4, replace=False) * 2 + u % 2 for u in range(200)
    ]
    histories[0] = np.array([], dtype=np.int64)
    candidates = np.array([
        [rng.integers(30) * 2 + u % 2, rng.integers(30) * 2 + 1 - u % 2]
        for u in range(200)
    ]).ravel()
    impressions = Impressions(
        candidates, np.tile([1, 0], 200), np.arange(0, 401, 2),
        np.arange(200), histories
    )

    model, vocabulary, tokens, _ = training.train(
        impressions, impressions, news,
        epochs=6, batch_size=16, size=20, learning_rate=3e-3
    )
    scores = NeuralScorer(model, tokens, 50).score(impressions)
    assert impression_metrics(impressions, scores)["auc"].mean() > 0.9

    # An article's vector must not depend on what it is batched with.
    together = encode_all_news(model, tokens).numpy()
    alone = encode_all_news(model, tokens[7:8]).numpy()
    assert together[7] == pytest.approx(alone[0], abs=1e-4)


def test_dpp_and_mmr_prefer_different_articles():
    from mind.diversity import dpp, mmr

    # Two near copies, then a less relevant but different article.
    vectors = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    relevance = np.array([1.0, 0.9, 0.5])

    for method in (mmr, dpp):
        assert method(relevance, vectors, 0.6)[:2] == [0, 2]
        assert sorted(method(relevance, vectors, 0.6)) in (
            [0, 1, 2], [0, 2]
        )

    assert mmr(relevance, vectors, 0.0) == [0, 1, 2]


def test_re_rank_returns_valid_scores():
    from mind.diversity import dpp, mmr, re_rank

    rng = np.random.default_rng(0)
    impressions = make_impressions([[1] + [0] * 29, [0, 1, 0]])
    vectors = rng.normal(size=(33, 8))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    scores = rng.random(33)

    for method in (mmr, dpp):
        unchanged, _ = re_rank(
            impressions, scores, vectors, method, np.zeros(2)
        )
        assert (
            impression_metrics(impressions, unchanged)["auc"]
            == impression_metrics(impressions, scores)["auc"]
        ).all()

        changed, tops = re_rank(
            impressions, scores, vectors, method, np.full(2, 0.5)
        )
        assert sorted(changed[:30]) == list(range(-29, 1))
        assert len(set(tops[0].tolist())) == 10
        assert tops[0][0] == np.argmax(scores[:30])


def test_gpu_notebook_is_up_to_date():
    import json
    import os

    from notebooks import build

    path = os.path.join(build.FOLDER, "train_on_gpu.ipynb")

    with open(path, encoding="utf-8") as f:
        assert json.load(f) == build.build(), (
            "Run: python -m notebooks.build"
        )
