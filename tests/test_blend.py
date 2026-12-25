"""
The signals added to the neural model's score (backend/blend.py).
"""

import numpy as np
import pytest

from backend import blend, catalogue, neural, recommend, user_store
from mind import blend_study
from mind.data import Impressions
from mind.metrics import impression_metrics
from tests.test_app import client, ids_of, make_live, refresh  # noqa: F401

WEIGHTS = {"model": 1.0, "match": 1.0, "topic": 0.5, "clicks": 1.0}


def test_match_looks_at_the_closest_read_article():
    history = np.array([[1.0, 0.0], [0.0, 1.0]])
    close, between = blend.match(np.array([[1.0, 0.0], [0.7071, 0.7071]]), history)

    # The average of the history would prefer the one in between.
    assert close > between
    assert close == pytest.approx(1.0, abs=1e-3)


def test_topic_and_clicks_are_neutral_without_evidence():
    assert blend.clicks(0, 0) == 0
    assert blend.clicks(3, 1) > 0 > blend.clicks(0, 2)
    # One click on a quiet site moves the score less than many.
    assert blend.clicks(1, 0.1) < blend.clicks(30, 3)

    assert blend.topic(1, 10, 0.1) == pytest.approx(0)
    assert blend.topic(5, 10, 0.1) > 0 > blend.topic(0, 10, 0.1)


def test_missing_weights_leave_the_model_alone(tmp_path):
    assert blend.Blend.load(tmp_path / "none.json") is None


def test_shipped_weights_are_usable():
    shipped = blend.Blend.load()

    assert set(shipped.weights) == set(blend.SIGNALS)
    assert all(weight > 0 for weight in shipped.weights.values())
    assert sum(shipped.usual.values()) == pytest.approx(1, abs=0.01)
    assert {sub for _, sub in neural.LIVE_CATEGORIES.values()} <= set(shipped.usual)


def make_impressions(rng, n=400):
    """Readers of one topic each; article 0 is a hit that everyone opens."""

    histories = [rng.choice(np.arange(20, 40) * 2 + u % 2, 5) for u in range(n)]
    candidates = np.array([
        [rng.integers(1, 10) * 2 + u % 2, 0 if u % 5 == 0 else rng.integers(1, 10) * 2 + 1 - u % 2]
        for u in range(n)
    ])
    clicked = np.where(candidates[:, 1:] == 0, [[0, 1]], [[1, 0]])

    return Impressions(
        candidates.ravel(), clicked.ravel(), np.arange(0, 2 * n + 1, 2), np.arange(n), histories
    ), np.arange(n) * 24 // n


def test_clicks_only_come_from_earlier_hours():
    impressions = Impressions(
        np.array([7, 1, 7, 1, 7, 1]), np.array([1, 0, 1, 0, 0, 1]), np.array([0, 2, 4, 6]),
        np.arange(3), [np.array([1])] * 3
    )
    hours = np.array([3, 3, 5])

    before = blend_study.earlier_hours(impressions, hours, impressions.clicks)
    # Nothing in the same hour, not even from the other reader.
    assert before.tolist() == [0, 0, 0, 0, 2, 0]
    late = blend_study.earlier_hours(impressions, hours, impressions.clicks, delay=2)
    assert late.tolist() == [0] * 6
    # A click in the evaluated list never changes that list's own signal.
    changed = impressions.clicks.copy()
    changed[4:] = [1, 0]
    assert blend_study.earlier_hours(impressions, hours, changed)[4:].tolist() == [2, 0]


def test_study_finds_the_useful_signals():
    rng = np.random.default_rng(0)
    impressions, hours = make_impressions(rng)
    topics = np.arange(80) % 2
    vectors = np.eye(2)[topics] + rng.normal(0, 0.1, (80, 2))
    scores = rng.normal(size=len(impressions.candidates))  # A useless model.

    report, weights, usual = blend_study.study(impressions, hours, scores, vectors, topics)
    auc = {key: entry["auc"]["mean"] for key, entry in report["variants"].items()}

    assert auc["model"] == pytest.approx(0.5, abs=0.1)
    assert auc["history"] > 0.75
    assert auc["site"] > auc["history"] + 0.05
    assert weights["clicks"] > 0
    assert "+ match and topic" in blend_study.to_markdown(report)

    # The class used by the site gives the same order as the study.
    signals = blend_study.build_signals(impressions, hours, scores, vectors, topics, usual)
    expected = sum(weights[name] * signals[name] for name in blend.SIGNALS)
    site = blend.Blend(weights, dict(enumerate(usual)))
    articles = blend.unit(vectors, vectors.mean(axis=0))
    expect = blend_study.expected_clicks(impressions)
    before = [
        blend_study.earlier_hours(impressions, hours, values)
        for values in (impressions.clicks, expect)
    ]

    for i in (0, 57, 399):
        part = slice(impressions.offsets[i], impressions.offsets[i + 1])
        shown, history = impressions.candidates[part], impressions.histories[i]
        assert site.score(
            scores[part], articles[shown], topics[shown].tolist(), articles[history],
            topics[history].tolist(), np.column_stack([values[part] for values in before])
        ) == pytest.approx(expected[part], abs=1e-5)

    assert impression_metrics(impressions, expected)["auc"].mean() > 0.8


# ------------------------------------------------------------
# On the site
# ------------------------------------------------------------

class AverageModel:
    """Stands in for PyTorch: the user vector is the mean of the history."""

    def __init__(self, vectors, blended):
        self.recommender = neural.NeuralRecommender(
            None, lambda category, sub, title: vectors[0], 50,
            [f"N{i}" for i in range(len(vectors))], vectors, blend=blended
        )
        self.recommender.user_vector = lambda history: np.mean(history, axis=0)


@pytest.fixture
def site(client, monkeypatch):  # noqa: F811
    def start(blended):
        vectors = np.eye(3)[np.arange(60) % 3] + np.random.default_rng(0).normal(0, 0.05, (60, 3))
        model = AverageModel(vectors.astype(np.float32), blended).recommender
        monkeypatch.setattr(neural, "recommender", lambda: model)
        monkeypatch.setattr(recommend, "_recent_clicks", (float("-inf"), {}))
        return model

    return start


def picks(user="U1", count=10):
    return [i for i, _ in recommend.neural_recommendations(
        neural.recommender(), user, catalogue.current_live_news(), count, min_live=0
    )]


def test_recent_clicks_move_an_article_up(site):
    site(blend.Blend(WEIGHTS, {"newsus": 1.0}))
    before = picks()
    target = before[-1]

    for reader in range(30):
        user_store.log_impressions(f"r{reader}", [(target, "model"), ("N50", "model")])
        user_store.add_click(f"r{reader}", target)

    # The numbers are kept for a minute, then read again.
    assert picks() == before
    recommend._recent_clicks = (float("-inf"), {})
    assert picks()[0] == target


def test_blend_keeps_the_rules_of_the_list(site, monkeypatch):
    site(blend.Blend(WEIGHTS, {"newsus": 1.0}))
    assert refresh(monkeypatch, make_live(
        [("s1", "SPORTS"), ("t1", "TECH")], str(np.datetime64("now")) + "+00:00"
    ))

    recommended = ids_of(recommend.get_recommended_news("U1", 10))
    assert len(set(recommended)) == 10
    assert not {"N0", "N3"} & set(recommended)
    assert {"s1", "t1"} <= set(recommended)
    assert recommend.get_recommended_news("nobody") == []


def test_topic_readers_do_not_use_the_history_signals(site, monkeypatch):
    seen = []
    blended = blend.Blend(WEIGHTS, {"newsus": 1.0})
    score = blended.score
    monkeypatch.setattr(
        blended, "score", lambda *args: seen.append(len(args[3])) or score(*args)
    )
    site(blended)
    monkeypatch.setattr(recommend, "seed_history", lambda topics: ["N0", "N3"])

    assert picks("new")
    assert set(seen) == {0}
    seen.clear()
    assert picks("U2")
    assert set(seen) == {3}
