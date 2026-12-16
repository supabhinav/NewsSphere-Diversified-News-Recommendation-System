import numpy as np
import pytest

from backend.content_based import ArticleIndex
from evaluation import run as runner
from evaluation.metrics import (
    intra_list_diversity,
    novelty,
    ranking_metrics
)
from evaluation.models import MODELS
from evaluation.split import leave_one_out


class FakeData:
    """
    Two groups of users who each read only their own group's articles.
    """

    def __init__(self):
        rng = np.random.default_rng(0)
        ids = [f"N{i}" for i in range(40)]
        vectors = np.array([np.eye(2)[i % 2] for i in range(40)])
        vectors = vectors + rng.normal(0, 0.1, vectors.shape)

        self.index = ArticleIndex(ids, vectors)
        self.categories = {
            news_id: "AB"[i % 2] for i, news_id in enumerate(ids)
        }
        self.histories = {
            f"U{u}": [
                f"N{2 * i + u % 2}"
                for i in rng.permutation(20)[:12]
            ]
            for u in range(60)
        }

    def profile(self, history):
        return np.mean([self.index.vector(i) for i in history], axis=0), 1


def test_split_hides_the_right_article():
    histories = {"long": list("abcdefgh"), "short": list("abc")}

    test = leave_one_out(histories, "test")
    validation = leave_one_out(histories, "validation")

    assert test.targets == {"long": "h"}
    assert test.train == {"long": list("abcdefg"), "short": list("abc")}

    # The test article must not appear anywhere in the validation split.
    assert validation.targets == {"long": "g"}
    assert validation.train["long"] == list("abcdef")


def test_split_sample_is_repeatable():
    histories = {f"U{i}": list("abcdefgh") for i in range(50)}

    first = leave_one_out(histories, "test", n_users=10, seed=1)
    second = leave_one_out(histories, "test", n_users=10, seed=1)

    assert len(first.targets) == 10
    assert first.targets == second.targets
    assert len(first.train) == 50


def test_ranking_metrics():
    ids = [str(i) for i in range(10)]

    first = ranking_metrics(ids, "0")
    assert set(first.values()) == {1.0}

    seventh = ranking_metrics(ids, "6")
    assert seventh["recall@5"] == seventh["ndcg@5"] == 0.0
    assert seventh["recall@10"] == 1.0
    assert seventh["ndcg@10"] == pytest.approx(1 / 3)
    assert seventh["mrr@10"] == pytest.approx(1 / 7)

    assert set(ranking_metrics(ids, "missing").values()) == {0.0}


def test_diversity_and_novelty():
    assert intra_list_diversity(np.eye(3)) == pytest.approx(1.0)
    assert intra_list_diversity(np.ones((3, 1))) == pytest.approx(0.0)
    assert novelty(["rare"], {"rare": 0}, 7) == pytest.approx(3.0)
    assert novelty(["common"], {"common": 7}, 7) == pytest.approx(0.0)


def test_models_learn_the_groups():
    report = runner.run(FakeData(), "test", list(MODELS))
    models = report["models"]

    assert report["users"] == 60

    # Articles outside the user's group are never correct, so models
    # that find the group must clearly beat random.
    for name in ("content", "collaborative", "als", "hybrid"):
        assert (
            models[name]["recall@10"]["mean"]
            > models["random"]["recall@10"]["mean"] + 0.2
        )

    assert "difference" not in models["hybrid"]["ndcg@10"]
    assert "| als |" in runner.to_markdown(report)
