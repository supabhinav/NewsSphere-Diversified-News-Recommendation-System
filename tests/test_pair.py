"""
Two models used together (backend/neural.py, mind/pair_models.py).
"""

import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from backend import insights, neural
from mind import pair_models
from mind.metrics import impression_metrics
from tests.test_blend import make_impressions


def make_pair(read, blend=None):
    def encoder(number, width):
        def encode(texts):
            read[number].extend(texts)
            return np.array([[len(text)] * width for _, _, text in texts], dtype=np.float32)
        return encode

    rng = np.random.default_rng(0)
    return neural.PairRecommender(
        (None, None), (encoder(0, 2), encoder(1, 3)),
        ({"language_model": "a", "history": 5},
         {"language_model": "b", "history": 5, "summaries": True}),
        np.array(["N1", "N2"]), (rng.normal(size=(2, 2)), rng.normal(size=(2, 3))),
        [2.0, 4.0], [1.0, 1.0], blend
    )


def test_each_model_reads_what_it_was_trained_on():
    read = ([], [])
    model = make_pair(read)
    article = {"News_ID": "L1", "Title": "Rates rise", "Category": "BUSINESS",
               "Description": "The bank acted."}

    assert model.name == "neural (a + b)"
    assert model.prepare_live([article], pause=0) == 1
    assert read[0] == [("finance", "financenews", "Rates rise")]
    assert read[1] == [("finance", "financenews", "Rates rise. The bank acted.")]

    vector = model.article_vector("L1", article)
    assert vector == pytest.approx([10 / 2] * 2 + [27 / 4] * 3)
    # Stories are grouped with the first model only, as they were tuned.
    assert model.story_vector("L1", article) == pytest.approx([5, 5])
    assert model.story_vector("unknown") is None
    assert len(read[0]) == 1


def test_joined_vectors_add_up_both_scores():
    torch = pytest.importorskip("torch", exc_type=ImportError)

    class Mean:
        def __init__(self, factor):
            self.factor = factor

        def encode_users(self, read, mask):
            return self.factor * read.mean(dim=1)

    rng = np.random.default_rng(0)
    first, second = rng.normal(size=(6, 2)), rng.normal(size=(6, 3))
    sizes, spreads = [2.0, 4.0], [0.5, 3.0]
    joined = neural.join_vectors([first, second], sizes)
    users = neural.PairUsers([Mean(1), Mean(5)], sizes, spreads, 2)
    user = users.encode_users(
        torch.from_numpy(joined[None, :3]), torch.ones(1, 3, dtype=torch.bool)
    )[0].numpy()

    assert joined @ user == pytest.approx(
        first @ first[:3].mean(axis=0) / 0.5 + second @ (5 * second[:3].mean(axis=0)) / 3,
        abs=1e-5
    )


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    (root / "models").mkdir(parents=True)
    (root / "results" / "mind").mkdir(parents=True)
    (root / "results" / "mind" / "pretrained.json").write_text(json.dumps({
        "language_model": "old",
        "pretrained": {"auc": {"mean": 0.68, "margin": 0.002}, "ndcg@10": {"mean": 0.43}}
    }))
    np.savez(root / "models" / "pretrained_vectors.npz",
             news_ids=np.array(["N3", "N1"]), vectors=np.zeros((2, 2)))
    return root


def data_and_file(tmp_path, noise, quick_trial=None):
    """Two models that each see the truth through noise of their own."""

    rng = np.random.default_rng(0)
    impressions, hours = make_impressions(rng, 600)
    news = pd.DataFrame({"news_id": [f"N{i}" for i in range(80)],
                         "sub_cat": np.array(["x", "y"])[np.arange(80) % 2]})
    truth = impressions.clicks * 2.0
    first, second = (truth + rng.normal(0, size, len(truth)) for size in noise)
    vectors = rng.normal(size=(80, 3)).astype(np.float16)
    path = tmp_path / "results.zip"

    with zipfile.ZipFile(path, "w") as archive:
        for name in pair_models.FILES:
            archive.writestr(name, name)
        archive.writestr("metrics.json", json.dumps(
            {"settings": {"quick_trial": quick_trial, "language_model": "new"}}
        ))
        content = io.BytesIO()
        np.savez(content, news_ids=news["news_id"].to_numpy(str), vectors=vectors,
                 test_scores=second)
        archive.writestr("vectors.npz", content.getvalue())

    return path, (first, rng.normal(size=(80, 2))), impressions, hours, news, vectors, second


def test_second_model_is_added(project, tmp_path, monkeypatch):
    path, first, impressions, hours, news, vectors, second = data_and_file(tmp_path, (3, 3))
    report = pair_models.install(path, first, impressions, hours, news, project)

    folder = project / "models" / "second"
    pair = json.loads((folder / "pair.json").read_text())
    assert pair["spreads"] == pytest.approx([first[0].std(), second.std()])
    assert (folder / "language_model" / "config.json").exists()
    assert (folder / "blend.json").exists()

    # The first model's articles, in its order.
    with np.load(folder / "vectors.npz") as data:
        assert data["news_ids"].tolist() == ["N3", "N1"]
        assert np.array_equal(data["vectors"], vectors[[3, 1]])

    alone = impression_metrics(impressions, first[0])["auc"].mean()
    assert report["models"][0]["auc"]["mean"] == pytest.approx(alone)
    assert report["variants"]["model"]["auc"]["mean"] > alone
    assert "| **Both** |" in (project / "results" / "mind" / "pair.md").read_text("utf-8")

    monkeypatch.setattr(insights, "RESULTS_DIR", str(project / "results" / "mind"))
    names = [model["name"] for model in insights.offline_results()["models"]]
    assert names == ["Neural, old (GPU)", "Neural, new (GPU)",
                     "Neural, both averaged (GPU, used by the site)"]

    # The site notices when the first model is replaced later.
    monkeypatch.setattr(neural, "SECOND_MODEL_DIR", str(folder))
    monkeypatch.setattr(neural, "PRETRAINED_VECTORS_PATH", str(path))
    with pytest.raises(ImportError, match="run python -m mind.pair_models again"):
        neural._load_pair()


@pytest.mark.parametrize("noise, quick_trial, message", [
    ((1, 60), None, "not clearly better"),
    ((3, 3), 1000, "quick trial"),
])
def test_unsuitable_second_model_changes_nothing(project, tmp_path, noise, quick_trial, message):
    path, first, impressions, hours, news, *_ = data_and_file(tmp_path, noise, quick_trial)

    with pytest.raises(ValueError, match=message):
        pair_models.install(path, first, impressions, hours, news, project)

    assert not (project / "models" / "second").exists()
    assert not (project / "results" / "mind" / "pair.json").exists()
