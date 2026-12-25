"""
From the GPU notebook to the site: the article text, the files the
notebook saves and putting them in place.
"""

import json
import os
import zipfile

import numpy as np
import pytest

from backend import insights, neural
from mind import install_gpu_results as installer
from mind.article_text import with_summary


def test_summary_is_added_unless_it_repeats_the_title():
    assert with_summary("Rates rise", "The bank acted.") == "Rates rise. The bank acted."
    assert with_summary("Will rates rise?", "Yes.") == "Will rates rise? Yes."

    # Google News: the headline again, then other publishers' headlines.
    title = "vivo V80 FE Price in India: INR 52,999 - shattered.io"
    assert with_summary(title, title.replace(" - ", "  ") + "Another headline") == title

    for nothing in (None, float("nan"), "", "  "):
        assert with_summary("Rates rise", nothing) == "Rates rise"


@pytest.mark.parametrize("summaries", [False, True])
def test_live_articles_are_read_as_in_training(summaries):
    read = []

    def encode_texts(texts):
        read.extend(texts)
        return np.array([[len(text), 1.0] for _, _, text in texts], dtype=np.float32)

    model = neural.NeuralRecommender(
        None, lambda *text: encode_texts([text])[0], 5, ["N1"], np.zeros((1, 2)),
        encode_texts=encode_texts, summaries=summaries
    )
    article = {"News_ID": "L1", "Title": "Rates rise", "Category": "BUSINESS",
               "Description": "The bank acted."}
    expected = "Rates rise. The bank acted." if summaries else "Rates rise"

    assert model.prepare_live([article], pause=0) == 1
    assert read == [("finance", "financenews", expected)]

    # A click only keeps the title, but finds the same vector.
    clicked = {"Title": "Rates rise", "Category": "BUSINESS"}
    assert np.array_equal(model.article_vector("L1", clicked), model.article_vector("L1", article))
    assert len(read) == 1

    # Not prepared in the background: read the same way when needed.
    model.article_vector("L2", {**article, "News_ID": "L2", "Title": "Rates fall"})
    assert read[1][2] == expected.replace("rise", "fall")


# ------------------------------------------------------------
# Installing
# ------------------------------------------------------------

@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    (root / "data").mkdir(parents=True)
    (root / "data" / "news_data.csv").write_text("News_ID,Title\nN1,a\nN3,b\n")
    (root / "results" / "mind").mkdir(parents=True)
    (root / "results" / "mind" / "pretrained.json").write_text(
        json.dumps({"language_model": "old", "pretrained": {
            "auc": {"mean": 0.68, "margin": 0.002}, "ndcg@10": {"mean": 0.43}
        }})
    )
    return root


def result_file(tmp_path, auc=0.70, quick_trial=None, without=None):
    metrics = {
        "settings": {"quick_trial": quick_trial, "language_model": "new"},
        "test": {"auc": {"mean": auc, "margin": 0.002}, "ndcg@10": {"mean": 0.45}},
    }
    vectors = tmp_path / "vectors.npz"
    np.savez(vectors, news_ids=np.array(["N1", "N2", "N3"]),
             vectors=np.arange(6, dtype=np.float16).reshape(3, 2), test_scores=np.zeros(4))
    path = tmp_path / "results.zip"

    with zipfile.ZipFile(path, "w") as archive:
        for name in installer.REQUIRED:
            if name != without:
                archive.writestr(name, json.dumps(metrics) if name == "metrics.json" else name)
        archive.write(vectors, "vectors.npz")

    return path


def files(root):
    return sorted(
        os.path.relpath(os.path.join(folder, name), root).replace(os.sep, "/")
        for folder, _, names in os.walk(root) for name in names
    )


def test_a_better_model_is_put_in_place(project, tmp_path, monkeypatch):
    assert installer.install(result_file(tmp_path), project) == (0.68, 0.70)

    for name, place in installer.REQUIRED.items():
        if name != "metrics.json":
            assert (project / place).read_text() == name

    # Only articles the site can show are kept.
    with np.load(project / installer.VECTORS) as data:
        assert data["news_ids"].tolist() == ["N1", "N3"]
        assert data["vectors"].tolist() == [[0, 1], [4, 5]]

    assert not [name for name in files(project) if name.endswith(".new")]

    monkeypatch.setattr(insights, "RESULTS_DIR", str(project / "results" / "mind"))
    names = [model["name"] for model in insights.offline_results()["models"]]
    assert names == ["Neural, old (GPU)", "Neural, new (GPU, used by the site)"]

    # The next one has to beat this one.
    with pytest.raises(ValueError, match="not better than 0.7000"):
        installer.install(result_file(tmp_path, auc=0.69), project)


@pytest.mark.parametrize("changes, message", [
    ({"auc": 0.67}, "not better"),
    ({"quick_trial": 1000}, "quick trial"),
    ({"without": "blend_weights.json"}, "blend_weights.json missing"),
])
def test_unsuitable_results_change_nothing(project, tmp_path, changes, message):
    before = files(project)

    with pytest.raises(ValueError, match=message):
        installer.install(result_file(tmp_path, **changes), project)

    assert files(project) == before


def test_a_worse_model_can_be_forced(project, tmp_path):
    assert installer.install(result_file(tmp_path, auc=0.67), project, anyway=True)[1] == 0.67


# ------------------------------------------------------------
# Needs PyTorch
# ------------------------------------------------------------

def test_trained_model_is_saved_as_the_site_loads_it(tmp_path):
    torch = pytest.importorskip("torch", exc_type=ImportError)
    transformers = pytest.importorskip("transformers", exc_type=ImportError)
    from mind import pretrained
    from mind.data import Impressions

    # A tiny language model with a made-up vocabulary: nothing is downloaded.
    source = tmp_path / "source"
    source.mkdir()
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "news", "sports", "live", ",", ":"]
    (source / "vocab.txt").write_text("\n".join(words))
    tokenizer = transformers.BertTokenizerFast(vocab_file=str(source / "vocab.txt"))
    tokenizer.save_pretrained(source)
    config = transformers.BertConfig(
        vocab_size=len(words), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=64
    )
    config.save_pretrained(source)

    torch.manual_seed(0)
    language_model = transformers.AutoModel.from_config(config)
    pretrained.train_top_layers(language_model, 1)
    model = pretrained.PretrainedRecommender(language_model)
    texts = ["news, sports: live", "sports, news: news", "news, news: sports live"] * 4
    tokens, mask = pretrained.tokenize(tokenizer, texts, 12)
    clicks = Impressions(
        np.arange(12), np.tile([1, 0, 0], 4), np.arange(0, 13, 3), np.arange(4),
        [np.array([i, i + 1]) for i in range(4)]
    )
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    pretrained.train(
        model, clicks, None, tokens, mask, str(tmp_path / "checkpoint.pt"), epochs=2,
        batch_size=2, history=5, language_rate=1e-3
    )
    changed = {
        name for name, p in model.named_parameters() if not torch.equal(before[name], p)
    }
    assert any(name.startswith("language_model.encoder.layer.1.") for name in changed)
    assert not any(
        name.startswith(("language_model.encoder.layer.0.", "language_model.embeddings."))
        for name in changed
    )

    pretrained.export(
        str(tmp_path / "full.pt"), model, tokens, mask, 5, str(source), summaries=True
    )
    pretrained.export_site(
        str(tmp_path / "site"), str(tmp_path / "full.pt"), str(tmp_path / "vectors.npz"),
        tokenizer, [f"N{i}" for i in range(12)], []
    )
    site, site_tokenizer, saved = pretrained.load_site(str(tmp_path / "site"))

    assert saved["summaries"] is True and saved["text_tokens"] == 12
    assert "article_vectors" not in saved

    with torch.no_grad():
        actual = site.encode_news(
            *pretrained.tokenize(site_tokenizer, texts, saved["text_tokens"])
        ).numpy()

    with np.load(tmp_path / "vectors.npz") as data:
        assert actual == pytest.approx(data["vectors"].astype(np.float32), abs=0.01)


def test_saving_memory_does_not_change_training():
    torch = pytest.importorskip("torch", exc_type=ImportError)
    transformers = pytest.importorskip("transformers", exc_type=ImportError)
    from mind import pretrained

    torch.manual_seed(0)
    model = pretrained.PretrainedRecommender(transformers.BertModel(
        transformers.BertConfig(
            vocab_size=20, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
            intermediate_size=64
        )
    )).train()
    tokens = torch.randint(1, 20, (12, 6))
    mask = torch.arange(6) < torch.arange(12)[:, None] % 5 + 2
    results = []

    for keep_tokens in (None, 20, 0):
        torch.manual_seed(1)
        model.zero_grad()
        vectors = model.encode_news(tokens, mask, batch_size=4, keep_tokens=keep_tokens)
        vectors.square().sum().backward()
        results.append([vectors.detach()] + [
            p.grad.clone() for p in model.parameters() if p.grad is not None
        ])

    for other in results[1:]:
        assert len(other) == len(results[0])
        assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(results[0], other))
