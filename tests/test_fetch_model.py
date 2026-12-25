"""
The model a hosted site downloads when it starts (backend/fetch_model.py).
"""

import hashlib
import json

import pytest

from backend import fetch_model


@pytest.fixture
def models(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_model.time, "sleep", lambda seconds: None)
    source = tmp_path / "source.pt"
    source.write_bytes(b"new weights")

    folder = tmp_path / "models"
    (folder / "language_model").mkdir(parents=True)
    (folder / "pretrained.pt").write_bytes(b"old weights")
    (folder / "language_model" / "config.json").write_text("old")

    (folder / "fetch" / "language_model").mkdir(parents=True)
    (folder / "fetch" / "language_model" / "config.json").write_text("new")
    (folder / "fetch" / "blend.json").write_text("{}")
    (folder / "fetch" / "files.json").write_text(json.dumps({"pretrained.pt": {
        "url": source.as_uri(), "sha256": hashlib.sha256(b"new weights").hexdigest(),
    }}))
    return folder, source


def test_the_whole_model_is_put_in_place(models):
    folder, _ = models

    assert fetch_model.install(str(folder))
    assert (folder / "pretrained.pt").read_bytes() == b"new weights"
    assert (folder / "language_model" / "config.json").read_text() == "new"
    assert (folder / "blend.json").exists()
    assert not (folder / "files.json").exists()
    assert not fetch_model.install(str(folder))  # Only once.


@pytest.mark.parametrize("damage", ["changed", "missing"])
def test_the_old_model_stays_if_the_download_fails(models, damage):
    folder, source = models

    if damage == "changed":
        source.write_bytes(b"something else")
    else:
        source.unlink()

    assert not fetch_model.install(str(folder))
    assert (folder / "pretrained.pt").read_bytes() == b"old weights"
    assert (folder / "language_model" / "config.json").read_text() == "old"
    assert not (folder / "blend.json").exists()
