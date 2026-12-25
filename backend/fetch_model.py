"""
Fetch the news model when a hosted site starts.

A free Hugging Face Space has too little storage for every version of the
model. Built with `python -m deploy.make_space --fetch-model`, the Space
holds the small files of the model in models/fetch/, and files.json with
the address and SHA-256 of the large ones. install() downloads those and
puts the whole model in place. If anything is missing or damaged, nothing
is replaced and the site runs with the model it was deployed with.
"""

import hashlib
import json
import logging
import os
import shutil
import time
import urllib.request

logger = logging.getLogger(__name__)

MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
MANIFEST = "files.json"
TIMEOUT_SECONDS = 30
ATTEMPTS = 3


def download(url, sha256, path):
    """Save the address as `path`. Raises ValueError if it is not the file expected."""

    digest = hashlib.sha256()

    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response, open(path, "wb") as f:
        while block := response.read(1 << 20):
            digest.update(block)
            f.write(block)

    if digest.hexdigest() != sha256:
        raise ValueError(f"{os.path.basename(path)} is damaged or another version")


def install(models=MODELS):
    """Returns whether the fetched model is in place."""

    folder = os.path.join(models, "fetch")
    manifest = os.path.join(folder, MANIFEST)

    if not os.path.exists(manifest):
        return False

    try:
        with open(manifest, encoding="utf-8") as f:
            files = json.load(f)

        for name, file in files.items():
            for attempt in range(1, ATTEMPTS + 1):
                try:
                    download(file["url"], file["sha256"], os.path.join(folder, name))
                    break
                except (OSError, ValueError):
                    if attempt == ATTEMPTS:
                        raise
                    time.sleep(2 * attempt)

        shutil.copytree(
            folder, models, dirs_exist_ok=True, copy_function=shutil.move,
            ignore=shutil.ignore_patterns(MANIFEST)
        )
    except Exception:
        logger.exception("Could not fetch the model, using the one deployed")
        return False

    os.remove(manifest)
    logger.info("Fetched the model")
    return True
