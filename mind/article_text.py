"""
The text of an article as the pretrained model reads it. Used for
training and by the site, so that both read the same.
"""

import re


def _plain(text):
    return re.sub(r"[\W_]+", " ", text.lower()).strip()


def with_summary(title, summary):
    """
    "Title. Summary". Google News fills the summary with the headline
    itself and those of other publishers; that is left out.
    """

    title = title.strip()
    summary = summary.strip() if isinstance(summary, str) else ""

    if not summary or _plain(summary).startswith(_plain(title)[:40]):
        return title

    return title + (" " if title.endswith((".", "!", "?")) else ". ") + summary
