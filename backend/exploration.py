"""
Exploration: one place in every list goes to a live article chosen by
Thompson sampling on how often readers open it after seeing it.

Without it, live articles the model ranks low are never shown, so the
site never learns whether people like them. The click-through rate of
this place is compared with the model's on the insights page.
"""

import numpy as np


# Place in the list (0 is first) given to the explored article.
POSITION = 3

# Prior Beta(PRIOR_CLICKS, PRIOR_SKIPS): a click-through rate near 10%,
# worth about ten impressions.
PRIOR_CLICKS = 1.0
PRIOR_SKIPS = 9.0


def thompson_pick(candidates, outcomes, rng):
    """
    Args:
        candidates: news IDs that may be shown.
        outcomes: news_id -> (times shown, times then clicked).

    Returns the candidate with the highest sampled click-through rate,
    or None if there are no candidates.
    """

    candidates = list(candidates)

    if not candidates:
        return None

    shown, clicked = np.array(
        [outcomes.get(news_id, (0, 0)) for news_id in candidates],
        dtype=float
    ).reshape(-1, 2).T
    samples = rng.beta(
        PRIOR_CLICKS + clicked,
        PRIOR_SKIPS + np.maximum(shown - clicked, 0)
    )

    return candidates[int(np.argmax(samples))]


def insert(recommendations, extra, position=POSITION):
    """
    Put `extra` at `position`, dropping the last item to keep the length.
    """

    if extra is None:
        return list(recommendations)

    kept = [item for item in recommendations if item[0] != extra[0]]
    length = max(len(recommendations), 1)
    kept.insert(min(position, len(kept)), extra)

    return kept[:length]
