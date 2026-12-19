"""
Recover when training impressions happened.

This copy of MIND-small has the hour of each impression but not the
date. News articles are only shown for a short time, so impressions that
share articles are close in time. The main eigenvector of "shown
together" therefore puts the impressions in time order.

Within one part of the day (for example 9 to 12 AM), the positions form
separate groups, one per day, with almost nothing in between. The hour is
then used to tell the last day from the one before.

Only which articles were shown is used, never which were clicked.
"""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import eigsh


MIN_SHOWN = 20

# The gap before the last day is in this range for every part of the day.
# Run this file to see the table.
GAP_RANGE = (0.5, 1.2)
BIN = 0.1

# Impressions this close before the gap may really belong to the last day.
# Even a few hundred of them would show the models most of that day's new
# articles, so they are left out. With this margin, the share of shown
# articles that are new is close to that of the test day.
MARGIN = 0.2


def impression_times(train, test):
    """
    Return a position in time per training impression (higher = later).
    It is NaN if all the articles shown are rare.
    """

    shown = np.bincount(train.candidates)
    common = np.flatnonzero(shown >= MIN_SHOWN)
    columns = np.full(len(shown), -1)
    columns[common] = np.arange(len(common))

    keep = columns[train.candidates] >= 0
    matrix = coo_matrix(
        (
            np.ones(keep.sum()),
            (train.groups[keep], columns[train.candidates[keep]])
        ),
        shape=(len(train), len(common))
    ).tocsr()

    sizes = np.asarray(matrix.sum(axis=1)).ravel()
    scaled = diags(1 / np.sqrt(np.maximum(sizes, 1))) @ matrix
    degrees = np.asarray(
        scaled.T @ (scaled @ np.ones(len(common)))
    ).ravel()
    scaled = scaled @ diags(1 / np.sqrt(degrees))

    _, vectors = eigsh(
        scaled.T @ scaled,
        k=2,
        which="LA",
        v0=np.sqrt(degrees)
    )
    # The largest eigenvalue belongs to a constant; take the second.
    position = vectors[:, 0] / np.sqrt(degrees)
    position /= np.sqrt(np.mean(position ** 2))

    # The end that shares articles with the test day is the latest one.
    if np.corrcoef(position, np.isin(common, test.candidates))[0, 1] < 0:
        position = -position

    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sizes > 0, (matrix @ position) / sizes, np.nan)


def find_last_day(times, hours, margin=MARGIN):
    """
    The last training day starts at the emptiest point of GAP_RANGE, for
    each 3-hour part of the day.

    Returns:
        (last, uncertain): masks of the impressions on the last day, and
        of those that are too close before it to be sure.
    """

    edges = np.arange(GAP_RANGE[0], GAP_RANGE[1] + BIN / 2, BIN)
    last = np.zeros(len(times), dtype=bool)
    uncertain = np.zeros(len(times), dtype=bool)
    gap = GAP_RANGE[0]

    for part in range(8):
        chosen = hours // 3 == part
        counts, _ = np.histogram(times[chosen], edges)
        # The gap moves later through the day, like everything else.
        possible = np.flatnonzero(edges[:-1] >= gap - BIN)
        gap = edges[possible[np.argmin(counts[possible])]] + BIN / 2
        last |= chosen & (times > gap)
        uncertain |= chosen & (times > gap - margin) & (times <= gap)

    # Impressions without a time could be from any day.
    return last, uncertain | np.isnan(times)


def main():
    from .data import load_hours, load_impressions

    train = load_impressions("train")
    hours = load_hours("train")
    times = impression_times(train, load_impressions("test"))
    last, uncertain = find_last_day(times, hours)
    edges = np.arange(-1.5, 2.0, BIN)

    print("Impressions per position in time, for each part of the day")
    print("hour " + " ".join(f"{edge:5.1f}" for edge in edges[:-1]))

    for part in range(8):
        chosen = hours // 3 == part
        counts, _ = np.histogram(times[chosen], edges)
        print(
            f"{3 * part:3d}  " + " ".join(f"{n:5d}" for n in counts)
            + f"   last day from {times[chosen & last].min():.2f}"
        )

    print(
        f"Last day: {last.sum():,} of {len(last):,} impressions, "
        f"uncertain: {uncertain.sum():,}"
    )


if __name__ == "__main__":
    main()
