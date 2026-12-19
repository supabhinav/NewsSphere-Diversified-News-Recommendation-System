"""
Convert the MIND-small archive to compact arrays.

    python -m mind.prepare

Download MIND_small_x1.zip to data/mind/ first:
https://huggingface.co/datasets/reczoo/MIND_small_x1
"""

import os
import zipfile

import numpy as np
import pandas as pd

from backend.database import BASE_DIR


MIND_DIR = os.path.join(BASE_DIR, "data", "mind")
ARCHIVE_PATH = os.path.join(MIND_DIR, "MIND_small_x1.zip")
NEWS_PATH = os.path.join(MIND_DIR, "news.pkl")


def impressions_path(name):
    return os.path.join(MIND_DIR, f"{name}.npz")


def parse_hour(text):
    """
    "12AM" -> 0, "9AM" -> 9, "6PM" -> 18.
    """

    return int(text[:-2]) % 12 + (12 if text.endswith("PM") else 0)


def read_impressions(file, news_rows):
    """
    Every input row is one article shown in one impression.

    Returns arrays in which candidates[offsets[i]:offsets[i + 1]] are the
    articles shown in impression i, and the same slice of clicks says
    which were clicked. Histories are stored the same way, in reading
    order. Articles are row numbers in news.pkl.
    """

    impressions, candidates, clicks = [], [], []
    first = {}

    for chunk in pd.read_csv(
        file,
        usecols=[
            "imp_id", "click", "hour", "user_id", "news_id", "news_his"
        ],
        dtype=str,
        chunksize=500_000
    ):
        chunk["imp_id"] = chunk["imp_id"].astype(np.int32)
        impressions.append(chunk["imp_id"].to_numpy())
        candidates.append(
            chunk["news_id"].map(news_rows).to_numpy(np.int32)
        )
        clicks.append(chunk["click"].to_numpy(np.int8))

        for row in chunk.drop_duplicates("imp_id").itertuples():
            first.setdefault(
                row.imp_id,
                (row.user_id, row.news_his, row.hour)
            )

    impressions = np.concatenate(impressions)
    order = np.argsort(impressions, kind="stable")
    ids, starts = np.unique(impressions[order], return_index=True)

    # Histories belong to users, so store each one once.
    users = {}
    histories = []

    for user_id, history, _ in first.values():
        if user_id not in users:
            users[user_id] = len(users)
            histories.append(
                [news_rows[i] for i in history.split("^")]
                if isinstance(history, str)
                else []
            )

    return {
        "candidates": np.concatenate(candidates)[order],
        "clicks": np.concatenate(clicks)[order],
        "offsets": np.append(starts, len(order)),
        "users": np.array(
            [users[first[i][0]] for i in ids],
            dtype=np.int32
        ),
        "user_ids": np.array(list(users)),
        "hours": np.array(
            [parse_hour(first[i][2]) for i in ids],
            dtype=np.int8
        ),
        "histories": np.array(
            [i for history in histories for i in history],
            dtype=np.int32
        ),
        "history_offsets": np.cumsum(
            [0] + [len(history) for history in histories]
        )
    }


def main():
    with zipfile.ZipFile(ARCHIVE_PATH) as archive:
        with archive.open("news_corpus.tsv") as f:
            news = pd.read_csv(
                f,
                sep="\t",
                dtype=str,
                usecols=[
                    "news_id", "cat", "sub_cat", "title", "abstract"
                ]
            ).fillna("")

        news.to_pickle(NEWS_PATH)
        news_rows = {
            news_id: row for row, news_id in enumerate(news["news_id"])
        }

        for name, file in (("train", "train.csv"), ("test", "valid.csv")):
            with archive.open(file) as f:
                data = read_impressions(f, news_rows)

            np.savez(impressions_path(name), **data)
            print(
                f"{name}: {len(data['users']):,} impressions, "
                f"{len(data['candidates']):,} candidates, "
                f"{int(data['clicks'].sum()):,} clicks"
            )


if __name__ == "__main__":
    main()
