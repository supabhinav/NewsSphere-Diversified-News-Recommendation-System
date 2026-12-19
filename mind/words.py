"""
Article text as token numbers, and word vectors learned from the corpus.
"""

import re
from collections import Counter

import numpy as np
from scipy.sparse import coo_matrix, diags
from sklearn.decomposition import TruncatedSVD


TITLE_WORDS = 20
PADDING, UNKNOWN = 0, 1


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def article_words(category, sub_category, title):
    """
    The category and subcategory are treated as two extra words.
    """

    return [
        f"<cat:{category.lower()}>",
        f"<sub:{sub_category.lower()}>",
        *words(title)[:TITLE_WORDS]
    ]


class Vocabulary:
    def __init__(self, tokens):
        self.numbers = {
            token: i for i, token in enumerate(tokens, start=2)
        }

    def __len__(self):
        return len(self.numbers) + 2

    @classmethod
    def build(cls, news, minimum=3):
        counts = Counter()

        for row in news.itertuples():
            counts.update(article_words(row.cat, row.sub_cat, row.title))
            counts.update(words(row.abstract))

        return cls([t for t, n in counts.most_common() if n >= minimum])

    def encode(self, tokens):
        result = np.zeros(TITLE_WORDS + 2, dtype=np.int64)
        numbers = [self.numbers.get(t, UNKNOWN) for t in tokens]
        result[:len(numbers)] = numbers
        return result

    def encode_news(self, news):
        return np.array([
            self.encode(article_words(row.cat, row.sub_cat, row.title))
            for row in news.itertuples()
        ])


def word_vectors(news, vocabulary, size, window=5, seed=0):
    """
    Word vectors from word co-occurrence in titles and abstracts:
    positive pointwise mutual information, reduced with SVD.
    """

    left, right = [], []

    for row in news.itertuples():
        numbers = np.array([
            vocabulary.numbers.get(token, UNKNOWN)
            for token in article_words(row.cat, row.sub_cat, row.title)
            + words(row.abstract)
        ])

        for distance in range(1, window + 1):
            left.append(numbers[:-distance])
            right.append(numbers[distance:])

        # The two category tokens describe the whole article.
        for token in numbers[:2]:
            left.append(np.full(len(numbers) - 2, token))
            right.append(numbers[2:])

    left, right = np.concatenate(left), np.concatenate(right)
    known = (left != UNKNOWN) & (right != UNKNOWN)
    left, right = left[known], right[known]

    n = len(vocabulary)
    counts = coo_matrix(
        (np.ones(len(left), dtype=np.float32), (left, right)),
        shape=(n, n)
    ).tocsr()
    counts = (counts + counts.T).tocoo()

    totals = np.asarray(counts.sum(axis=1)).ravel()
    # Raising context counts to 0.75 reduces the bias to rare words.
    context = totals ** 0.75
    information = np.log(
        counts.data * context.sum()
        / (totals[counts.row] * context[counts.col])
    )
    keep = information > 0
    matrix = coo_matrix(
        (information[keep], (counts.row[keep], counts.col[keep])),
        shape=(n, n)
    ).tocsr()

    svd = TruncatedSVD(size, random_state=seed)
    vectors = svd.fit_transform(matrix) @ diags(
        svd.singular_values_ ** -0.5
    )
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)

    return (vectors / np.where(norms > 0, norms, 1)).astype(np.float32)
