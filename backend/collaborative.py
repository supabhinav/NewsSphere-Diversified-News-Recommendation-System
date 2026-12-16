import numpy as np
from scipy.sparse import csr_matrix


# Chosen on validation data, see results/tuning.md.
N_NEIGHBOURS = 300


class CollaborativeModel:
    """
    User-based collaborative filtering on a binary user x article matrix.

    Neighbours are the users whose reading history overlaps most with the
    target history (cosine similarity of the binary vectors). They are
    computed from the history passed in, so this also works for new users
    and takes the latest clicks into account.
    """

    def __init__(self, histories):
        """
        Args:
            histories (dict): user_id -> iterable of unique news IDs.
        """

        self.user_rows = {}
        self.news_columns = {}
        self.news_ids = []

        indices = []
        indptr = [0]

        for user_id, history in histories.items():
            self.user_rows[user_id] = len(self.user_rows)

            for news_id in history:
                column = self.news_columns.get(news_id)

                if column is None:
                    column = len(self.news_ids)
                    self.news_columns[news_id] = column
                    self.news_ids.append(news_id)

                indices.append(column)

            indptr.append(len(indices))

        self.matrix = csr_matrix(
            (
                np.ones(len(indices), dtype=np.float32),
                indices,
                indptr
            ),
            shape=(len(self.user_rows), len(self.news_ids))
        )

        self.user_norms = np.sqrt(np.diff(self.matrix.indptr))

    def neighbours(
        self,
        history,
        exclude_user=None,
        n_neighbours=N_NEIGHBOURS
    ):
        """
        Return (row numbers, similarities) of the most similar users.
        """

        columns = [
            self.news_columns[news_id]
            for news_id in set(history)
            if news_id in self.news_columns
        ]

        if not columns:
            return np.empty(0, dtype=int), np.empty(0, dtype=np.float32)

        query = np.zeros(len(self.news_ids), dtype=np.float32)
        query[columns] = 1.0

        similarities = (self.matrix @ query) / (
            np.maximum(self.user_norms, 1.0) * np.sqrt(len(columns))
        )

        if exclude_user in self.user_rows:
            similarities[self.user_rows[exclude_user]] = 0.0

        rows = np.argsort(-similarities, kind="stable")[:n_neighbours]
        rows = rows[similarities[rows] > 0]

        return rows, similarities[rows]

    def scores(
        self,
        history,
        exclude_user=None,
        n_neighbours=N_NEIGHBOURS
    ):
        """
        Score unread articles by the similarity-weighted share of
        neighbours who read them.

        Returns:
            dict: news_id -> score between 0 and 1.
        """

        rows, similarities = self.neighbours(
            history,
            exclude_user,
            n_neighbours
        )

        if len(rows) == 0:
            return {}

        article_scores = (
            self.matrix[rows].T @ similarities
        ) / similarities.sum()

        seen = set(history)

        return {
            self.news_ids[column]: float(article_scores[column])
            for column in np.flatnonzero(article_scores)
            if self.news_ids[column] not in seen
        }
