import faiss
import numpy as np


def normalize_rows(vectors):
    """
    Scale every row to unit length. Zero rows stay zero.
    """

    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)

    return vectors / np.where(norms > 0, norms, 1.0)


class ArticleIndex:
    """
    Cosine-similarity search over a fixed set of articles.
    """

    def __init__(self, news_ids, embeddings):
        self.news_ids = list(news_ids)

        if len(self.news_ids) != len(embeddings):
            raise ValueError(
                "Number of news IDs does not match "
                "number of news embeddings."
            )

        self.vectors = normalize_rows(embeddings)
        self.rows = {
            news_id: row
            for row, news_id in enumerate(self.news_ids)
        }

        self.index = faiss.IndexFlatIP(self.vectors.shape[1])
        self.index.add(self.vectors)

    def __contains__(self, news_id):
        return news_id in self.rows

    def vector(self, news_id):
        return self.vectors[self.rows[news_id]]

    def search(self, profile, top_k, seen=()):
        """
        Return the top_k unread (news_id, cosine similarity) pairs.
        """

        # Ask for extra results so that removing read articles
        # still leaves top_k.
        count = min(top_k + len(seen), len(self.news_ids))

        if count == 0:
            return []

        query = normalize_rows(np.reshape(profile, (1, -1)))
        similarities, rows = self.index.search(query, count)

        return [
            (self.news_ids[row], float(similarity))
            for row, similarity in zip(rows[0], similarities[0])
            if self.news_ids[row] not in seen
        ][:top_k]
