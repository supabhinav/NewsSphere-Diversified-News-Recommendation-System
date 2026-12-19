"""
NRMS-style news recommender (Wu et al., 2019): self-attention over the
words of a title gives an article vector, and self-attention over the
articles a user has read gives a user vector. Their dot product is the
click score.
"""

import os

import numpy as np
import torch
from torch import nn

from .words import Vocabulary


class AttentionPool(nn.Module):
    def __init__(self, size, hidden=200):
        super().__init__()
        self.project = nn.Linear(size, hidden)
        self.query = nn.Linear(hidden, 1, bias=False)

    def forward(self, x, mask):
        weights = self.query(torch.tanh(self.project(x))).squeeze(-1)
        weights = weights.masked_fill(~mask, -1e9).softmax(dim=-1)
        return (weights.unsqueeze(-1) * x).sum(dim=-2)


class Encoder(nn.Module):
    """
    Self-attention and pooling over a sequence of vectors.
    """

    def __init__(self, size, heads, dropout):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            size, heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(size)
        self.dropout = nn.Dropout(dropout)
        self.pool = AttentionPool(size)

    def forward(self, x, mask):
        # Attention over nothing is undefined, so let empty sequences
        # attend to their first (all-zero) position.
        mask = mask.clone()
        mask[:, 0] |= ~mask.any(dim=1)

        attended, _ = self.attention(
            x, x, x, key_padding_mask=~mask, need_weights=False
        )
        return self.pool(self.norm(x + self.dropout(attended)), mask)


class UserModel(nn.Module):
    """
    Turns article vectors into user vectors.
    """

    def __init__(self, user_encoder):
        super().__init__()
        self.user_encoder = user_encoder

    def encode_users(self, history_vectors, mask):
        return self.user_encoder(
            history_vectors * mask.unsqueeze(-1),
            mask
        )


class NewsRecommender(UserModel):
    def __init__(self, n_words, size=200, heads=10, dropout=0.2):
        super().__init__(Encoder(size, heads, dropout))
        self.words = nn.Embedding(n_words, size, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.news_encoder = Encoder(size, heads, dropout)

    def encode_news(self, tokens, batch_size=256):
        """
        Titles of similar length are encoded together, which avoids
        most of the work on padding.
        """

        lengths = (tokens != 0).sum(dim=1)
        order = lengths.argsort()
        parts = []

        for rows in order.split(batch_size):
            part = tokens[rows][:, :max(1, int(lengths[rows].max()))]
            parts.append(
                self.news_encoder(
                    self.dropout(self.words(part)),
                    part != 0
                )
            )

        return torch.cat(parts)[order.argsort()]


def pad_histories(histories, length):
    """
    Most recent articles of each history. Returns (rows, mask).
    """

    rows = np.zeros((len(histories), length), dtype=np.int64)
    mask = np.zeros((len(histories), length), dtype=bool)

    for i, history in enumerate(histories):
        recent = history[-length:]
        rows[i, :len(recent)] = recent
        mask[i, :len(recent)] = True

    return torch.from_numpy(rows), torch.from_numpy(mask)


@torch.no_grad()
def encode_all_news(model, tokens):
    model.eval()
    return model.encode_news(torch.as_tensor(tokens))


@torch.no_grad()
def encode_all_users(model, news_vectors, histories, length, batch_size=512):
    model.eval()
    result = []

    for start in range(0, len(histories), batch_size):
        rows, mask = pad_histories(
            histories[start:start + batch_size],
            length
        )
        result.append(model.encode_users(news_vectors[rows], mask))

    return torch.cat(result)


class NeuralScorer:
    """
    Args:
        tokens: Text of all articles. Not needed if `news` is given.
        news (torch.Tensor): Vectors of all articles.
    """

    def __init__(self, model, tokens, length, news=None):
        self.model = model
        self.length = length
        self.news = encode_all_news(model, tokens) if news is None else news

    def score(self, impressions):
        chosen, users = np.unique(
            impressions.users, return_inverse=True
        )
        vectors = encode_all_users(
            self.model,
            self.news,
            [impressions.histories[user] for user in chosen],
            self.length
        ).numpy()

        return np.einsum(
            "ij,ij->i",
            vectors[users[impressions.groups]],
            self.news.numpy()[impressions.candidates]
        )


def save_model(model, vocabulary, history, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        # Half precision halves the file and does not change rankings
        # noticeably.
        "weights": {k: v.half() for k, v in model.state_dict().items()},
        "tokens": list(vocabulary.numbers),
        "size": model.words.embedding_dim,
        "history": history
    }, path)


def load_model(path):
    """
    Returns (model, vocabulary, history length).
    """

    saved = torch.load(path, weights_only=True)
    vocabulary = Vocabulary(saved["tokens"])
    model = NewsRecommender(len(vocabulary), saved["size"])
    model.load_state_dict({
        k: v.float() for k, v in saved["weights"].items()
    })
    model.eval()

    return model, vocabulary, saved["history"]
