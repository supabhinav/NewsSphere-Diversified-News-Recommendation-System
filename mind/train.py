"""
Train the neural news model.

    python -m mind.train
"""

import argparse
import os
import time

import numpy as np
import torch
from torch.nn import functional

from backend.neural import MODEL_PATH

from .data import (
    MAX_HISTORY,
    load_news,
    load_training_days,
    sample_batches
)
from .metrics import impression_metrics
from .model import (
    NeuralScorer,
    NewsRecommender,
    pad_histories,
    save_model
)
from .words import Vocabulary, word_vectors


# MODEL_PATH is fitted on the whole training period and used for the test
# day and the app. This one is fitted without the last training day and
# used to train the ranker and choose settings.
EARLY_MODEL_PATH = os.path.join(
    os.path.dirname(MODEL_PATH), "news_model_early.pt"
)


def train(
    fit,
    validation,
    news,
    epochs=6,
    batch_size=256,
    n_negatives=4,
    learning_rate=5e-4,
    history=MAX_HISTORY,
    size=200,
    dropout=0.2,
    seed=0
):
    """
    If validation is given, training stops when its AUC gets worse and
    the best epoch is kept. Otherwise all epochs are used.

    Returns:
        (model, vocabulary, tokens, number of epochs kept).
    """

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    vocabulary = Vocabulary.build(news)
    tokens = vocabulary.encode_news(news)
    token_tensor = torch.from_numpy(tokens)

    model = NewsRecommender(len(vocabulary), size, dropout=dropout)
    with torch.no_grad():
        # Scaled to the spread that nn.Linear layers expect.
        vectors = word_vectors(news, vocabulary, size, seed=seed)
        model.words.weight.copy_(
            torch.from_numpy(vectors * np.sqrt(size) * 0.3)
        )
        model.words.weight[0] = 0
        model.words.weight[1] = 0

    optimizer = torch.optim.Adam(model.parameters(), learning_rate)
    best, best_auc, best_epoch = None, 0.0, epochs

    for epoch in range(1, epochs + 1):
        model.train()
        start, losses = time.time(), []

        for users, candidates in sample_batches(
            fit, batch_size, n_negatives, rng
        ):
            readers, reader = np.unique(users, return_inverse=True)
            rows, mask = pad_histories(
                [fit.histories[user] for user in readers],
                history
            )

            # Encode each article in the batch only once.
            together = torch.cat(
                [rows.flatten(), torch.from_numpy(candidates).flatten()]
            )
            unique, where = together.unique(return_inverse=True)
            encoded = model.encode_news(token_tensor[unique])[where]

            read = encoded[:rows.numel()].view(*rows.shape, -1)
            shown = encoded[rows.numel():].view(*candidates.shape, -1)

            user_vectors = model.encode_users(read, mask)[reader]
            scores = torch.einsum("bd,bcd->bc", user_vectors, shown)
            loss = functional.cross_entropy(
                scores,
                torch.zeros(len(users), dtype=torch.long)
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())

        if validation is None:
            print(
                f"epoch {epoch}: loss {np.mean(losses):.4f}, "
                f"{time.time() - start:.0f} s",
                flush=True
            )
            continue

        metrics = impression_metrics(
            validation,
            NeuralScorer(model, tokens, history).score(validation)
        )
        auc = metrics["auc"].mean()
        print(
            f"epoch {epoch}: loss {np.mean(losses):.4f}, validation AUC "
            f"{auc:.4f}, NDCG@10 {metrics['ndcg@10'].mean():.4f}, "
            f"{time.time() - start:.0f} s",
            flush=True
        )

        if auc <= best_auc:
            break

        best_auc, best_epoch = auc, epoch
        best = {k: v.clone() for k, v in model.state_dict().items()}

    if best is not None:
        model.load_state_dict(best)

    return model, vocabulary, tokens, best_epoch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()

    days = load_training_days()
    news = load_news()
    settings = {
        "learning_rate": arguments.learning_rate,
        "seed": arguments.seed
    }

    print("Without the last training day:")
    model, vocabulary, _, epochs = train(
        days.early, days.validation, news, arguments.epochs, **settings
    )
    save_model(model, vocabulary, MAX_HISTORY, EARLY_MODEL_PATH)

    print(f"Whole training period, {epochs} epochs:")
    model, vocabulary, _, _ = train(
        days.full, None, news, epochs, **settings
    )
    save_model(model, vocabulary, MAX_HISTORY, MODEL_PATH)


if __name__ == "__main__":
    main()
