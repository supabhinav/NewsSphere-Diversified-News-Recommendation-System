"""
News recommender with a pretrained language model as news encoder.
Needs a GPU: it is trained with notebooks/train_on_gpu.ipynb.
"""

import copy
import itertools
import os
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from .data import sample_batches
from .metrics import impression_metrics
from .model import (
    AttentionPool,
    Encoder,
    NeuralScorer,
    UserModel,
    pad_histories
)


TEXT_TOKENS = 32


def article_texts(news):
    return [
        f"{row.cat}, {row.sub_cat}: {row.title}"
        for row in news.itertuples()
    ]


def tokenize(tokenizer, texts):
    """
    Returns (token numbers, mask), both of shape (articles, TEXT_TOKENS).
    """

    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=TEXT_TOKENS,
        return_tensors="pt"
    )

    return encoded["input_ids"], encoded["attention_mask"].bool()


class PretrainedRecommender(UserModel):
    def __init__(self, language_model, size=256, heads=8, dropout=0.2):
        super().__init__(Encoder(size, heads, dropout))
        hidden = language_model.config.hidden_size
        self.language_model = language_model
        self.pool = AttentionPool(hidden)
        self.project = nn.Linear(hidden, size)

    def encode_news(self, tokens, mask, batch_size=512):
        """
        Titles of similar length are encoded together. Only the language
        model runs in half precision.
        """

        lengths = mask.sum(dim=1)
        order = lengths.argsort()
        parts = []

        for rows in order.split(batch_size):
            longest = int(lengths[rows].max())
            part_mask = mask[rows][:, :longest]

            with torch.autocast(
                "cuda", torch.float16, enabled=tokens.is_cuda
            ):
                hidden = self.language_model(
                    input_ids=tokens[rows][:, :longest],
                    attention_mask=part_mask.long()
                ).last_hidden_state

            parts.append(self.project(self.pool(hidden.float(), part_mask)))

        return torch.cat(parts)[order.argsort()]


@torch.no_grad()
def encode_articles(model, tokens, mask, batch_size=4096):
    """
    Vectors of all articles, on the CPU.
    """

    model.eval()
    device = next(model.parameters()).device

    return torch.cat([
        model.encode_news(
            tokens[start:start + batch_size].to(device),
            mask[start:start + batch_size].to(device)
        ).cpu()
        for start in range(0, len(tokens), batch_size)
    ])


def make_scorer(model, tokens, mask, history):
    """
    Scoring users runs on the CPU, like it does in the project.
    """

    return NeuralScorer(
        UserModel(copy.deepcopy(model.user_encoder).cpu()),
        None,
        history,
        encode_articles(model, tokens, mask)
    )


def save(path, state):
    """A crash while saving must not destroy the previous file."""
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def train(
    model,
    fit,
    validation,
    tokens,
    mask,
    checkpoint_path,
    epochs=3,
    stop_after=None,
    batch_size=128,
    n_negatives=4,
    history=50,
    language_rate=2e-5,
    other_rate=3e-4,
    seed=0,
    save_every=300,
    log_every=100
):
    """
    Train, continuing from checkpoint_path if that file exists.

    Args:
        validation: If given, the epoch with the best AUC is kept.
        epochs (int): Length of the learning rate schedule.
        stop_after (int): Stop after this many epochs of the schedule.

    Returns:
        (number of the epoch kept, list of results per epoch). The model
        has the weights of that epoch.
    """

    device = next(model.parameters()).device
    stop_after = stop_after or epochs

    language = list(model.language_model.parameters())
    known = {id(parameter) for parameter in language}
    optimizer = torch.optim.AdamW([
        {"params": language, "lr": language_rate},
        {
            "params": [
                p for p in model.parameters() if id(p) not in known
            ],
            "lr": other_rate
        }
    ], weight_decay=0.01)

    def batches(epoch):
        return sample_batches(
            fit,
            batch_size,
            n_negatives,
            np.random.default_rng([seed, epoch])
        )

    steps = sum(1 for _ in batches(1))
    total = steps * epochs
    warmup = max(1, total // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(
            (step + 1) / warmup,
            max(0.0, (total - step) / max(1, total - warmup))
        )
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    epoch, step = 1, 0
    log, best, best_epoch = [], None, None

    if os.path.exists(checkpoint_path):
        state = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        scaler.load_state_dict(state["scaler"])
        epoch, step = state["epoch"], state["step"]
        log, best = state["log"], state["best"]
        best_epoch = state["best_epoch"]
        print(f"Continuing at epoch {epoch}, step {step:,}")

    def save_checkpoint():
        save(checkpoint_path, {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "schedule": schedule.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "step": step,
            "log": log,
            "best": best,
            "best_epoch": best_epoch
        })

    while epoch <= stop_after:
        model.train()
        torch.manual_seed(seed * 1000 + epoch)
        started, first_step, losses = time.time(), step, []

        for users, candidates in itertools.islice(
            batches(epoch), step, None
        ):
            readers, reader = np.unique(users, return_inverse=True)
            rows, read_mask = pad_histories(
                [fit.histories[user] for user in readers], history
            )

            # Encode each article in the batch only once.
            together = torch.cat([
                rows.flatten(), torch.from_numpy(candidates).long().flatten()
            ])
            unique, where = together.unique(return_inverse=True)
            where = where.to(device)
            encoded = model.encode_news(
                tokens[unique].to(device), mask[unique].to(device)
            )[where]

            read = encoded[:rows.numel()].view(*rows.shape, -1)
            shown = encoded[rows.numel():].view(*candidates.shape, -1)
            user_vectors = model.encode_users(
                read, read_mask.to(device)
            )[torch.from_numpy(reader).to(device)]

            loss = functional.cross_entropy(
                torch.einsum("bd,bcd->bc", user_vectors, shown),
                torch.zeros(len(users), dtype=torch.long, device=device)
            )

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            losses.append(loss.detach())
            step += 1

            if step % log_every == 0:
                speed = (time.time() - started) / (step - first_step)
                recent = torch.stack(losses[-log_every:]).mean().item()
                print(
                    f"epoch {epoch}, step {step:,} of {steps:,}: "
                    f"loss {recent:.4f}, about "
                    f"{speed * (steps - step) / 60:.0f} min left "
                    "in this epoch",
                    flush=True
                )

            if step % save_every == 0:
                save_checkpoint()

        result = {"epoch": epoch}

        if losses:
            result["loss"] = torch.stack(losses).mean().item()

        if validation is not None:
            metrics = impression_metrics(
                validation,
                make_scorer(model, tokens, mask, history).score(validation)
            )
            result.update({
                name: float(values.mean())
                for name, values in metrics.items()
            })

            if best_epoch is None or result["auc"] > max(
                entry["auc"] for entry in log
            ):
                best_epoch = epoch
                best = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }

        log.append(result)
        print(result, flush=True)
        epoch, step = epoch + 1, 0
        save_checkpoint()

    if best is not None:
        model.load_state_dict(best)

    return best_epoch or stop_after, log


def export(path, model, tokens, mask, history, language_model_name):
    """
    Save everything the project needs: the weights for encoding new
    articles, and the vectors of all MIND articles.
    """

    save(path, {
        "weights": {
            name: value.detach().cpu().half()
            if value.is_floating_point() else value.cpu()
            for name, value in model.state_dict().items()
        },
        "article_vectors": encode_articles(model, tokens, mask).half(),
        "language_model": language_model_name,
        "history": history
    })
