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
from torch.utils.checkpoint import checkpoint

from .article_text import with_summary
from .data import sample_batches
from .metrics import impression_metrics
from .model import (
    AttentionPool,
    Encoder,
    NeuralScorer,
    UserModel,
    pad_histories
)


# For headlines. A model that also reads summaries saves its own length.
TEXT_TOKENS = 32
# In training, tokens per batch whose intermediate results stay in memory.
# Those of further articles are computed again when needed, which is slower
# but keeps the largest batches within the 15 GB of a T4 GPU.
KEEP_TOKENS = 44_000


def article_texts(news, summaries=False):
    return [
        f"{row.cat}, {row.sub_cat}: "
        + (with_summary(row.title, row.abstract) if summaries else row.title)
        for row in news.itertuples()
    ]


def tokenize(tokenizer, texts, length=TEXT_TOKENS):
    """
    Returns (token numbers, mask), both of shape (articles, length).
    """

    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=length,
        return_tensors="pt"
    )

    return encoded["input_ids"], encoded["attention_mask"].bool()


def train_top_layers(language_model, count):
    """
    Keep everything below the last `count` layers as it was pretrained.
    That saves most of the memory and time a larger model would need.
    """

    stack = getattr(language_model, "encoder", None)

    if stack is None:
        stack = language_model.transformer  # DistilBERT

    if not 0 < count <= len(stack.layer):
        raise ValueError(f"The model has {len(stack.layer)} layers")

    for parameter in language_model.parameters():
        parameter.requires_grad = False

    for layer in stack.layer[-count:]:
        for parameter in layer.parameters():
            parameter.requires_grad = True


class PretrainedRecommender(UserModel):
    def __init__(self, language_model, size=256, heads=8, dropout=0.2):
        super().__init__(Encoder(size, heads, dropout))
        hidden = language_model.config.hidden_size
        self.language_model = language_model
        self.pool = AttentionPool(hidden)
        self.project = nn.Linear(hidden, size)

    def _encode_part(self, tokens, mask):
        """Only the language model runs in half precision."""

        with torch.autocast("cuda", torch.float16, enabled=tokens.is_cuda):
            hidden = self.language_model(
                input_ids=tokens, attention_mask=mask.long()
            ).last_hidden_state

        return self.project(self.pool(hidden.float(), mask))

    def encode_news(self, tokens, mask, batch_size=512, keep_tokens=None):
        """
        Titles of similar length are encoded together.

        Args:
            keep_tokens (int): See KEEP_TOKENS. None keeps everything.
        """

        lengths = mask.sum(dim=1)
        order = lengths.argsort()
        parts, kept = [], 0

        for rows in order.split(batch_size):
            longest = int(lengths[rows].max())
            part = tokens[rows][:, :longest], mask[rows][:, :longest]
            kept += len(rows) * longest

            if keep_tokens is None or kept <= keep_tokens:
                parts.append(self._encode_part(*part))
            else:
                parts.append(
                    checkpoint(self._encode_part, *part, use_reentrant=False)
                )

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


def articles_of_batch(fit, users, candidates, history):
    """
    Returns (unique articles, where each one is used, histories, history
    mask, which history belongs to each row). Each article of a batch is
    encoded only once.
    """

    readers, reader = np.unique(users, return_inverse=True)
    rows, read_mask = pad_histories(
        [fit.histories[user] for user in readers], history
    )
    unique, where = torch.cat([
        rows.flatten(), torch.from_numpy(candidates).long().flatten()
    ]).unique(return_inverse=True)

    return unique, where, rows, read_mask, torch.from_numpy(reader)


def batch_loss(model, fit, users, candidates, tokens, mask, history):
    device = next(model.parameters()).device
    unique, where, rows, read_mask, reader = articles_of_batch(
        fit, users, candidates, history
    )
    encoded = model.encode_news(
        tokens[unique].to(device), mask[unique].to(device),
        batch_size=128, keep_tokens=KEEP_TOKENS
    )[where.to(device)]

    read = encoded[:rows.numel()].view(*rows.shape, -1)
    shown = encoded[rows.numel():].view(*candidates.shape, -1)
    user_vectors = model.encode_users(
        read, read_mask.to(device)
    )[reader.to(device)]

    return functional.cross_entropy(
        torch.einsum("bd,bcd->bc", user_vectors, shown),
        torch.zeros(len(users), dtype=torch.long, device=device)
    )


def training_batches(fit, epoch, batch_size, n_negatives=4, seed=0):
    return sample_batches(
        fit, batch_size, n_negatives, np.random.default_rng([seed, epoch])
    )


def largest_batch(fit, mask, epochs, batch_size, history):
    """
    The batch with the most tokens that train() will use, to find out
    beforehand whether the GPU has enough memory for it.
    """

    lengths = mask.sum(dim=1)

    return max(
        (
            batch for epoch in range(1, epochs + 1)
            for batch in training_batches(fit, epoch, batch_size)
        ),
        key=lambda batch: int(
            lengths[articles_of_batch(fit, *batch, history)[0]].sum()
        )
    )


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

    known = {id(parameter) for parameter in model.language_model.parameters()}
    language = [
        p for p in model.language_model.parameters() if p.requires_grad
    ]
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
        return training_batches(fit, epoch, batch_size, n_negatives, seed)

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
            loss = batch_loss(
                model, fit, users, candidates, tokens, mask, history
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

        trained = time.time() - started
        result = {"epoch": epoch}

        if losses:
            result["loss"] = torch.stack(losses).mean().item()
            result["seconds_per_step"] = trained / len(losses)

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


def export(path, model, tokens, mask, history, language_model_name,
           summaries=False):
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
        "history": history,
        "summaries": summaries,
        "text_tokens": tokens.shape[1]
    })


def export_site(folder, path, vectors_path, tokenizer, news_ids, scores):
    """
    The files that mind/install_gpu_results.py puts in place.

    Args:
        folder: Where to write them.
        path: A file written by export().
        scores: The model's score of every candidate of the test day.
    """

    from transformers import AutoConfig

    state = torch.load(path, map_location="cpu", weights_only=True)
    vectors = state.pop("article_vectors").numpy()
    language_model = os.path.join(folder, "language_model")
    os.makedirs(language_model, exist_ok=True)

    save(os.path.join(folder, "pretrained.pt"), state)
    AutoConfig.from_pretrained(state["language_model"]).save_pretrained(language_model)
    tokenizer.save_pretrained(language_model)
    np.savez(
        vectors_path,
        news_ids=np.asarray(news_ids, dtype=str),
        vectors=vectors,
        test_scores=np.asarray(scores, dtype=np.float32)
    )


def load_site(folder):
    """
    The model as the site loads it. Returns (model, tokenizer, settings).
    """

    from transformers import AutoConfig, AutoModel, AutoTokenizer

    state = torch.load(
        os.path.join(folder, "pretrained.pt"), map_location="cpu", weights_only=True
    )
    language_model = os.path.join(folder, "language_model")
    model = PretrainedRecommender(
        AutoModel.from_config(AutoConfig.from_pretrained(language_model))
    )
    model.load_state_dict({k: v.float() for k, v in state["weights"].items()})
    model.eval()

    return model, AutoTokenizer.from_pretrained(language_model), state
