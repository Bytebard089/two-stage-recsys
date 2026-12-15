"""Stage 1: a two-tower retrieval model in PyTorch.

One tower turns a game into a 128-number vector; the other turns a shopper's purchase
history into a vector in the same space. Retrieval is "find the games whose vectors point
the same way as the shopper's", which is one matrix multiply over the whole catalogue.

Games are described by their text embedding (MiniLM) plus a learned ID vector. The ID vector
only exists for games seen in training, and it is randomly switched off during training
(ID dropout), so the model also learns to place a game from its text alone. That is what lets
it recommend the many games released after training ended.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    dim: int = 128
    id_dim: int = 64
    hidden: int = 256
    history_len: int = 50
    temperature: float = 0.05
    id_dropout: float = 0.5
    logq_weight: float = 0.5  # 1 = full popularity correction, 0 = none; tuned on validation
    batch_size: int = 1024
    epochs: int = 8
    lr: float = 2e-3
    weight_decay: float = 1e-5
    seed: int = 0


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class ItemTower(nn.Module):
    def __init__(self, text_emb: np.ndarray, id_of_item: np.ndarray, cfg: Config):
        super().__init__()
        self.register_buffer("text", torch.as_tensor(text_emb, dtype=torch.float32))
        self.register_buffer("id_of_item", torch.as_tensor(id_of_item, dtype=torch.long))
        self.ids = nn.Embedding(int(id_of_item.max()) + 1, cfg.id_dim, padding_idx=0)
        self.mlp = nn.Sequential(
            nn.Linear(text_emb.shape[1] + cfg.id_dim, cfg.hidden), nn.GELU(), nn.Linear(cfg.hidden, cfg.dim)
        )
        self.id_dropout = cfg.id_dropout

    def forward(self, items: torch.Tensor) -> torch.Tensor:
        ids = self.id_of_item[items]
        if self.training and self.id_dropout > 0:
            ids = ids * (torch.rand(ids.shape, device=ids.device) >= self.id_dropout)
        return self.mlp(torch.cat([self.text[items], self.ids(ids)], dim=-1))


class UserTower(nn.Module):
    """Attention pooling over the history's item vectors, with a learned weight per recency position."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.recency = nn.Embedding(cfg.history_len, cfg.dim)
        self.attn = nn.Linear(cfg.dim, 1)
        self.empty = nn.Parameter(torch.zeros(cfg.dim))  # shoppers with no history
        self.mlp = nn.Sequential(nn.Linear(cfg.dim, cfg.hidden), nn.GELU(), nn.Linear(cfg.hidden, cfg.dim))

    def forward(self, hist_vecs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # hist is right-aligned: position L-1 is the most recent item.
        pos = torch.arange(hist_vecs.shape[1], device=hist_vecs.device).flip(0)
        h = hist_vecs + self.recency(pos)
        logits = self.attn(torch.tanh(h)).squeeze(-1).masked_fill(~mask, -1e9)
        pooled = (torch.softmax(logits, dim=1).unsqueeze(-1) * h).sum(1)
        has = mask.any(1, keepdim=True)
        pooled = torch.where(has, pooled, self.empty.expand_as(pooled))
        return self.mlp(pooled)


class TwoTower(nn.Module):
    def __init__(self, text_emb: np.ndarray, id_of_item: np.ndarray, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.items = ItemTower(text_emb, id_of_item, cfg)
        self.users = UserTower(cfg)

    def encode_items(self, items: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.items(items), dim=-1)

    def encode_users(self, hist: torch.Tensor) -> torch.Tensor:
        mask = hist > 0
        return F.normalize(self.users(self.items(hist), mask), dim=-1)


def pad_histories(history: list[list[int]], length: int) -> np.ndarray:
    """Right-aligned: the most recent item sits in the last column, padding (0) on the left."""
    out = np.zeros((len(history), length), dtype=np.int64)
    for i, h in enumerate(history):
        h = h[-length:]
        if h:
            out[i, -len(h) :] = h
    return out


def train(
    model: TwoTower,
    hist: np.ndarray,
    target: np.ndarray,
    item_counts: np.ndarray,
    on_epoch=None,
) -> list[dict]:
    """In-batch sampled softmax: each shopper's real next purchase against everyone else's in the batch.

    Popular games turn up as negatives far more often than rare ones, which would teach the
    model to push popular games down. The logQ correction subtracts log(how often the game is
    sampled) from its score during training to undo that bias.
    """
    cfg = model.cfg
    dev = device()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model.to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = math.ceil(len(target) / cfg.batch_size) * cfg.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.1)
    log_q = torch.as_tensor(np.log(item_counts / item_counts.sum() + 1e-12), dtype=torch.float32, device=dev)
    history = []
    for epoch in range(cfg.epochs):
        order = rng.permutation(len(target))
        total, n = 0.0, 0
        for start in range(0, len(order), cfg.batch_size):
            b = order[start : start + cfg.batch_size]
            h = torch.as_tensor(hist[b], device=dev)
            t = torch.as_tensor(target[b], device=dev)
            u = model.encode_users(h)
            v = model.encode_items(t)
            logits = u @ v.T / cfg.temperature - cfg.logq_weight * log_q[t][None, :]
            # The same game can be the target of two shoppers in a batch; it is not a negative for either.
            same = (t[None, :] == t[:, None]) & ~torch.eye(len(t), dtype=torch.bool, device=dev)
            loss = F.cross_entropy(logits.masked_fill(same, -1e9), torch.arange(len(t), device=dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(b)
            n += len(b)
        record = {"epoch": epoch + 1, "loss": total / n}
        if on_epoch:
            record.update(on_epoch(model))
            model.train()
        history.append(record)
    return history


@torch.no_grad()
def item_vectors(model: TwoTower, n_items: int, chunk: int = 8192) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    out = [
        model.encode_items(torch.arange(s, min(s + chunk, n_items), device=dev)).cpu().numpy()
        for s in range(0, n_items, chunk)
    ]
    return np.concatenate(out)


@torch.no_grad()
def user_vectors(model: TwoTower, history: list[list[int]], chunk: int = 4096) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    hist = pad_histories(history, model.cfg.history_len)
    out = [
        model.encode_users(torch.as_tensor(hist[s : s + chunk], device=dev)).cpu().numpy()
        for s in range(0, len(hist), chunk)
    ]
    return np.concatenate(out)
