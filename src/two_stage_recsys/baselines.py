"""Three baselines every model must beat: recent popularity, text similarity, and ALS.

All scorers share one interface: given queries (lists of item indices, oldest first), return
the top-K item indices per query, never repeating an item the shopper already has.
Item index 0 is padding and is never recommended.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def top_k(scores: np.ndarray, history: list[list[int]], k: int) -> list[list[int]]:
    """Best k items per row of `scores` (queries x items), skipping padding and owned items."""
    scores = scores.copy()
    scores[:, 0] = -np.inf
    for i, h in enumerate(history):
        if h:
            scores[i, h] = -np.inf
    part = np.argpartition(-scores, kth=k, axis=1)[:, :k]
    order = np.take_along_axis(scores, part, axis=1).argsort(axis=1)[:, ::-1]
    return np.take_along_axis(part, order, axis=1).tolist()


def rank(score_fn, history: list[list[int]], k: int, chunk: int = 2000) -> list[list[int]]:
    """Top-k for every query, scoring 2,000 queries at a time.

    A full queries x items score matrix for one period is about 3 GB; chunks keep it near 200 MB.
    """
    out = []
    for start in range(0, len(history), chunk):
        h = history[start : start + chunk]
        out += top_k(np.asarray(score_fn(h), dtype=np.float32), h, k)
    return out


def popularity_scores(item_idx: np.ndarray, ts: np.ndarray, start: int, n_items: int, days: int = 180) -> np.ndarray:
    """Purchases per item in the `days` before the period starts. Ignores who the shopper is."""
    recent = (ts < start) & (ts >= start - days * 86_400_000)
    return np.bincount(item_idx[recent], minlength=n_items).astype(float)


def text_profile_scores(
    history: list[list[int]], text_emb: np.ndarray, last: int = 20, decay: float = 0.9
) -> np.ndarray:
    """Cosine similarity between each item's text embedding and the shopper's recent items.

    The shopper is the recency-weighted mean of their last `last` items' embeddings. Needs no
    training, and works for brand-new games because every game has a description.
    """
    profiles = np.zeros((len(history), text_emb.shape[1]), dtype=np.float32)
    for i, h in enumerate(history):
        h = h[-last:]
        if h:
            w = decay ** np.arange(len(h))[::-1]
            profiles[i] = (w[:, None] * text_emb[h]).sum(0)
    norms = np.linalg.norm(profiles, axis=1, keepdims=True)
    profiles = np.divide(profiles, norms, out=np.zeros_like(profiles), where=norms > 0)
    return profiles @ text_emb.T


class ALS:
    """Matrix factorisation of the shopper x item purchase matrix (the `implicit` library).

    Learns a vector per item from who bought it together. Items with no training purchases
    have no vector, so ALS can never recommend a game released after training ended.
    """

    def __init__(self, factors: int = 64, iterations: int = 20, regularization: float = 0.05, seed: int = 0):
        from implicit.als import AlternatingLeastSquares

        self.model = AlternatingLeastSquares(
            factors=factors, iterations=iterations, regularization=regularization, random_state=seed
        )

    def fit(self, user_idx: np.ndarray, item_idx: np.ndarray, n_items: int):
        from implicit.nearest_neighbours import bm25_weight

        n_users = int(user_idx.max()) + 1
        m = sp.csr_matrix((np.ones(len(user_idx), dtype=np.float32), (user_idx, item_idx)), shape=(n_users, n_items))
        m.data = np.ones_like(m.data)  # repeat purchases count once
        self.known = np.zeros(n_items, dtype=bool)
        self.known[np.unique(item_idx)] = True
        self.model.fit(bm25_weight(m, K1=100, B=0.8).tocsr().astype(np.float32), show_progress=False)
        return self

    def scores(self, history: list[list[int]]) -> np.ndarray:
        """Score every item for each query by solving for the shopper's vector from their history."""
        n_items = len(self.known)
        rows = [[i for i in h if self.known[i]] for h in history]
        m = sp.csr_matrix(
            (
                np.ones(sum(map(len, rows)), dtype=np.float32),
                np.concatenate([r for r in rows] or [[]]).astype(int),
                np.r_[0, np.cumsum([len(r) for r in rows])],
            ),
            shape=(len(rows), n_items),
        )
        user_factors = self.model.recalculate_user(np.arange(len(rows)), m)
        out = np.asarray(user_factors) @ np.asarray(self.model.item_factors).T
        out[:, ~self.known] = -np.inf
        empty = np.array([len(r) == 0 for r in rows])
        out[empty] = -np.inf
        return out
