"""Ranking metrics per shopper, and a bootstrap over shoppers for intervals and paired comparisons.

A shopper can buy several items in a period, so both metrics allow many relevant items:
- Recall@K: share of the shopper's purchases that appear in the top K.
- NDCG@K: like recall, but a hit at position 1 counts more than a hit at position K
  (each hit is discounted by log2(position + 1)), scaled so a perfect list scores 1.
"""

from __future__ import annotations

import numpy as np


def recall_at_k(ranked: list[list[int]], targets: list[set[int]], k: int) -> np.ndarray:
    return np.array([len(set(r[:k]) & t) / len(t) for r, t in zip(ranked, targets, strict=True)])


def ndcg_at_k(ranked: list[list[int]], targets: list[set[int]], k: int) -> np.ndarray:
    discounts = 1 / np.log2(np.arange(2, k + 2))
    out = np.empty(len(ranked))
    for i, (r, t) in enumerate(zip(ranked, targets, strict=True)):
        gains = np.array([1.0 if item in t else 0.0 for item in r[:k]])
        ideal = discounts[: min(len(t), k)].sum()
        out[i] = (gains * discounts[: len(gains)]).sum() / ideal
    return out


def bootstrap(per_user: dict[str, np.ndarray], n_boot: int = 1000, seed: int = 0) -> dict:
    """Mean of each method's per-shopper scores with a 95% interval, resampling shoppers.

    The same resampled shoppers are used for every method, so differences are paired.
    """
    rng = np.random.default_rng(seed)
    names = list(per_user)
    n = len(per_user[names[0]])
    idx = rng.integers(0, n, size=(n_boot, n))
    means = {m: per_user[m][idx].mean(axis=1) for m in names}
    out = {}
    for m in names:
        lo, hi = np.percentile(means[m], [2.5, 97.5])
        out[m] = {"mean": float(per_user[m].mean()), "low": float(lo), "high": float(hi)}
    out["_pairwise"] = {a: {b: float(np.mean(means[a] > means[b])) for b in names if b != a} for a in names}
    return out
