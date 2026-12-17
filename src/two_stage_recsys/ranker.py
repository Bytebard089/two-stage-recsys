"""Stage 2: reorder each shopper's 150 candidates with a LightGBM LambdaRank model.

Retrieval has to be fast over 25,000 games, so it only compares two vectors. The ranker sees
just 150 games per shopper and can afford richer evidence about each pair: how popular the game
is right now, whether it is new, whether its publisher and category match what the shopper buys.

Every feature is computed from data before the period starts. Metadata fields that were
crawled in 2023 (average rating, number of ratings) are left out on purpose: they count
reviews written during the test period and would leak the answer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DAY_MS = 86_400_000

FEATURE_GROUPS = {
    "retrieval": ["tt_score", "tt_rank"],
    "text similarity": ["text_sim"],
    "co-purchase (ALS)": ["als_score"],
    "popularity and age": ["pop_30d", "pop_180d", "pop_all", "age_days", "is_new"],
    "shopper and game context": ["price", "price_ratio", "store_share", "category_share", "history_len"],
}
FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]


class ItemStats:
    """Per-game popularity and age as of the start of a period."""

    def __init__(self, item_idx: np.ndarray, ts: np.ndarray, start: int, n_items: int):
        before = ts < start
        self.pop_all = np.bincount(item_idx[before], minlength=n_items)
        self.pop_30d = np.bincount(item_idx[before & (ts >= start - 30 * DAY_MS)], minlength=n_items)
        self.pop_180d = np.bincount(item_idx[before & (ts >= start - 180 * DAY_MS)], minlength=n_items)
        first = np.full(n_items, np.iinfo(np.int64).max)
        np.minimum.at(first, item_idx[before], ts[before])
        self.age_days = np.where(first < np.iinfo(np.int64).max, (start - first) / DAY_MS, np.nan)


def features(
    candidates: np.ndarray,
    cand_scores: np.ndarray,
    history: list[list[int]],
    text_emb: np.ndarray,
    als_scores: np.ndarray,
    stats: ItemStats,
    store: np.ndarray,
    category: np.ndarray,
    price: np.ndarray,
) -> pd.DataFrame:
    """One row per (shopper, candidate). `als_scores` is aligned with `candidates` (NaN if unknown)."""
    n_q, k = candidates.shape
    flat = candidates.ravel()
    rows = np.repeat(np.arange(n_q), k)

    # Text similarity between the candidate and the mean of the shopper's last 20 games,
    # one shopper at a time: all candidates' embeddings at once would be several GB.
    text_sim = np.zeros((n_q, k), dtype=np.float32)
    hist_len = np.zeros(n_q)
    mean_price = np.full(n_q, np.nan)
    store_share = np.zeros((n_q, k))
    cat_share = np.zeros((n_q, k))
    for i, h in enumerate(history):
        hist_len[i] = len(h)
        if not h:
            continue
        profile = text_emb[h[-20:]].mean(0)
        norm = np.linalg.norm(profile)
        if norm > 0:
            text_sim[i] = text_emb[candidates[i]] @ (profile / norm)
        p = price[h]
        if np.isfinite(p).any():
            mean_price[i] = np.nanmean(p)
        hs, hc = store[h], category[h]
        cs, cc = store[candidates[i]], category[candidates[i]]
        store_share[i] = [(hs == s).mean() if s else 0.0 for s in cs]
        cat_share[i] = [(hc == c).mean() if c else 0.0 for c in cc]

    cand_price = price[flat]
    return pd.DataFrame(
        {
            "query": rows,
            "item": flat,
            "tt_score": cand_scores.ravel(),
            "tt_rank": np.tile(np.arange(k), n_q),
            "text_sim": text_sim.ravel(),
            "als_score": als_scores.ravel(),
            "pop_30d": np.log1p(stats.pop_30d[flat]),
            "pop_180d": np.log1p(stats.pop_180d[flat]),
            "pop_all": np.log1p(stats.pop_all[flat]),
            "age_days": stats.age_days[flat],
            "is_new": (stats.pop_all[flat] == 0).astype(np.int8),
            "price": cand_price,
            "price_ratio": cand_price / np.repeat(mean_price, k),
            "store_share": store_share.ravel(),
            "category_share": cat_share.ravel(),
            "history_len": np.repeat(hist_len, k),
        }
    )


def labels(frame: pd.DataFrame, targets: list[set[int]]) -> np.ndarray:
    return np.array([item in targets[q] for q, item in zip(frame["query"], frame["item"], strict=True)], dtype=np.int8)


def train_ranker(frame: pd.DataFrame, y: np.ndarray, feature_names: list[str], seed: int = 0):
    """LambdaRank, early-stopped on NDCG@10 of a held-out fifth of the validation shoppers.

    Shoppers whose candidates contain none of their purchases teach the ranker nothing, so they
    are dropped from training (they still count in every evaluation).
    """
    from lightgbm import LGBMRanker, early_stopping

    has_pos = pd.Series(y).groupby(frame["query"].to_numpy()).transform("max").to_numpy() > 0
    frame, y = frame[has_pos], y[has_pos]
    queries = frame["query"].unique()
    rng = np.random.default_rng(seed)
    held = set(rng.choice(queries, size=len(queries) // 5, replace=False))
    is_held = frame["query"].isin(held).to_numpy()

    def groups(mask):
        return frame.loc[mask, "query"].value_counts(sort=False).reindex(frame.loc[mask, "query"].unique()).to_numpy()

    model = LGBMRanker(
        objective="lambdarank",
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.9,
        verbose=-1,
        random_state=seed,
    )
    model.fit(
        frame.loc[~is_held, feature_names],
        y[~is_held],
        group=groups(~is_held),
        eval_set=[(frame.loc[is_held, feature_names], y[is_held])],
        eval_group=[groups(is_held)],
        eval_at=[10],
        callbacks=[early_stopping(50, verbose=False)],
    )
    return model


def rerank(frame: pd.DataFrame, scores: np.ndarray, n_queries: int, k: int) -> list[list[int]]:
    out = frame[["query", "item"]].assign(s=scores).sort_values(["query", "s"], ascending=[True, False])
    ranked = out.groupby("query")["item"].apply(list)
    return [ranked.get(q, [])[:k] for q in range(n_queries)]
