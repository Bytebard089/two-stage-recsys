"""Step 2: stage 1. For each period, train a two-tower model on the 3 years before it and retrieve 150 candidates.

Candidates per shopper: the two-tower model's top 100, then the most popular recent games
they don't already have, up to 150. Popularity alone was the strongest single baseline on
validation (see reports/retrieval_tuning.json), so it gets a guaranteed share of the list.
The validation model only sees data before August 2021; the test model only data before July 2022.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch

from two_stage_recsys import store
from two_stage_recsys.baselines import popularity_scores, top_k
from two_stage_recsys.metrics import recall_at_k
from two_stage_recsys.two_tower import Config, TwoTower, item_vectors, pad_histories, train, user_vectors

CANDIDATES, FROM_TWO_TOWER = 150, 100
TRAIN_YEARS = 3
YEAR_MS = 365 * 86_400_000


def candidates_for(uv, iv, history, pop, chunk=2000):
    """Two-tower top 100, topped up with popular games to 150; returns items and their two-tower scores."""
    pop_order = np.argsort(-pop, kind="stable")
    out_items, out_scores, out_source = [], [], []
    for s in range(0, len(uv), chunk):
        sc = uv[s : s + chunk] @ iv.T
        h = history[s : s + chunk]
        tt = top_k(sc, h, CANDIDATES)
        for row, (ranked, hist) in enumerate(zip(tt, h, strict=True)):
            chosen = ranked[:FROM_TWO_TOWER]
            taken = set(chosen) | set(hist) | {0}
            extra = [int(i) for i in pop_order[: CANDIDATES * 2] if i not in taken][: CANDIDATES - len(chosen)]
            chosen += extra
            if len(chosen) < CANDIDATES:  # fewer popular games left than slots: fill from the model
                chosen += [i for i in ranked[FROM_TWO_TOWER:] if i not in set(chosen)][: CANDIDATES - len(chosen)]
            out_items.append(chosen)
            out_scores.append(sc[row, chosen])
            out_source.append(
                [0] * FROM_TWO_TOWER + [1] * len(extra) + [0] * (CANDIDATES - FROM_TWO_TOWER - len(extra))
            )
    return np.asarray(out_items, np.int32), np.asarray(out_scores, np.float32), np.asarray(out_source, np.int8)


def fit_for(period, inter, emb, n_items, cfg, probe=None):
    start = int(inter.loc[inter["split"] == period, "ts"].min())
    ts = inter["ts"].to_numpy()
    rows = inter[(ts < start) & (ts >= start - TRAIN_YEARS * YEAR_MS)]

    # Games in the training window get an ID vector; every other game is described by its text alone.
    seen = np.zeros(n_items, dtype=bool)
    seen[rows["item_idx"].to_numpy()] = True
    seen[np.concatenate([np.asarray(h, dtype=np.int64) for h in rows["history"] if len(h)])] = True
    seen[0] = False
    id_of_item = np.zeros(n_items, dtype=np.int64)
    id_of_item[seen] = np.arange(1, seen.sum() + 1)

    hist = pad_histories([list(h) for h in rows["history"]], cfg.history_len)
    target = rows["item_idx"].to_numpy().astype(np.int64)
    counts = np.bincount(target, minlength=n_items).astype(float) + 1.0

    on_epoch = None
    if probe is not None:
        ph, pt = probe

        def on_epoch(model):
            ranked = top_k(user_vectors(model, ph) @ item_vectors(model, n_items).T, ph, 50)
            return {"valid_recall@50": float(recall_at_k(ranked, pt, 50).mean())}

    model = TwoTower(emb, id_of_item, cfg)
    t0 = time.perf_counter()
    log = train(model, hist, target, counts, on_epoch=on_epoch)
    torch.save(
        {"state": model.state_dict(), "cfg": cfg.__dict__, "id_of_item": id_of_item}, f"models/two_tower_{period}.pt"
    )
    return (
        model,
        start,
        {"rows": len(rows), "items_with_id": int(seen.sum()), "epochs": log, "seconds": time.perf_counter() - t0},
    )


if __name__ == "__main__":
    cat, inter, emb = store.load_catalogue(), store.load_interactions(), store.load_text_emb()
    n_items = len(cat) + 1
    cfg = Config()
    Path("models").mkdir(exist_ok=True)
    report = {"config": cfg.__dict__, "train_years": TRAIN_YEARS, "periods": {}}
    for period in ("valid", "test"):
        q = store.load_queries(period)
        probe = None
        if period == "valid":
            rng = np.random.default_rng(0)
            pick = rng.choice(len(q.users), size=min(4000, len(q.users)), replace=False)
            probe = ([q.history[i] for i in pick], [q.targets[i] for i in pick])
        model, start, info = fit_for(period, inter, emb, n_items, cfg, probe)
        iv = item_vectors(model, n_items)
        uv = user_vectors(model, q.history)
        pop = popularity_scores(inter["item_idx"].to_numpy(), inter["ts"].to_numpy(), start, n_items)
        items, scores, source = candidates_for(uv, iv, q.history, pop)
        np.save(f"data/candidates_{period}.npy", items)
        np.save(f"data/candidate_scores_{period}.npy", scores)
        np.save(f"data/candidate_source_{period}.npy", source)
        np.save(f"data/item_vectors_{period}.npy", iv)
        np.save(f"data/user_vectors_{period}.npy", uv)
        info["candidate_recall@150"] = float(recall_at_k(items.tolist(), q.targets, CANDIDATES).mean())
        report["periods"][period] = info
        print(period, {k: v for k, v in info.items() if k != "epochs"}, flush=True)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/retrieval_training.json").write_text(json.dumps(report, indent=2))
