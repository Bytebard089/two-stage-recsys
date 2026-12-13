"""Step 2: stage 1. Train the two-tower model on the training period and retrieve 150 candidates per shopper."""

import json
from pathlib import Path

import numpy as np
import torch

from two_stage_recsys import store
from two_stage_recsys.baselines import top_k
from two_stage_recsys.metrics import recall_at_k
from two_stage_recsys.two_tower import Config, TwoTower, item_vectors, pad_histories, train, user_vectors

CANDIDATES = 150

if __name__ == "__main__":
    cat, inter, emb = store.load_catalogue(), store.load_interactions(), store.load_text_emb()
    n_items = len(cat) + 1
    cfg = Config()
    start = int(inter.loc[inter["split"] == "valid", "ts"].min())
    rows = inter[inter["ts"] < start]

    # Games seen in training get an ID vector; every other game is described by its text alone.
    seen = np.zeros(n_items, dtype=bool)
    seen[rows["item_idx"].to_numpy()] = True
    seen[0] = False
    id_of_item = np.zeros(n_items, dtype=np.int64)
    id_of_item[seen] = np.arange(1, seen.sum() + 1)

    hist = pad_histories([list(h) for h in rows["history"]], cfg.history_len)
    target = rows["item_idx"].to_numpy().astype(np.int64)
    counts = np.bincount(target, minlength=n_items).astype(float) + 1.0
    model = TwoTower(emb, id_of_item, cfg)
    log = train(model, hist, target, counts)
    Path("models").mkdir(exist_ok=True)
    torch.save({"state": model.state_dict(), "cfg": cfg.__dict__, "id_of_item": id_of_item}, "models/two_tower.pt")

    iv = item_vectors(model, n_items)
    report = {"config": cfg.__dict__, "rows": len(rows), "epochs": log, "periods": {}}
    for period in ("valid", "test"):
        q = store.load_queries(period)
        uv = user_vectors(model, q.history)
        items, scores = [], []
        for s in range(0, len(uv), 2000):
            sc = uv[s : s + 2000] @ iv.T
            for row, ranked in enumerate(top_k(sc, q.history[s : s + 2000], CANDIDATES)):
                items.append(ranked)
                scores.append(sc[row, ranked])
        np.save(f"data/candidates_{period}.npy", np.asarray(items, np.int32))
        np.save(f"data/candidate_scores_{period}.npy", np.asarray(scores, np.float32))
        report["periods"][period] = {"candidate_recall@150": float(recall_at_k(items, q.targets, CANDIDATES).mean())}
        print(period, report["periods"][period], flush=True)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/retrieval_training.json").write_text(json.dumps(report, indent=2))
