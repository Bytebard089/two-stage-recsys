"""Step 3: stage 2. Build features for every (shopper, candidate) pair, train LambdaRank on the validation period.

Also trains one ranker per feature group with that group removed (the ablation), and writes
the test-period features so evaluate.py can score them. Nothing here looks at test labels.
"""

import json
from pathlib import Path

import numpy as np

from two_stage_recsys import ranker, store
from two_stage_recsys.baselines import ALS


def period_features(period, inter, cat, emb):
    start = int(inter.loc[inter["split"] == period, "ts"].min())
    before = inter[inter["ts"] < start]
    n_items = len(cat) + 1
    q = store.load_queries(period)
    cands = np.load(f"data/candidates_{period}.npy")
    scores = np.load(f"data/candidate_scores_{period}.npy")

    users = before["user_id"].astype("category").cat.codes.to_numpy()
    als = ALS().fit(users, before["item_idx"].to_numpy(), n_items)
    als_c = np.empty(cands.shape, dtype=np.float32)
    for s in range(0, len(cands), 2000):
        full = als.scores(q.history[s : s + 2000])
        als_c[s : s + 2000] = np.take_along_axis(full, cands[s : s + 2000], axis=1)
    als_c[~np.isfinite(als_c)] = np.nan  # unknown game or shopper with no history

    stats = ranker.ItemStats(inter["item_idx"].to_numpy(), inter["ts"].to_numpy(), start, n_items)
    pad = lambda col, fill: np.r_[[fill], cat[col].to_numpy()]  # noqa: E731  index 0 is padding
    frame = ranker.features(
        cands,
        scores,
        q.history,
        emb,
        als_c,
        stats,
        pad("store", ""),
        pad("category", ""),
        pad("price", np.nan).astype(float),
    )
    frame["from_popularity"] = np.load(f"data/candidate_source_{period}.npy").ravel()
    return frame, q


if __name__ == "__main__":
    cat, inter, emb = store.load_catalogue(), store.load_interactions(), store.load_text_emb()
    Path("models").mkdir(exist_ok=True)

    valid, qv = period_features("valid", inter, cat, emb)
    yv = ranker.labels(valid, qv.targets)
    full = ranker.train_ranker(valid, yv, ranker.FEATURES)
    full.booster_.save_model("models/ranker.txt")
    report = {
        "valid_rows": len(valid),
        "valid_positive_rate": float(yv.mean()),
        "best_iteration": int(full.best_iteration_),
        "gain_importance": dict(
            sorted(
                zip(ranker.FEATURES, full.booster_.feature_importance("gain").round(1).tolist(), strict=True),
                key=lambda kv: -kv[1],
            )
        ),
        "ablation_iterations": {},
    }
    for group, cols in ranker.FEATURE_GROUPS.items():
        keep = [f for f in ranker.FEATURES if f not in cols]
        m = ranker.train_ranker(valid, yv, keep)
        m.booster_.save_model(f"models/ranker_without_{group.replace(' ', '_').replace('(', '').replace(')', '')}.txt")
        report["ablation_iterations"][group] = int(m.best_iteration_)
        print("trained without", group, flush=True)

    test, _ = period_features("test", inter, cat, emb)
    test.to_parquet("data/features_test.parquet")
    Path("reports/ranker_training.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "ablation_iterations"}, indent=1))
