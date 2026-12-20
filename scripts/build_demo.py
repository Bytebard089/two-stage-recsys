"""Step 5: write app/demo_data.json, everything the Streamlit demo shows. Run after evaluate.py.

60 random test shoppers with at least 3 past purchases, their 150 step-1 candidates, the ranker's
top 10 with the two features that pushed each one up most, and a shelf of random catalogue products.
"""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from two_stage_recsys import ranker, store

REASONS = {
    # Neutral on purpose: a positive contribution says the feature helped, not in which direction.
    "tt_score": "Matches their taste (step 1)",
    "tt_rank": "Matches their taste (step 1)",
    "text_sim": "Described like their purchases",
    "als_score": "Bought with their products",
    "pop_30d": "Recent sales",
    "pop_180d": "Recent sales",
    "pop_all": "Sales over time",
    "age_days": "Time on sale",
    "is_new": "Time on sale",
    "price": "Its price",
    "price_ratio": "Its price",
    "store_share": "Publisher they buy from",
    "category_share": "Category they buy",
}
SHELF_SIZE = 360


def top_reasons(contrib, feats, n=2):
    reasons = []
    for j in np.argsort(-contrib):
        label = REASONS.get(feats[j])
        if contrib[j] > 0 and label and label not in reasons:
            reasons.append(label)
        if len(reasons) == n:
            break
    return reasons


if __name__ == "__main__":
    cat, inter = store.load_catalogue(), store.load_interactions()
    q = store.load_queries("test")
    start = int(inter.loc[inter["split"] == "test", "ts"].min())
    stats = ranker.ItemStats(inter["item_idx"].to_numpy(), inter["ts"].to_numpy(), start, len(cat) + 1)
    is_new = stats.pop_all == 0
    is_game = (cat["category"] == "Games").to_numpy()

    frame = pd.read_parquet("data/features_test.parquet")
    booster = lgb.Booster(model_file="models/ranker.txt")
    feats = booster.feature_name()
    query = frame["query"].to_numpy()

    rng = np.random.default_rng(3)
    eligible = [i for i, h in enumerate(q.history) if len(h) >= 3]
    picks = sorted(rng.choice(eligible, size=60, replace=False).tolist())
    shoppers = []
    for i in picks:
        rows = frame[query == i].reset_index(drop=True)  # step-1 order: 100 taste matches, then 50 bestsellers
        rows["score"] = booster.predict(rows[feats])
        top = rows.sort_values("score", ascending=False).head(10)
        contrib = booster.predict(top[feats], pred_contrib=True)[:, :-1]
        recs = []
        for (pos, r), c in zip(top.iterrows(), contrib, strict=True):
            item = int(r["item"])
            it = cat.iloc[item - 1]
            recs.append(
                {
                    "title": it["title"],
                    "store": it["store"],
                    "new": bool(is_new[item]),
                    "bought": item in q.targets[i],
                    "from_popularity": bool(r["from_popularity"]),
                    "candidate_rank": int(pos),
                    "reasons": top_reasons(c, feats),
                }
            )
        items = rows["item"].to_numpy()
        hist = [{"title": cat.iloc[h - 1]["title"], "store": cat.iloc[h - 1]["store"]} for h in q.history[i][-6:]]
        shoppers.append(
            {
                "history": hist,
                "n_history": len(q.history[i]),
                "recs": recs,
                "n_bought_in_year": len(q.targets[i]),
                # One digit per candidate, in step-1 order: is it a game, and did it come from the bestseller top-up.
                "candidate_is_game": "".join("1" if is_game[t - 1] else "0" for t in items),
                "candidate_from_popularity": "".join(str(int(p)) for p in rows["from_popularity"]),
            }
        )

    shelf_items = rng.choice(len(cat), size=SHELF_SIZE, replace=False)
    shelf = [{"title": cat.iloc[k]["title"], "game": bool(is_game[k])} for k in shelf_items]

    results = json.loads(Path("reports/results.json").read_text())
    methods = list(results["bootstrap"]["ndcg@10"])
    methods.remove("_pairwise")
    demo = {"results": results, "methods": methods, "shoppers": shoppers, "shelf": shelf}
    Path("app/demo_data.json").write_text(json.dumps(demo))
    print(f"wrote app/demo_data.json: {len(shoppers)} shoppers, {len(shelf)} shelf products")
