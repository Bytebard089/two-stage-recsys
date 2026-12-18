"""Step 4: score every method on the test year (July 2022 to September 2023) and write the reports.

Shoppers with no history get popular games from the text and ALS baselines, which cannot
score them otherwise; the two-tower model has its own learned answer for them.
"""

import json
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from two_stage_recsys import ranker, store  # noqa: E402
from two_stage_recsys.baselines import ALS, popularity_scores, rank, text_profile_scores, top_k  # noqa: E402
from two_stage_recsys.metrics import bootstrap, ndcg_at_k, recall_at_k  # noqa: E402

METHODS = ["Popularity", "Text similarity", "ALS", "Two-tower", "Two-stage (two-tower + ranker)"]


def scores_with_fallback(fn, pop):
    def wrapped(h):
        s = np.asarray(fn(h), dtype=np.float32)
        s[~np.isfinite(s)] = -1e9
        empty = np.array([len(x) == 0 for x in h])
        s[empty] = pop
        return s + 1e-6 * pop  # break ties by popularity

    return wrapped


if __name__ == "__main__":
    cat, inter, emb = store.load_catalogue(), store.load_interactions(), store.load_text_emb()
    n_items = len(cat) + 1
    q = store.load_queries("test")
    start = int(inter.loc[inter["split"] == "test", "ts"].min())
    items, ts = inter["item_idx"].to_numpy(), inter["ts"].to_numpy()
    before = inter[ts < start]
    pop = popularity_scores(items, ts, start, n_items).astype(np.float32)

    ranked = {}
    ranked["Popularity"] = rank(lambda h: np.tile(pop, (len(h), 1)), q.history, 50)
    ranked["Text similarity"] = rank(scores_with_fallback(lambda h: text_profile_scores(h, emb), pop), q.history, 50)
    als = ALS().fit(before["user_id"].astype("category").cat.codes.to_numpy(), before["item_idx"].to_numpy(), n_items)
    ranked["ALS"] = rank(scores_with_fallback(als.scores, pop), q.history, 50)
    uv, iv = np.load("data/user_vectors_test.npy"), np.load("data/item_vectors_test.npy")
    ranked["Two-tower"] = [
        r for s in range(0, len(uv), 2000) for r in top_k(uv[s : s + 2000] @ iv.T, q.history[s : s + 2000], 50)
    ]

    frame = __import__("pandas").read_parquet("data/features_test.parquet")
    booster = lgb.Booster(model_file="models/ranker.txt")
    final_scores = booster.predict(frame[booster.feature_name()])
    ranked["Two-stage (two-tower + ranker)"] = ranker.rerank(frame, final_scores, len(q.users), 50)

    stats = ranker.ItemStats(items, ts, start, n_items)
    is_new = stats.pop_all == 0
    per_user = {
        m: {
            "recall@10": recall_at_k(ranked[m], q.targets, 10),
            "recall@50": recall_at_k(ranked[m], q.targets, 50),
            "ndcg@10": ndcg_at_k(ranked[m], q.targets, 10),
        }
        for m in METHODS
    }

    new_t = [{t for t in T if is_new[t]} for T in q.targets]
    old_t = [{t for t in T if not is_new[t]} for T in q.targets]
    has_new = [i for i, t in enumerate(new_t) if t]
    has_old = [i for i, t in enumerate(old_t) if t]
    split = {
        m: {
            "new_games_recall@50": float(
                recall_at_k([ranked[m][i] for i in has_new], [new_t[i] for i in has_new], 50).mean()
            ),
            "existing_games_recall@50": float(
                recall_at_k([ranked[m][i] for i in has_old], [old_t[i] for i in has_old], 50).mean()
            ),
        }
        for m in METHODS
    }

    boot = {
        metric: bootstrap({m: per_user[m][metric] for m in METHODS}) for metric in ("ndcg@10", "recall@50", "recall@10")
    }

    ablation = {}
    full_ndcg = per_user[METHODS[-1]]["ndcg@10"].mean()
    for group in ranker.FEATURE_GROUPS:
        name = group.replace(" ", "_").replace("(", "").replace(")", "")
        b = lgb.Booster(model_file=f"models/ranker_without_{name}.txt")
        r = ranker.rerank(frame, b.predict(frame[b.feature_name()]), len(q.users), 50)
        nd = ndcg_at_k(r, q.targets, 10).mean()
        ablation[group] = {"ndcg@10": float(nd), "change": float(nd - full_ndcg)}

    total_targets = sum(map(len, q.targets))
    results = {
        "n_shoppers": len(q.users),
        "n_purchases": total_targets,
        "share_purchases_new_games": float(sum(len(t) for t in new_t) / total_targets),
        "catalogue_size": n_items - 1,
        "candidates_per_shopper": int(frame.groupby("query").size().iloc[0]),
        "candidate_recall@150": float(
            recall_at_k(frame.groupby("query")["item"].apply(list).tolist(), q.targets, 150).mean()
        ),
        "bootstrap": boot,
        "by_game_age": split,
        "ablation": ablation,
        "gain_importance": json.loads(Path("reports/ranker_training.json").read_text())["gain_importance"],
    }
    Path("reports/results.json").write_text(json.dumps(results, indent=2))

    lines = [
        f"# Results on the test year\n\n{len(q.users):,} shoppers, {total_targets:,} purchases, "
        f"{results['share_purchases_new_games']:.0%} of them games with no sales before the test year.\n",
        "| Method | NDCG@10 [95% CI] | Recall@10 | Recall@50 | Recall@50, new games | Recall@50, existing games |",
        "|---|---|---|---|---|---|",
    ]
    for m in METHODS:
        nd, r10, r50 = boot["ndcg@10"][m], boot["recall@10"][m], boot["recall@50"][m]
        lines.append(
            f"| {m} | {nd['mean']:.4f} [{nd['low']:.4f}, {nd['high']:.4f}] | {r10['mean']:.4f} | {r50['mean']:.4f} | "
            f"{split[m]['new_games_recall@50']:.4f} | {split[m]['existing_games_recall@50']:.4f} |"
        )
    lines += [
        "\n## Ablation: the ranker retrained without one feature group\n",
        "| Removed | NDCG@10 | Change |",
        "|---|---|---|",
    ]
    lines += [f"| {g} | {a['ndcg@10']:.4f} | {a['change']:+.4f} |" for g, a in ablation.items()]
    Path("reports/results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("paired NDCG@10, two-stage beats:", {k: v for k, v in boot["ndcg@10"]["_pairwise"][METHODS[-1]].items()})

    # Figure for the README: NDCG@10 per method, and recall on new vs existing games.
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=150)
    y = np.arange(len(METHODS))
    axes[0].barh(y, [boot["ndcg@10"][m]["mean"] for m in METHODS], color=["#a8a29e"] * 4 + ["#c2410c"])
    axes[0].errorbar(
        [boot["ndcg@10"][m]["mean"] for m in METHODS],
        y,
        fmt="none",
        ecolor="#1c2733",
        xerr=[
            [boot["ndcg@10"][m]["mean"] - boot["ndcg@10"][m]["low"] for m in METHODS],
            [boot["ndcg@10"][m]["high"] - boot["ndcg@10"][m]["mean"] for m in METHODS],
        ],
    )
    axes[0].set(yticks=y, yticklabels=METHODS, title="NDCG@10 on the test year (95% CI)")
    w = 0.38
    axes[1].barh(
        y - w / 2, [split[m]["existing_games_recall@50"] for m in METHODS], w, color="#1f3a68", label="Existing games"
    )
    axes[1].barh(y + w / 2, [split[m]["new_games_recall@50"] for m in METHODS], w, color="#c2410c", label="New games")
    axes[1].set(yticks=y, yticklabels=[], title="Recall@50: existing vs new games")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig("reports/figures/results.png")
