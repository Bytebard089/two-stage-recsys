"""Step 1: download the data, build the catalogue, embed every game's text, and save one query per shopper."""

import time

import numpy as np
import pandas as pd

from two_stage_recsys import data, store
from two_stage_recsys.embed import embed_texts

if __name__ == "__main__":
    data.download()
    df = data.interactions()
    item_ids = set(df["item"]) | {i for h in df["history"] for i in h}
    cat = data.catalogue(item_ids)
    cat.insert(0, "idx", np.arange(1, len(cat) + 1))  # 0 is reserved for padding
    index = dict(zip(cat["item"], cat["idx"], strict=True))
    cat.to_parquet(store.CATALOGUE)

    pd.DataFrame(
        {
            "user_id": df["user_id"],
            "item_idx": df["item"].map(index).astype(np.int32),
            "ts": df["ts"],
            "split": df["split"],
            "history": [[index[i] for i in h] for h in df["history"]],
        }
    ).to_parquet(store.INTERACTIONS)

    for split in ("valid", "test"):
        q = store.encode(data.period_queries(df, split), index)
        store.save_queries(split, q)
        new = sum(len(h) == 0 for h in q.history)
        print(f"{split}: {len(q.users):,} shoppers, {sum(map(len, q.targets)):,} purchases, {new:,} with no history")

    start = time.perf_counter()
    emb = embed_texts(cat["text"].tolist())
    np.save(store.TEXT_EMB, np.vstack([np.zeros((1, emb.shape[1]), dtype=np.float32), emb]))
    print(
        f"catalogue: {len(cat):,} games, {cat['price'].notna().mean():.0%} with a price; "
        f"embedded in {time.perf_counter() - start:.0f}s"
    )
