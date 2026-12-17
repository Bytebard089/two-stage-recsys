import numpy as np

from two_stage_recsys.ranker import DAY_MS, FEATURES, ItemStats, features, labels, rerank


def test_item_stats_ignore_anything_after_the_period_starts():
    items = np.array([1, 1, 2, 3])
    ts = np.array([1, 25, 29, 40]) * DAY_MS
    st = ItemStats(items, ts, start=30 * DAY_MS, n_items=4)
    np.testing.assert_array_equal(st.pop_all, [0, 2, 1, 0])
    np.testing.assert_array_equal(st.pop_30d, [0, 2, 1, 0])
    assert st.age_days[1] == 29 and np.isnan(st.age_days[3])


def test_features_have_one_row_per_candidate_and_match_history():
    n_items = 6
    emb = np.eye(n_items, 4, dtype=np.float32)
    candidates = np.array([[2, 3], [4, 5]])
    st = ItemStats(np.array([2, 2, 4]), np.array([1, 2, 3]) * DAY_MS, start=10 * DAY_MS, n_items=n_items)
    store = np.array(["", "Nintendo", "Nintendo", "Sony", "Sony", ""])
    cat = np.array(["", "RPG", "RPG", "Racing", "RPG", ""])
    price = np.array([np.nan, 10, 20, np.nan, 40, 50.0])
    f = features(candidates, np.zeros((2, 2)), [[1], []], emb, np.full((2, 2), np.nan), st, store, cat, price)
    assert len(f) == 4 and set(FEATURES) <= set(f.columns)
    row = f[(f["query"] == 0) & (f["item"] == 2)].iloc[0]
    assert row["store_share"] == 1.0 and row["category_share"] == 1.0 and row["price_ratio"] == 2.0
    assert f[(f["query"] == 0) & (f["item"] == 3)].iloc[0]["is_new"] == 1
    assert f[f["query"] == 1]["history_len"].eq(0).all()


def test_labels_and_rerank():
    import pandas as pd

    frame = pd.DataFrame({"query": [0, 0, 0, 1, 1], "item": [5, 6, 7, 8, 9]})
    np.testing.assert_array_equal(labels(frame, [{6}, {9}]), [0, 1, 0, 0, 1])
    assert rerank(frame, np.array([0.1, 0.9, 0.5, 0.2, 0.3]), 2, 2) == [[6, 7], [9, 8]]
