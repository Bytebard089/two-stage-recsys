import numpy as np
import pytest

from two_stage_recsys.metrics import bootstrap, ndcg_at_k, recall_at_k


def test_recall_counts_share_of_purchases_found():
    ranked = [[1, 2, 3, 4], [5, 6, 7, 8]]
    targets = [{2, 9}, {8}]
    np.testing.assert_allclose(recall_at_k(ranked, targets, 2), [0.5, 0.0])
    np.testing.assert_allclose(recall_at_k(ranked, targets, 4), [0.5, 1.0])


def test_ndcg_rewards_early_hits_and_perfect_list_scores_one():
    assert ndcg_at_k([[1, 2, 3]], [{1}], 3)[0] == pytest.approx(1.0)
    assert ndcg_at_k([[2, 1, 3]], [{1}], 3)[0] == pytest.approx(1 / np.log2(3))
    assert ndcg_at_k([[1, 2, 9]], [{1, 2}], 3)[0] == pytest.approx(1.0)
    assert ndcg_at_k([[9, 8, 7]], [{1}], 3)[0] == 0.0


def test_bootstrap_is_paired_and_covers_the_mean():
    rng = np.random.default_rng(0)
    a = rng.random(2000)
    res = bootstrap({"a": a + 0.05, "b": a}, n_boot=200)
    assert res["a"]["low"] < res["a"]["mean"] < res["a"]["high"]
    # Same shoppers in every resample, so a constant gap wins every time.
    assert res["_pairwise"]["a"]["b"] == 1.0
