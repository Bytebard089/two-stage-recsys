import numpy as np

from two_stage_recsys.baselines import ALS, popularity_scores, rank, text_profile_scores, top_k


def test_top_k_skips_padding_and_owned_items():
    scores = np.array([[9.0, 5, 4, 3, 2], [9.0, 1, 2, 3, 4]])
    assert top_k(scores, [[1], []], 2) == [[2, 3], [4, 3]]


def test_chunked_ranking_matches_one_shot():
    rng = np.random.default_rng(0)
    scores = rng.random((50, 30)).astype(np.float32)
    history = [[int(i % 29) + 1] for i in range(50)]
    rows = {id(h): i for i, h in enumerate(history)}
    chunked = rank(lambda h: scores[[rows[id(x)] for x in h]], history, 5, chunk=7)
    assert chunked == top_k(scores, history, 5)


def test_popularity_uses_only_the_window_before_the_period():
    day = 86_400_000
    items = np.array([1, 1, 2, 3])
    ts = np.array([10 * day, 11 * day, 2 * day, 20 * day])  # item 3 is bought after the period starts
    pop = popularity_scores(items, ts, start=12 * day, n_items=4, days=5)
    np.testing.assert_array_equal(pop, [0, 2, 0, 0])


def test_text_profile_prefers_similar_games():
    emb = np.array([[0, 0], [1, 0], [0.9, 0.1], [0, 1]], dtype=np.float32)
    emb[1:] /= np.linalg.norm(emb[1:], axis=1, keepdims=True)
    s = text_profile_scores([[1]], emb)
    assert s[0, 2] > s[0, 3]


def test_als_finds_co_purchases_and_never_scores_unseen_games():
    # Shoppers 0-49 buy games 1 and 2 together; 50-99 buy 3 and 4. Game 5 is never bought.
    users = np.repeat(np.arange(100), 2)
    items = np.array([[1, 2] if u < 50 else [3, 4] for u in range(100)]).ravel()
    als = ALS(factors=8, iterations=10).fit(users, items, n_items=6)
    s = als.scores([[1], []])
    assert s[0, 2] > s[0, 3] and s[0, 2] > s[0, 4]
    assert np.isneginf(s[0, 5])
    assert np.isneginf(s[1]).all()
