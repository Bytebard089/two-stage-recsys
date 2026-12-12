import numpy as np
import torch

from two_stage_recsys.two_tower import Config, TwoTower, item_vectors, pad_histories, train, user_vectors


def test_histories_are_right_aligned_and_truncated():
    out = pad_histories([[1, 2, 3], [], [4]], 2)
    np.testing.assert_array_equal(out, [[2, 3], [0, 0], [0, 4]])


def test_learns_clusters_and_places_an_unseen_game_by_its_text():
    """Games 1-10 and 11-20 form two clusters by text; shoppers stay inside one cluster.

    Game 21 never appears in training (no ID vector) but its text sits in cluster A, so a
    cluster-A shopper's vector should still prefer it over cluster-B games.
    """
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(2, 16))
    text = np.zeros((22, 16), dtype=np.float32)
    for i in range(1, 22):
        cluster = 0 if i <= 10 or i == 21 else 1
        text[i] = centers[cluster] + 0.3 * rng.normal(size=16)
    text[1:] /= np.linalg.norm(text[1:], axis=1, keepdims=True)
    id_of_item = np.r_[0, np.arange(1, 21), 0]

    hist, target = [], []
    for _ in range(3000):
        lo = 1 if rng.random() < 0.5 else 11
        seq = rng.integers(lo, lo + 10, size=6)
        hist.append(seq[:-1].tolist())
        target.append(int(seq[-1]))
    cfg = Config(dim=16, id_dim=8, hidden=32, history_len=8, batch_size=128, epochs=3, lr=5e-3)
    torch.manual_seed(0)
    model = TwoTower(text, id_of_item, cfg)
    counts = np.bincount(target, minlength=22).astype(float) + 1
    log = train(model, pad_histories(hist, cfg.history_len), np.array(target), counts)
    assert log[-1]["loss"] < log[0]["loss"]

    iv = item_vectors(model, 22)
    uv = user_vectors(model, [[1, 2, 3], [11, 12, 13]])
    s = uv @ iv.T
    assert s[0, 4:11].mean() > s[0, 14:21].mean()
    assert s[1, 14:21].mean() > s[1, 4:11].mean()
    assert s[0, 21] > s[0, 14:21].mean()
