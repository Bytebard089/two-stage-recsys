"""Prepared data on disk: the catalogue, interactions as item indices, text embeddings, and queries."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DATA, Queries

CATALOGUE = DATA / "catalogue.parquet"
INTERACTIONS = DATA / "interactions.parquet"
TEXT_EMB = DATA / "item_text_emb.npy"


def queries_path(split: str) -> Path:
    return DATA / f"queries_{split}.pkl"


@dataclass
class Encoded:
    """Queries with items as catalogue indices (1..N; 0 is padding)."""

    users: list[str]
    history: list[list[int]]
    targets: list[set[int]]


def encode(q: Queries, index: dict[str, int]) -> Encoded:
    return Encoded(q.users, [[index[i] for i in h] for h in q.history], [{index[i] for i in t} for t in q.targets])


def save_queries(split: str, enc: Encoded) -> None:
    queries_path(split).write_bytes(pickle.dumps(enc))


def load_queries(split: str) -> Encoded:
    return pickle.loads(queries_path(split).read_bytes())


def load_catalogue() -> pd.DataFrame:
    return pd.read_parquet(CATALOGUE)


def load_interactions() -> pd.DataFrame:
    return pd.read_parquet(INTERACTIONS)


def load_text_emb() -> np.ndarray:
    return np.load(TEXT_EMB)
