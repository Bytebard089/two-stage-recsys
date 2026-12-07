"""Amazon Reviews 2023 (Video Games): download, the item catalogue, and one query per shopper per period.

The official benchmark split is by date: training interactions end in August 2021, the
validation period runs to July 2022 and the test period to September 2023. Every review is
treated as a purchase signal (implicit feedback); the star rating is not used as a label.
"""

from __future__ import annotations

import ast
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

BASE = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023"
FILES = {
    "train": f"{BASE}/benchmark/5core/timestamp_w_his/Video_Games.train.csv.gz",
    "valid": f"{BASE}/benchmark/5core/timestamp_w_his/Video_Games.valid.csv.gz",
    "test": f"{BASE}/benchmark/5core/timestamp_w_his/Video_Games.test.csv.gz",
    "meta": f"{BASE}/raw/meta_categories/meta_Video_Games.jsonl.gz",
}
DATA = Path("data")
RAW = DATA / "raw"
HISTORY_LEN = 50  # most recent items a query keeps; the 99th percentile history is 71


def raw_path(name: str) -> Path:
    return RAW / FILES[name].rsplit("/", 1)[1]


def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        path = raw_path(name)
        if not path.exists():
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(path)


def interactions(con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    """All three splits in one frame: user, item, timestamp (ms), split, history (list, oldest first)."""
    con = con or duckdb.connect()
    parts = []
    for split in ("train", "valid", "test"):
        df = con.execute(
            "SELECT user_id, parent_asin AS item, timestamp AS ts, coalesce(history, '') AS history "
            "FROM read_csv(?, header = true, types = {'history': 'VARCHAR', 'timestamp': 'BIGINT'})",
            [str(raw_path(split))],
        ).df()
        df["split"] = split
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    df["history"] = df["history"].str.split()
    return df.sort_values(["ts", "user_id"], kind="mergesort").reset_index(drop=True)


def _listish(value) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    try:
        out = ast.literal_eval(value)
        return out if isinstance(out, list) else [str(out)]
    except (ValueError, SyntaxError):
        return [str(value)]


def _price(value) -> float:
    try:
        return float(str(value).replace("$", "").replace(",", ""))
    except ValueError:
        return float("nan")


def item_text(row: dict) -> str:
    """Title, brand and categories first, then a little description: what a shopper reads first."""
    cats = [c for c in _listish(row.get("categories")) if c != "Video Games"]
    features = _listish(row.get("features"))[:3]
    description = " ".join(_listish(row.get("description")))[:400]
    parts = [row.get("title") or "", f"by {row['store']}" if row.get("store") else "", " / ".join(cats)]
    parts += features + [description]
    return ". ".join(p.strip() for p in parts if p and p.strip())[:1200]


def catalogue(item_ids: set[str]) -> pd.DataFrame:
    """Metadata for every item that appears in any split or history, in a fixed order."""
    import gzip

    rows = []
    with gzip.open(raw_path("meta"), "rt") as fh:
        for line in fh:
            d = json.loads(line)
            if d["parent_asin"] in item_ids:
                cats = [c for c in _listish(d.get("categories")) if c != "Video Games"]
                rows.append(
                    {
                        "item": d["parent_asin"],
                        "title": d.get("title") or d["parent_asin"],
                        "store": d.get("store") or "",
                        "category": cats[-1] if cats else "",
                        "price": _price(d.get("price")),
                        "text": item_text(d),
                    }
                )
    cat = pd.DataFrame(rows)
    missing = item_ids - set(cat["item"])
    if missing:  # items with no metadata still need a row so their index exists
        cat = pd.concat(
            [
                cat,
                pd.DataFrame(
                    {
                        "item": sorted(missing),
                        "title": sorted(missing),
                        "store": "",
                        "category": "",
                        "price": np.nan,
                        "text": sorted(missing),
                    }
                ),
            ],
            ignore_index=True,
        )
    return cat.sort_values("item").reset_index(drop=True)


@dataclass
class Queries:
    """One row per shopper in a period: what they had bought before it, and what they bought in it."""

    users: list[str]
    history: list[list[str]]  # items before the period, oldest first
    targets: list[set[str]]  # items bought during the period and not already in history


def period_queries(df: pd.DataFrame, split: str) -> Queries:
    rows = df[df["split"] == split]
    first = rows.groupby("user_id", sort=False).head(1)
    targets = rows.groupby("user_id")["item"].agg(set)
    users, history, target_sets = [], [], []
    for user, hist in zip(first["user_id"], first["history"], strict=True):
        t = targets[user] - set(hist)
        if t:
            users.append(user)
            history.append(list(hist))
            target_sets.append(t)
    return Queries(users, history, target_sets)


def period_start(df: pd.DataFrame, split: str) -> int:
    return int(df.loc[df["split"] == split, "ts"].min())
