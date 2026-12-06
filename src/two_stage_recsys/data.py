"""Amazon Reviews 2023 (Video Games): download, the item catalogue, and one query per shopper per period.

The official benchmark split is by date: training interactions end in August 2021, the
validation period runs to July 2022 and the test period to September 2023. Every review is
treated as a purchase signal (implicit feedback); the star rating is not used as a label.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import duckdb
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
