"""Download the SAID-HAT dataset (CC BY-SA 4.0) from Hugging Face into data/raw/said_hat.

Usage:  python -m src.download
"""
from __future__ import annotations

import glob

import pandas as pd
from huggingface_hub import snapshot_download

from src.config import HF_DATASET, RAW_DIR


def load_raw() -> pd.DataFrame:
    """All splits of all three domains as one table (the official split is kept in the 'split' column)."""
    files = sorted(glob.glob(str(RAW_DIR / "data" / "*" / "*.parquet")))
    if not files:
        raise FileNotFoundError("run `python -m src.download` first")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def main() -> None:
    snapshot_download(HF_DATASET, repo_type="dataset", local_dir=RAW_DIR)
    df = load_raw()
    print(f"{len(df):,} texts | {df.columns.tolist()}")


if __name__ == "__main__":
    main()
