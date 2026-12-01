"""Memory-efficient loading of the 15-minute readings (≈45 M rows)."""
from __future__ import annotations

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

from src.config import LABELS_FILE, READINGS_FILE


def load_readings(columns=("household_ID", "ts", "kw"), households=None, start=None, end=None) -> pd.DataFrame:
    """Read selected columns; household IDs come back as a pandas category (saves GBs of RAM)."""
    dset = ds.dataset(READINGS_FILE, format="parquet")
    flt = None
    if households is not None:
        flt = ds.field("household_ID").isin(list(households))
    if start is not None:
        f = ds.field("ts") >= pd.Timestamp(start)
        flt = f if flt is None else flt & f
    if end is not None:
        f = ds.field("ts") < pd.Timestamp(end)
        flt = f if flt is None else flt & f
    table = dset.to_table(columns=list(columns), filter=flt)
    if "household_ID" in columns:
        i = table.schema.get_field_index("household_ID")
        table = table.set_column(i, "household_ID", pc.dictionary_encode(table.column("household_ID")))
    return table.to_pandas()


def load_labels() -> pd.DataFrame:
    return pd.read_parquet(LABELS_FILE)
