"""Stable, stratified household-level train/test split.

* Household-level: all of a home's readings sit on one side, so the model is always
  tested on homes it has never seen.
* Stratified: AC owners are only ~17.5% of homes, so each class is split 80/20 separately.
* Stable: the order inside each class comes from a hash of the household ID, so the split
  never changes when rows are filtered or the data is reloaded.
"""
from __future__ import annotations

import hashlib

import pandas as pd

from src.config import RANDOM_STATE

TEST_SIZE = 0.2


def _h(hid: str) -> int:
    return int(hashlib.md5(f"{RANDOM_STATE}-{hid}".encode()).hexdigest(), 16)


def test_households(labels: pd.Series) -> set:
    """labels: index = household_ID, values = class (e.g. has_ac). Returns the test-set IDs."""
    test = set()
    for _, ids in labels.groupby(labels).groups.items():
        ordered = sorted(ids, key=_h)
        test.update(ordered[: round(len(ordered) * TEST_SIZE)])
    return test
