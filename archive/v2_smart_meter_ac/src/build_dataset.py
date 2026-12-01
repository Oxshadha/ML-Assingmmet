"""Build the published modelling table: one row of load-signature features per smart meter.

Settings come from notebooks 01-04 (days with >= 90 readings, spikes > 15 kW dropped, all
history). Labels (AC ownership in survey wave 1) are attached where the home was surveyed.
The split column marks the locked test homes (stable, stratified; notebook 02).

Usage:  python -m src.build_dataset
"""
from __future__ import annotations

import pandas as pd

from src.config import GROUP, PROCESSED_DIR
from src.data import load_labels, load_readings
from src.features import FeatureConfig, household_features
from src.split import test_households

DATASET_FILE = PROCESSED_DIR / "smart_meter_ac_features.csv"


def build() -> pd.DataFrame:
    r = load_readings(("household_ID", "ts", "kw", "pf", "kw_export"))
    f = household_features(r, FeatureConfig())
    lab = load_labels().set_index(GROUP)
    # same population as notebook 02 (all metered, surveyed homes) so the locked test set is identical
    lab = lab[lab.index.isin(set(r[GROUP].unique()))]
    lab["has_ac"] = (lab.n_acs_w1 > 0).astype(int)
    test_ids = test_households(lab.has_ac.astype(bool))
    keep = ["has_ac", "n_acs_w1", "ac_inverter_any_w1", "has_solar", "socio_economic_class", "household_members"]
    out = f.join(lab[keep], how="left")
    out["labelled"] = out.has_ac.notna()
    out["split"] = "unlabelled"
    out.loc[out.labelled, "split"] = "train"
    out.loc[out.index.isin(test_ids), "split"] = "test"
    changed = lab.index[lab.in_w2 & ((lab.n_acs_w1 > 0) != (lab.n_acs_w2 > 0))]
    out["ac_status_changed_w1_w2"] = out.index.isin(changed)
    return out.reset_index()


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df = build()
    df.to_csv(DATASET_FILE, index=False)
    print(df.split.value_counts().to_dict(), "| columns:", df.shape[1], "->", DATASET_FILE.name)


if __name__ == "__main__":
    main()
