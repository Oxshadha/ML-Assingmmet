"""Pick a small set of real meters for the app demo and store their 15-minute readings.

Covers every outcome type on the locked test homes (found AC, missed AC, false alarm,
cleared) plus unsurveyed meters, so the deployed app works without the 4.6 GB raw data.

Usage:  python -m src.make_demo
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.build_dataset import DATASET_FILE
from src.config import GROUP, ROOT
from src.data import load_readings
from src.features import MODEL_FEATURES
from src.predict import artifacts

DEMO_DIR = ROOT / "data" / "demo"


def main() -> None:
    D = pd.read_csv(DATASET_FILE).set_index(GROUP)
    D["p"] = artifacts()["ebm"].predict_proba(D[MODEL_FEATURES])[:, 1]
    t = artifacts()["meta"]["thresholds"]["ebm"]["balanced"]
    te = D[(D.split == "test") & (D.n_days >= 60)]
    pick, rng = {}, np.random.default_rng(7)
    groups = {"found AC (survey: has AC)": te[(te.has_ac == 1) & (te.p >= t)], "missed AC (survey: has AC)": te[(te.has_ac == 1) & (te.p < t)],
              "false alarm (survey: no AC)": te[(te.has_ac == 0) & (te.p >= t)], "no AC (survey: no AC)": te[(te.has_ac == 0) & (te.p < t)]}
    for name, g in groups.items():
        for i, hid in enumerate(g.sample(min(2, len(g)), random_state=1).index):
            pick[hid] = name
    un = D[(D.split == "unlabelled") & (D.n_days >= 60)]
    for hid in list(un.nlargest(30, "p").sample(2, random_state=2).index) + list(un[un.p < .1].sample(2, random_state=3).index):
        pick[hid] = "unsurveyed meter"
    r = load_readings(("household_ID", "ts", "kw", "pf", "kw_export"), households=list(pick))
    names = {hid: f"Demo home {i + 1:02d}" for i, hid in enumerate(pick)}
    r["household_ID"] = r["household_ID"].astype(str)
    r.to_parquet(DEMO_DIR / "demo_readings.parquet", index=False, compression="zstd")
    (DEMO_DIR / "demo_homes.json").write_text(json.dumps([{"household_ID": h, "name": names[h], "group": g,
                                                         "survey_has_ac": None if pd.isna(D.loc[h, "has_ac"]) else bool(D.loc[h, "has_ac"])}
                                                        for h, g in pick.items()], indent=2))
    print(f"{len(pick)} demo homes, {len(r):,} readings -> {DEMO_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
