"""Stream the raw 15-minute smart-meter CSVs (≈4.6 GB) into one compact Parquet file,
and extract per-household appliance labels from the survey.

Only mechanical steps happen here (parsing, type conversion, de-duplication). Every
cleaning *decision* (which readings to drop, which months to use, label definition)
is studied and justified in the notebooks.

Usage:  python -m src.ingest
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (INTERIM_DIR, LABELS_FILE, READINGS_FILE, SMART_15MIN_FILES,
                        SURVEY_W1, SURVEY_W2, SURVEY_W3)

RAW_COLS = {"household_ID": "household_ID", "date": "date", "time": "time",
            "importkwh(kwh)": "import_kwh_reg", "exportkwh(kwh)": "export_kwh_reg",
            "powerfactor": "pf", "avgimportkw(kw)": "kw", "avgexportkw(kw)": "kw_export",
            "phaseainstvoltage(v)": "voltage"}


def _clean_chunk(ch: pd.DataFrame) -> pd.DataFrame:
    ch = ch.rename(columns=RAW_COLS)
    ts = pd.to_datetime(ch["date"].astype(str) + " " + ch["time"].astype(str).str[:8],
                        format="%Y-%m-%d %H:%M:%S", errors="coerce")
    out = pd.DataFrame({"household_ID": ch["household_ID"], "ts": ts})
    for c in ["kw", "kw_export", "pf", "voltage", "import_kwh_reg", "export_kwh_reg"]:
        out[c] = pd.to_numeric(ch[c], errors="coerce").astype("float32" if "reg" not in c else "float64")
    return out.dropna(subset=["ts"])


def ingest_readings(chunksize: int = 1_000_000) -> dict:
    """Memory-safe: each chunk is cleaned and appended to a Parquet dataset on disk
    (one part file per chunk), so RAM use stays at roughly one chunk."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    READINGS_FILE.mkdir(parents=True, exist_ok=True)
    for old in READINGS_FILE.glob("*.parquet"):
        old.unlink()
    stats = {"raw_rows": 0, "parsed_rows": 0, "part_files": 0}
    for f in SMART_15MIN_FILES:
        for i, ch in enumerate(pd.read_csv(f, usecols=list(RAW_COLS), chunksize=chunksize, dtype=str)):
            stats["raw_rows"] += len(ch)
            out = _clean_chunk(ch)
            out["household_ID"] = out["household_ID"].astype(str)
            stats["parsed_rows"] += len(out)
            pq.write_table(pa.Table.from_pandas(out, preserve_index=False),
                           READINGS_FILE / f"{f.stem}_{i:03d}.parquet", compression="zstd")
            stats["part_files"] += 1
        print(f"  {f.name}: done ({stats['raw_rows']:,} rows so far)", flush=True)
    return stats


def survey_labels() -> pd.DataFrame:
    """Appliance facts per household from survey waves 1-3 (labels are *decided* in notebook 01)."""
    hh = pd.read_csv(SURVEY_W1 / "w1_household_information_and_history.csv")
    lab = pd.DataFrame({"household_ID": hh.household_ID}).set_index("household_ID")
    ac1 = pd.read_csv(SURVEY_W1 / "w1_ac_roster.csv")
    ac1["hours"] = ac1.no_of_hours_ac_was_on_during_daytime_last_week.fillna(0) + \
        ac1.no_of_hours_ac_was_on_during_night_last_week.fillna(0)
    lab["n_acs_w1"] = ac1.groupby("household_ID").size()
    lab["ac_hours_week_w1"] = ac1.groupby("household_ID").hours.sum()
    lab["ac_inverter_any_w1"] = ac1.assign(inv=ac1.is_the_ac_inverter_or_not.eq("Yes")).groupby("household_ID").inv.any()
    for wave, folder, f in [("w2", SURVEY_W2, "w2_ac_roster.csv"), ("w3", SURVEY_W3, "w3_ac_roster.csv")]:
        r = pd.read_csv(folder / f)
        lab[f"n_acs_{wave}"] = r.groupby("household_ID").size()
        surveyed = pd.read_csv(folder / f"{wave}_household_information.csv").household_ID
        lab[f"in_{wave}"] = lab.index.isin(surveyed)
    gen = pd.read_csv(SURVEY_W1 / "w1_electricity_generation_water_heating_cooking.csv").set_index("household_ID")
    lab["water_heating"] = gen.water_heating_method_for_bathing
    lab["has_solar"] = gen.generate_electicity_using_solar_energy.eq("Yes")
    lab["grid_cooking"] = gen.electricity_from_national_grid_used_for_cooking.eq("Yes")
    lab["meter_type"] = hh.set_index("household_ID").type_of_electricity_meter
    lab["socio_economic_class"] = hh.set_index("household_ID").socio_economic_class
    lab["household_members"] = hh.set_index("household_ID").no_of_household_members
    lab["csc_area"] = hh.set_index("household_ID").electricity_provider_csc_area
    for c in ["n_acs_w1", "ac_hours_week_w1", "n_acs_w2", "n_acs_w3"]:
        lab[c] = lab[c].fillna(0)
    lab.loc[~lab.in_w2, "n_acs_w2"] = np.nan
    lab.loc[~lab.in_w3, "n_acs_w3"] = np.nan
    lab["ac_inverter_any_w1"] = lab["ac_inverter_any_w1"].fillna(False).astype(bool)
    dates = pd.read_csv(SURVEY_W1.parent / "survey_dates.csv", index_col=0).set_index("household_ID")
    for w in ["wave1", "wave2", "wave3"]:
        lab[f"date_{w}"] = pd.to_datetime(dates[w], format="%m/%d/%Y", errors="coerce")
    return lab.reset_index()


def main() -> None:
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    print("ingesting 15-minute readings ...")
    for k, v in ingest_readings().items():
        print(f"  {k:>12}: {v:,}")
    lab = survey_labels()
    lab.to_parquet(LABELS_FILE, index=False)
    print(f"survey labels: {len(lab):,} households -> {LABELS_FILE.name}")


if __name__ == "__main__":
    main()
