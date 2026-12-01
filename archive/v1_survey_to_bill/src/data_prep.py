"""Build the modelling dataset from raw RECON-SL files.

One row = one household x one billing month, with household
features engineered from the wave-1 survey (household info, demographics,
appliance / AC / fan / light / room rosters, generation & water heating).

Usage:  python -m src.data_prep
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (DATASET_FILE, FEATURES, INTERIM_FILE, MAX_KWH,
                        MODEL_MONTH_END, MODEL_MONTH_START, PROCESSED_DIR,
                        RAW_DIR, TARGET)

W1 = RAW_DIR / "survey_data" / "wave_1"
CONSUMPTION = RAW_DIR / "consumption_data" / "non_smart_meter" / "monthly_consumption.csv"


# ---------------------------------------------------------------- helpers
def _map_house_type(v: str) -> str:
    if v == "Single House - Single Floor":
        return "Single house - 1 floor"
    if v == "Single House - Double Floor":
        return "Single house - 2 floors"
    if v == "Single House - More than 2 floors":
        return "Single house - 3+ floors"
    if v in ("Flat", "Condominium/ Luxury apartments"):
        return "Flat / apartment"
    return "Other (annex, line room, twin, shanty)"


def _map_tenure(v: str) -> str:
    if v.startswith("Yes"):
        return "Owned"
    if "rent" in v and "paid" in v:
        return "Rented"
    return "Rent-free"


def _map_water_heating(v) -> str:
    if not isinstance(v, str) or v.startswith("None"):
        return "No hot water"
    if "solely by the grid" in v:
        return "Electric geyser (grid)"
    if "both by solar and the grid" in v:
        return "Solar + grid heater"
    if "solely by solar" in v:
        return "Solar heater"
    if "electric kettle" in v:
        return "Kettle / portable heater"
    return "Gas / firewood / other"


def _map_built(v: str) -> str:
    return {"In 2020 or After 2020": "2020+", "Don't know": "Unknown"}.get(v, v)


def _count(df: pd.DataFrame, name: str) -> pd.Series:
    return df.groupby("household_ID").size().rename(name)


# ---------------------------------------------------------------- features
def build_household_features() -> pd.DataFrame:
    hh = pd.read_csv(W1 / "w1_household_information_and_history.csv")
    gen = pd.read_csv(W1 / "w1_electricity_generation_water_heating_cooking.csv")
    demo = pd.read_csv(W1 / "w1_demographics.csv")
    apps = pd.read_csv(W1 / "w1_appliances.csv")
    acs = pd.read_csv(W1 / "w1_ac_roster.csv")
    fans = pd.read_csv(W1 / "w1_fan_roster.csv")
    lights = pd.read_csv(W1 / "w1_light_roster.csv")
    rooms = pd.read_csv(W1 / "w1_room_roster.csv", low_memory=False)

    f = pd.DataFrame({"household_ID": hh.household_ID})
    f["csc_area"] = hh.electricity_provider_csc_area.str.title()
    f["house_type"] = hh.type_of_house.map(_map_house_type)
    f["tenure"] = hh.own_the_house_or_living_on_rent.map(_map_tenure)
    f["socio_economic_class"] = hh.socio_economic_class.str.replace("SEC ", "", regex=False)
    f["built_period"] = hh.built_year_of_the_house.map(_map_built)
    f["floor_area_sqft"] = hh.floor_area
    f["household_members"] = hh.no_of_household_members
    f["monthly_expenditure_lkr"] = hh.total_monthly_expenditure_of_last_month
    f["home_business"] = (hh.is_there_business_carried_out_in_the_household == "Yes").astype(int)
    f = f.set_index("household_ID")

    # demographics
    d = demo.groupby("household_ID")
    f["children_under_15"] = d.age.apply(lambda a: int((a < 15).sum()))
    f["elders_60_plus"] = d.age.apply(lambda a: int((a >= 60).sum()))
    f["avg_hours_at_home_week"] = d.no_of_hours_stayed_at_home_during_last_week.mean().round(1)

    # rooms / ACs / fans / lights
    f["n_rooms"] = _count(rooms, "n")
    f["n_acs"] = _count(acs, "n")
    f["ac_hours_week"] = (acs.no_of_hours_ac_was_on_during_daytime_last_week.fillna(0)
                          + acs.no_of_hours_ac_was_on_during_night_last_week.fillna(0)
                          ).groupby(acs.household_ID).sum()
    f["n_fans"] = _count(fans, "n")
    f["fan_hours_week"] = (fans.no_of_hours_fan_was_on_during_daytime_last_week.fillna(0)
                           + fans.no_of_hours_fan_was_on_during_night_last_week.fillna(0)
                           ).groupby(fans.household_ID).sum()
    lights = lights.copy()
    w = lights.wattage_of_the_bulb.where(lights.wattage_of_the_bulb.between(1, 200))
    w = w.fillna(lights.assign(w=w).groupby("type_of_the_bulb").w.transform("median")).fillna(9)
    hrs = (lights.no_of_hours_bulb_was_on_during_daytime_last_week.fillna(0)
           + lights.no_of_hours_bulb_was_on_during_night_last_week.fillna(0))
    f["n_bulbs"] = _count(lights, "n")
    f["lighting_kwh_week"] = (w * hrs / 1000).groupby(lights.household_ID).sum().round(2)

    # appliances
    t = apps.appliance_type.fillna("")
    def n_of(mask, name):
        f[name] = apps[mask].groupby("household_ID").size()
    n_of(t == "Refrigerator", "n_refrigerators")
    n_of(t == "TV", "n_tvs")
    n_of(t.isin(["Laptops", "Computers"]), "n_computers")
    for col, mask in {
        "has_washing_machine": t == "Washing Machine",
        "has_water_pump": t == "Electric Water pump",
        "has_electric_cooktop": t.str.startswith("Electric cook tops"),
        "has_microwave_or_oven": t.isin(["Microwave", "Electric Oven"]),
        "has_electric_kettle": t == "Electric Kettle",
    }.items():
        f[col] = apps[mask].groupby("household_ID").size().gt(0).astype(int)

    # generation / water heating / cooking
    g = gen.set_index("household_ID")
    f["water_heating"] = g.water_heating_method_for_bathing.map(_map_water_heating)
    f["uses_grid_for_cooking"] = (g.electricity_from_national_grid_used_for_cooking == "Yes").astype(int)
    f["has_solar"] = (g.generate_electicity_using_solar_energy == "Yes").astype(int)

    count_cols = ["n_rooms", "n_acs", "ac_hours_week", "n_fans", "fan_hours_week", "n_bulbs",
                  "lighting_kwh_week", "n_refrigerators", "n_tvs", "n_computers",
                  "has_washing_machine", "has_water_pump", "has_electric_cooktop",
                  "has_microwave_or_oven", "has_electric_kettle", "children_under_15",
                  "elders_60_plus"]
    f[count_cols] = f[count_cols].fillna(0)
    return f.reset_index()


def load_consumption() -> pd.DataFrame:
    m = pd.read_csv(CONSUMPTION, dtype={"consumption": str})
    m["consumption_kwh"] = pd.to_numeric(m.consumption.str.replace(",", "", regex=False),
                                         errors="coerce")
    m["month_end"] = pd.to_datetime(m.month)
    return m.drop(columns=["consumption", "month"])


def build_full_dataset() -> pd.DataFrame:
    """All 25 billing months x all households, NOTHING filtered.

    Cleaning decisions (which months, zeros, extreme values, missing values)
    are studied in the notebooks and applied by `clean_dataset`.
    """
    cons = load_consumption()
    feats = build_household_features()
    df = cons.merge(feats, on="household_ID", how="left")
    df["month"] = df.month_end.dt.month
    df["billing_month"] = df.month_end.dt.strftime("%Y-%m")
    return df[["household_ID", "billing_month"] + FEATURES + [TARGET]]


def clean_dataset(df: pd.DataFrame, max_kwh: float | None = MAX_KWH) -> tuple[pd.DataFrame, dict]:
    """Apply the cleaning rules decided in notebooks 01-03 (see src/config.py)."""
    stats = {"rows_all_months": len(df)}
    month_end = pd.to_datetime(df.billing_month) + pd.offsets.MonthEnd(0)
    df = df[(month_end >= MODEL_MONTH_START) & (month_end <= MODEL_MONTH_END)]
    stats["rows_in_window"] = len(df)
    n = len(df); df = df.dropna(subset=[TARGET]); stats["dropped_missing_target"] = n - len(df)
    n = len(df); df = df[df[TARGET] > 0]; stats["dropped_zero_kwh"] = n - len(df)
    if max_kwh is not None:
        n = len(df); df = df[df[TARGET] <= max_kwh]; stats["dropped_above_max"] = n - len(df)
    stats["final_rows"] = len(df)
    stats["final_households"] = int(df.household_ID.nunique())
    return df.reset_index(drop=True), stats


def main() -> None:
    INTERIM_FILE.parent.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    full = build_full_dataset()
    full.to_csv(INTERIM_FILE, index=False)
    print(f"interim (unfiltered): {len(full):,} rows -> {INTERIM_FILE.name}")
    df, stats = clean_dataset(full)
    df.to_csv(DATASET_FILE, index=False)
    for k, v in stats.items():
        print(f"  {k:>24}: {v:,}")
    print(f"processed: {DATASET_FILE.name}")


if __name__ == "__main__":
    main()
