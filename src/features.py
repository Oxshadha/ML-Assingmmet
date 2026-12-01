"""Domain-driven feature engineering.

Real-world idea: an energy auditor estimates a bill bottom-up,
    monthly kWh  ≈  Σ  power (kW) × hours used per month
for each appliance. The survey gives us hours for ACs, fans and lights, and
counts for fridges, so we can build rough "engineering estimates" of each
end-use. Ratios per person capture wealth and crowding, which plain counts miss.

The power values are typical nameplate figures (approximations, not measured):
  - split AC (9,000-12,000 BTU)  ≈ 1.0 kW while running
  - ceiling / pedestal fan        ≈ 0.07 kW
  - household refrigerator        ≈ 1 kWh per day  -> 30 kWh per month
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WEEKS_PER_MONTH = 30 / 7          # bills are normalised to a 30-day cycle
AC_KW = 1.0
FAN_KW = 0.07
FRIDGE_KWH_MONTH = 30.0

ENGINEERED_FEATURES = [
    "est_ac_kwh_month",
    "est_fan_kwh_month",
    "est_lighting_kwh_month",
    "est_fridge_kwh_month",
    "est_appliance_kwh_month",
    "expenditure_per_person",
    "floor_area_per_person",
    "rooms_per_person",
]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with the engineered columns added (pure function of raw inputs)."""
    out = df.copy()
    members = out["household_members"].clip(lower=1)
    out["est_ac_kwh_month"] = out["ac_hours_week"] * AC_KW * WEEKS_PER_MONTH
    out["est_fan_kwh_month"] = out["fan_hours_week"] * FAN_KW * WEEKS_PER_MONTH
    out["est_lighting_kwh_month"] = out["lighting_kwh_week"] * WEEKS_PER_MONTH
    out["est_fridge_kwh_month"] = out["n_refrigerators"] * FRIDGE_KWH_MONTH
    out["est_appliance_kwh_month"] = out[["est_ac_kwh_month", "est_fan_kwh_month",
                                          "est_lighting_kwh_month", "est_fridge_kwh_month"]].sum(axis=1)
    out["expenditure_per_person"] = out["monthly_expenditure_lkr"] / members
    out["floor_area_per_person"] = out["floor_area_sqft"] / members
    out["rooms_per_person"] = out["n_rooms"] / members
    return out


# Ordered categories (used when testing ordinal encoding)
ORDINAL_LEVELS = {
    "socio_economic_class": ["E", "D", "C", "B", "A"],
    "built_period": ["Before 1980", "1980-1989", "1990-1999", "2000-2009", "2010-2019", "2020+", "Unknown"],
}


def ordinal_codes(s: pd.Series, levels: list[str]) -> pd.Series:
    """Map ordered levels to 0..k-1; 'Unknown' (or unseen) becomes NaN to be imputed."""
    mapping = {lvl: i for i, lvl in enumerate(l for l in levels if l != "Unknown")}
    return s.map(mapping).astype(float)
