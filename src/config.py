"""Central paths and feature definitions shared by training, the API and the app."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

INTERIM_FILE = ROOT / "data" / "interim" / "household_month_all.csv"
DATASET_FILE = PROCESSED_DIR / "recon_sl_household_month.csv"

TARGET = "consumption_kwh"
GROUP = "household_ID"

# ---- Cleaning decisions (each one is justified with evidence in notebooks/) ----
# Months used for modelling -> notebook 01, section "Which months to use"
MODEL_MONTH_START = "2024-01-01"
MODEL_MONTH_END = "2024-10-31"
# Extreme-value rule -> notebook 03, E2: no rule helped significantly, so keep every bill
MAX_KWH = None
# Target transform -> notebook 03, E1: sqrt significantly beat raw for both probe models
TARGET_TRANSFORM = "sqrt"
# Imputation -> notebook 03, E3: no method beat plain median, so use the simplest
IMPUTE_ADD_FLAG = False

RANDOM_STATE = 42

CATEGORICAL_FEATURES = [
    "csc_area",          # LECO customer service centre area (location)
    "house_type",
    "tenure",
    "socio_economic_class",
    "built_period",
    "water_heating",
]

NUMERIC_FEATURES = [
    "month",                  # calendar month 1-12 (seasonality)
    "floor_area_sqft",
    "household_members",
    "children_under_15",
    "elders_60_plus",
    "avg_hours_at_home_week",
    "monthly_expenditure_lkr",
    "n_rooms",
    "n_acs",
    "ac_hours_week",
    "n_fans",
    "fan_hours_week",
    "n_bulbs",
    "lighting_kwh_week",
    "n_refrigerators",
    "n_tvs",
    "n_computers",
    "has_washing_machine",
    "has_water_pump",
    "has_electric_cooktop",
    "has_microwave_or_oven",
    "has_electric_kettle",
    "uses_grid_for_cooking",
    "has_solar",
    "home_business",
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
