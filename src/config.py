"""Central paths and settings for the smart-meter appliance-detection project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
INTERIM_DIR = ROOT / "data" / "interim"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

SMART_15MIN_FILES = sorted((RAW_DIR / "consumption_data" / "smart_meter" / "15min_interval").glob("smart_15min_*.csv"))
SURVEY_W1 = RAW_DIR / "survey_data" / "wave_1"
SURVEY_W2 = RAW_DIR / "survey_data" / "wave_2"
SURVEY_W3 = RAW_DIR / "survey_data" / "wave_3"

READINGS_FILE = INTERIM_DIR / "readings_15min"           # Parquet dataset (folder of part files)
LABELS_FILE = INTERIM_DIR / "survey_labels.parquet"     # per-household appliance labels from the survey

GROUP = "household_ID"
RANDOM_STATE = 42
