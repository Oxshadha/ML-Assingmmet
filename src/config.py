"""Paths and settings for the Sinhala AI-generated-text detection project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "said_hat"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

HF_DATASET = "said-sinhala-ai-dataset/said-hat"
TEXT, LABEL = "text", "label"          # label: 0 = human-written, 1 = AI-generated
RANDOM_STATE = 42

# ---- Preprocessing decisions (notebook 03) ----
NORMALISATION = "no_joiners"   # E1: remove copy/paste artefacts + invisible joiners (joiner = social-media collection artefact)
MAX_WORDS = 500                # E2: truncation to 500 words costs nothing (p >= 0.28)
# E3: near-copy AI texts are kept for training (no effect, p >= 0.72)

# ---- Text representation decisions (notebook 04) ----
TFIDF_PARAMS = dict(analyzer="char", ngram_range=(2, 5), sublinear_tf=True, norm="l2", min_df=2, max_features=75000)
