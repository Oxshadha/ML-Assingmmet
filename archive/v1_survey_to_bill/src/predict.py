"""Inference used by both the FastAPI service and the Streamlit app.

Explaining a prediction in kWh
------------------------------
EBM predicts on the sqrt scale as an exact sum:  s = b + Σ c_i
(b = intercept, c_i = contribution of feature/pair i). The kWh prediction is s².
Because  s² − b² = (s − b)(s + b) = Σ c_i · (s + b),  each term's effect in kWh is
    kWh_effect_i = c_i · (s + b)
and these effects add up *exactly* to (prediction − baseline), where the baseline
b² is the bill of a "typical" household. Nothing is approximated.
"""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.config import CATEGORICAL_FEATURES, FEATURES, MODELS_DIR, NUMERIC_FEATURES
from src.models import ngb_interval
from src.tariff import monthly_bill

INTERVAL_LEVEL = 0.8


@lru_cache(maxsize=1)
def load_artifacts() -> dict:
    return {
        "ebm": joblib.load(MODELS_DIR / "ebm.joblib"),
        "ngboost": joblib.load(MODELS_DIR / "ngboost.joblib"),
        "metadata": json.loads((MODELS_DIR / "metadata.json").read_text()),
        "interval_q": json.loads((MODELS_DIR / "interval_calibration.json").read_text())["q"],
    }


def to_frame(inputs: dict) -> pd.DataFrame:
    """Build a one-row DataFrame; any feature not supplied gets the training median / mode."""
    defaults = load_artifacts()["metadata"]["defaults"]
    row = {f: inputs.get(f, defaults[f]) for f in FEATURES}
    df = pd.DataFrame([row], columns=FEATURES)
    for c in CATEGORICAL_FEATURES:
        df[c] = df[c].astype(str)
    for c in NUMERIC_FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df


def _ebm_parts(model):
    pipe = model.regressor_          # TransformedTargetRegressor -> Pipeline(impute, EBM)
    return pipe[:-1], pipe[-1]


def explain(X: pd.DataFrame) -> dict:
    model = load_artifacts()["ebm"]
    prep, ebm = _ebm_parts(model)
    Xi = prep.transform(X)
    contrib = ebm.eval_terms(Xi)[0]
    b = float(ebm.intercept_)
    s = b + float(contrib.sum())
    effects = contrib * (s + b)
    terms = pd.DataFrame({"term": ebm.term_names_, "kwh_effect": effects}).sort_values(
        "kwh_effect", key=np.abs, ascending=False)
    return {"baseline_kwh": b ** 2, "predicted_kwh": max(s, 0.0) ** 2,
            "terms": terms.to_dict(orient="records")}


def predict(inputs: dict) -> dict:
    art = load_artifacts()
    X = to_frame(inputs)
    kwh = float(np.clip(art["ebm"].predict(X)[0], 0, None))
    # conformal-calibrated range (notebook 05b): guaranteed ~80% coverage
    lo, hi, med = ngb_interval(art["ngboost"], X, INTERVAL_LEVEL, q=art["interval_q"][f"{INTERVAL_LEVEL:.2f}"])
    lo, hi = float(lo[0]), float(hi[0])
    exp = explain(X)
    return {
        "predicted_kwh": round(kwh, 1),
        "interval_level": INTERVAL_LEVEL,
        "interval_kwh": [round(lo, 1), round(hi, 1)],
        "bill": monthly_bill(kwh),
        "bill_range_lkr": [monthly_bill(lo)["total_lkr"], monthly_bill(hi)["total_lkr"]],
        "baseline_kwh": round(exp["baseline_kwh"], 1),
        "contributions": [{"term": t["term"], "kwh_effect": round(float(t["kwh_effect"]), 2)}
                          for t in exp["terms"]],
        "inputs_used": X.iloc[0].to_dict(),
    }


def global_importance() -> pd.DataFrame:
    """Mean absolute contribution of each EBM term (on the sqrt-kWh scale)."""
    _, ebm = _ebm_parts(load_artifacts()["ebm"])
    return pd.DataFrame({"term": ebm.term_names_, "importance": ebm.term_importances()}) \
             .sort_values("importance", ascending=False).reset_index(drop=True)


def shape_function(feature: str) -> pd.DataFrame:
    """The learned curve (main effect) for one feature, on the sqrt-kWh scale."""
    _, ebm = _ebm_parts(load_artifacts()["ebm"])
    i = ebm.term_names_.index(feature)
    scores = ebm.term_scores_[i][1:-1]          # drop the 'missing' and 'unseen' bins
    bins = ebm.bins_[ebm.term_features_[i][0]][0]
    if isinstance(bins, dict):                   # categorical
        labels = sorted(bins, key=bins.get)
        return pd.DataFrame({"value": labels, "score": scores[: len(labels)]})
    edges = np.asarray(bins, float)
    lows = np.concatenate([[edges[0] - (edges[1] - edges[0] if len(edges) > 1 else 1)], edges])
    return pd.DataFrame({"value": lows[: len(scores)], "score": scores})
