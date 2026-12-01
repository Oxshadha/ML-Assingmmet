"""Inference shared by the API and the web app: readings -> features -> AC probability,
exact explanation, AC energy and bill impact.

EBM explanation: the model's log-odds is exactly  intercept + sum(term contributions),
so the bars shown to users add up to the prediction (checked in notebook 07).
"""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.ac_energy import ac_energy
from src.config import GROUP, MODELS_DIR
from src.features import MODEL_FEATURES, FeatureConfig, clean_readings, household_features
from src.tariff import monthly_bill

MIN_DAYS = 14          # notebook 03: detection works from 14 days (AUC 0.80-0.84)
RECOMMENDED_DAYS = 60

PLAIN = {
    "nights_with_1h_run_share": "Nights with ≥ 1 h of continuous high load",
    "night_run_max_h": "Longest continuous high load at night",
    "night_run_mean_h": "Typical length of night high-load runs",
    "night_switch_on_per_night": "Compressor-like switch-ons per night",
    "night_share_gt1kw": "Night time spent above 1 kW",
    "night_share_gt1_5kw": "Night time spent above 1.5 kW",
    "night_kw": "Average night power",
    "night_excess_kw": "Night power above the home's own baseline",
    "night_base_kw": "Night baseline (fridge / standby)",
    "night_kw_hot": "Night power in hot months",
    "night_kw_cool": "Night power in cool months",
    "night_hot_minus_cool": "Rise of night power in hot months",
    "evening_kw": "Average evening power (6–10 pm)",
    "evening_share_gt1kw": "Evening time spent above 1 kW",
    "evening_share_gt1_5kw": "Evening time spent above 1.5 kW",
    "evening_ramp_kw": "Evening rise over daytime",
    "day_kw": "Daytime power (10 am – 4 pm)",
    "pf_loaded": "Power factor under heavy load",
    "mean_kw": "Average power", "std_kw": "Variability of power",
    "p95_kw": "High-load level (95th percentile)", "p99_kw": "Peak level (99th percentile)",
}


def plain(term: str) -> str:
    return " × ".join(PLAIN.get(t.strip(), t.strip()) for t in term.split("&"))


@lru_cache(maxsize=1)
def artifacts() -> dict:
    return {"ebm": joblib.load(MODELS_DIR / "ebm.joblib"),
            "meta": json.loads((MODELS_DIR / "metadata.json").read_text())}


def thresholds() -> dict:
    return artifacts()["meta"]["thresholds"]["ebm"]


def prepare_readings(df: pd.DataFrame, home_id: str = "home") -> pd.DataFrame:
    """Accepts columns ts (or date+time), kw, optional pf and kw_export; returns model-ready readings."""
    d = df.copy()
    d.columns = [c.strip().lower() for c in d.columns]
    if "ts" not in d and {"date", "time"} <= set(d.columns):
        d["ts"] = d["date"].astype(str) + " " + d["time"].astype(str)
    if "ts" not in d or "kw" not in d:
        raise ValueError("readings need a 'ts' (or 'date' + 'time') column and a 'kw' column (15-minute average import power)")
    d["ts"] = pd.to_datetime(d["ts"], errors="coerce")
    for c in ["kw", "pf", "kw_export"]:
        d[c] = pd.to_numeric(d[c], errors="coerce") if c in d else (0.0 if c == "kw_export" else np.nan)
    d = d.dropna(subset=["ts", "kw"])
    d[GROUP] = home_id
    return d[[GROUP, "ts", "kw", "pf", "kw_export"]]


def explain(x: pd.DataFrame) -> pd.DataFrame:
    ebm = artifacts()["ebm"]
    contrib = ebm.eval_terms(x[MODEL_FEATURES])[0]
    out = pd.DataFrame({"term": ebm.term_names_, "contribution": contrib})
    out["signal"] = out.term.map(plain)
    return out.reindex(out.contribution.abs().sort_values(ascending=False).index).reset_index(drop=True)


def predict_features(x: pd.DataFrame, operating_point: str = "balanced") -> dict:
    """x: one row with the 22 MODEL_FEATURES (missing values allowed)."""
    ebm = artifacts()["ebm"]
    p = float(ebm.predict_proba(x[MODEL_FEATURES])[0, 1])
    t = thresholds()[operating_point]
    e = explain(x)
    return {"probability_ac": round(p, 4), "threshold": round(t, 4), "operating_point": operating_point,
            "uses_ac": bool(p >= t), "intercept": float(np.ravel(ebm.intercept_)[0]),
            "explanation": e[["term", "signal", "contribution"]].round(4).to_dict(orient="records")}


def analyse_readings(readings: pd.DataFrame, operating_point: str = "balanced") -> dict:
    """Full analysis of one home's 15-minute readings."""
    cfg = FeatureConfig()
    hid = readings[GROUP].iloc[0]
    f = household_features(readings, cfg)
    if f.empty:
        raise ValueError("no complete days (>= 90 of 96 readings) found in the uploaded data")
    days = int(f.n_days.iloc[0])
    res = predict_features(f, operating_point)
    clean = clean_readings(readings, cfg)
    en = ac_energy(clean).loc[hid]
    kwh_month = float(en.total_kwh_day * 30)
    ac_month = float(min(en.ac_kwh_day * 30, kwh_month))
    bill, bill_wo = monthly_bill(kwh_month), monthly_bill(kwh_month - ac_month)
    prof = clean.assign(hour=clean.ts.dt.hour, hot=clean.ts.dt.month.isin([3, 4, 5]))
    res |= {
        "days_used": days,
        "data_quality": "good" if days >= RECOMMENDED_DAYS else ("limited" if days >= MIN_DAYS else "too little"),
        "features": {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in f[MODEL_FEATURES].iloc[0].items()},
        "energy": {"kwh_month": round(kwh_month, 1), "ac_kwh_month_est": round(ac_month, 1),
                   "ac_hours_week_est": round(float(en.ac_hours_week), 1),
                   "bill_lkr": bill["total_lkr"], "bill_without_ac_lkr": bill_wo["total_lkr"],
                   "ac_cost_lkr": round(bill["total_lkr"] - bill_wo["total_lkr"], 2),
                   "crosses_180_due_to_ac": bool(kwh_month > 180 >= kwh_month - ac_month), "tariff": bill["tariff"]},
        "profile": {"all": prof.groupby("hour").kw.mean().round(4).tolist(),
                    "hot_months": prof[prof.hot].groupby("hour").kw.mean().reindex(range(24)).round(4).tolist()},
    }
    return res
