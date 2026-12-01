"""REST API for the smart-meter AC detector.

Run:   uvicorn api.main:app --host 0.0.0.0 --port 8000
Docs:  http://localhost:8000/docs
"""
from __future__ import annotations

import io
import json
from typing import Literal, Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from src.config import ROOT
from src.features import MODEL_FEATURES
from src.predict import analyse_readings, artifacts, predict_features, prepare_readings

app = FastAPI(title="Smart-Meter AC Detector (Sri Lanka)",
              description="Detects air-conditioner use from 15-minute smart-meter readings with an Explainable Boosting "
                          "Machine, explains each decision exactly, and estimates the AC's energy and bill cost.",
              version="1.0.0")
OperatingPoint = Literal["balanced", "high_precision"]


class Features(BaseModel):
    """The 22 load-signature features of one home (see /model-info). Missing ones may be omitted."""
    features: dict[str, Optional[float]] = Field(..., examples=[{"nights_with_1h_run_share": 0.35, "night_run_max_h": 5.0,
                                                                 "evening_share_gt1kw": 0.12, "mean_kw": 0.35, "pf_loaded": 0.92}])
    operating_point: OperatingPoint = "balanced"


@app.get("/health")
def health():
    return {"status": "ok", "model": "EBM", "trained_at": artifacts()["meta"]["trained_at"]}


@app.get("/model-info")
def model_info():
    m = artifacts()["meta"]
    return {"features": MODEL_FEATURES, "thresholds": m["thresholds"]["ebm"], "cv_out_of_fold": m["oof"]["ebm"],
            "train_homes": m["train_homes"], "test_homes": m["test_homes"], "best_params": m["best_params"]["ebm"]}


@app.post("/predict/features")
def predict_from_features(body: Features):
    unknown = set(body.features) - set(MODEL_FEATURES)
    if unknown:
        raise HTTPException(422, f"unknown features: {sorted(unknown)}")
    x = pd.DataFrame([{f: body.features.get(f) for f in MODEL_FEATURES}], dtype=float)
    return predict_features(x, body.operating_point)


@app.post("/predict/readings")
async def predict_from_readings(file: UploadFile = File(..., description="CSV with ts, kw (+ optional pf, kw_export)"),
                                operating_point: OperatingPoint = Query("balanced")):
    try:
        df = pd.read_csv(io.BytesIO(await file.read()))
        return analyse_readings(prepare_readings(df, "uploaded"), operating_point)
    except (ValueError, pd.errors.ParserError) as e:
        raise HTTPException(422, str(e))


@app.get("/demo-homes")
def demo_homes():
    return json.loads((ROOT / "data" / "demo" / "demo_homes.json").read_text())


@app.get("/demo-homes/{name}")
def analyse_demo_home(name: str, operating_point: OperatingPoint = "balanced"):
    homes = {h["name"]: h for h in demo_homes()}
    if name not in homes:
        raise HTTPException(404, f"unknown demo home; choose one of {list(homes)}")
    r = pd.read_parquet(ROOT / "data" / "demo" / "demo_readings.parquet")
    res = analyse_readings(prepare_readings(r[r.household_ID == homes[name]["household_ID"]], name), operating_point)
    return res | {"survey_has_ac": homes[name]["survey_has_ac"], "group": homes[name]["group"]}
