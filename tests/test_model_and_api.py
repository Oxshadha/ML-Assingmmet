"""Model behaviour and API contract tests (use the committed models and demo data)."""
import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.features import MODEL_FEATURES
from src.predict import analyse_readings, artifacts, prepare_readings

client = TestClient(app)
DEMO = pd.read_parquet("data/demo/demo_readings.parquet")


def readings(i: int = 0):
    hid = DEMO.household_ID.unique()[i]
    return prepare_readings(DEMO[DEMO.household_ID == hid], hid)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_explanation_is_exact():
    res = analyse_readings(readings(0))
    logit = res["intercept"] + sum(t["contribution"] for t in res["explanation"])
    assert 1 / (1 + np.exp(-logit)) == pytest.approx(res["probability_ac"], abs=1e-3)


def test_long_night_runs_raise_probability():
    """Physics sanity check: more nights with >= 1 h continuous load must not lower P(AC)."""
    x = pd.DataFrame([artifacts()["meta"]["feature_medians"]])[MODEL_FEATURES]
    ebm = artifacts()["ebm"]
    lo = ebm.predict_proba(x.assign(nights_with_1h_run_share=0.0))[0, 1]
    hi = ebm.predict_proba(x.assign(nights_with_1h_run_share=0.5))[0, 1]
    assert hi > lo


def test_predict_features_endpoint():
    r = client.post("/predict/features", json={"features": {"nights_with_1h_run_share": 0.4, "night_run_max_h": 6, "mean_kw": 0.4}})
    assert r.status_code == 200 and 0 <= r.json()["probability_ac"] <= 1


def test_unknown_feature_rejected():
    assert client.post("/predict/features", json={"features": {"not_a_feature": 1}}).status_code == 422


def test_readings_upload_matches_direct_analysis():
    df = readings(1)[["ts", "kw", "pf", "kw_export"]]
    r = client.post("/predict/readings", files={"file": ("m.csv", df.to_csv(index=False), "text/csv")})
    assert r.status_code == 200
    assert r.json()["probability_ac"] == pytest.approx(analyse_readings(readings(1))["probability_ac"], abs=1e-6)


def test_bad_csv_rejected():
    r = client.post("/predict/readings", files={"file": ("m.csv", "a,b\n1,2\n", "text/csv")})
    assert r.status_code == 422


def test_demo_home_endpoint():
    name = client.get("/demo-homes").json()[0]["name"]
    assert client.get(f"/demo-homes/{name}").status_code == 200
    assert client.get("/demo-homes/nope").status_code == 404
