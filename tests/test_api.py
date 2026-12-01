"""API and model-behaviour tests (need the trained artefacts in models/)."""
import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)
BASE = {"csc_area": "Maharagama", "house_type": "Single house - 2 floors", "socio_economic_class": "B",
        "household_members": 4, "n_fans": 4, "n_refrigerators": 1, "month": 6}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_returns_consistent_result():
    r = client.post("/predict", json=BASE)
    assert r.status_code == 200
    out = r.json()
    lo, hi = out["interval_kwh"]
    assert 0 < out["predicted_kwh"] < 3000
    assert lo <= hi
    assert out["bill"]["total_lkr"] > 0
    # explanation is exact: baseline + sum of effects == prediction
    total = out["baseline_kwh"] + sum(c["kwh_effect"] for c in out["contributions"])
    assert total == pytest.approx(out["predicted_kwh"], abs=1.0)


def test_empty_input_uses_defaults():
    assert client.post("/predict", json={}).status_code == 200


def test_invalid_category_rejected():
    r = client.post("/predict", json={**BASE, "csc_area": "Jaffna"})
    assert r.status_code == 422


def test_invalid_number_rejected():
    assert client.post("/predict", json={**BASE, "month": 13}).status_code == 422


def test_ac_use_increases_prediction():
    """Sanity check of learned behaviour: heavy AC use should not lower the bill."""
    low = client.post("/predict", json={**BASE, "n_acs": 0, "ac_hours_week": 0}).json()["predicted_kwh"]
    high = client.post("/predict", json={**BASE, "n_acs": 2, "ac_hours_week": 70}).json()["predicted_kwh"]
    assert high > low
