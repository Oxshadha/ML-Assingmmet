"""REST API for the household electricity model.

Run:  uvicorn api.main:app --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predict import global_importance, load_artifacts, predict

app = FastAPI(
    title="Sri Lanka Household Electricity Predictor",
    description="Predicts monthly electricity use (kWh) and the PUCSL domestic bill for a Sri Lankan "
                "household, with an 80% range and an exact explanation from an Explainable Boosting Machine.",
    version="1.0.0",
)


class Household(BaseModel):
    """Any field left out is filled with the typical (median / most common) value from training data."""
    csc_area: Optional[str] = Field(None, description="LECO customer service centre area, e.g. 'Moratuwa North'")
    house_type: Optional[str] = Field(None, description="e.g. 'Single house - 1 floor'")
    tenure: Optional[str] = Field(None, description="Owned / Rented / Rent-free")
    socio_economic_class: Optional[str] = Field(None, description="A (highest) to E")
    built_period: Optional[str] = None
    water_heating: Optional[str] = None
    month: Optional[int] = Field(None, ge=1, le=12)
    floor_area_sqft: Optional[float] = Field(None, ge=0)
    household_members: Optional[int] = Field(None, ge=1, le=30)
    children_under_15: Optional[int] = Field(None, ge=0)
    elders_60_plus: Optional[int] = Field(None, ge=0)
    avg_hours_at_home_week: Optional[float] = Field(None, ge=0, le=168)
    monthly_expenditure_lkr: Optional[float] = Field(None, ge=0)
    n_rooms: Optional[int] = Field(None, ge=0)
    n_acs: Optional[int] = Field(None, ge=0)
    ac_hours_week: Optional[float] = Field(None, ge=0)
    n_fans: Optional[int] = Field(None, ge=0)
    fan_hours_week: Optional[float] = Field(None, ge=0)
    n_bulbs: Optional[int] = Field(None, ge=0)
    lighting_kwh_week: Optional[float] = Field(None, ge=0)
    n_refrigerators: Optional[int] = Field(None, ge=0)
    n_tvs: Optional[int] = Field(None, ge=0)
    n_computers: Optional[int] = Field(None, ge=0)
    has_washing_machine: Optional[int] = Field(None, ge=0, le=1)
    has_water_pump: Optional[int] = Field(None, ge=0, le=1)
    has_electric_cooktop: Optional[int] = Field(None, ge=0, le=1)
    has_microwave_or_oven: Optional[int] = Field(None, ge=0, le=1)
    has_electric_kettle: Optional[int] = Field(None, ge=0, le=1)
    uses_grid_for_cooking: Optional[int] = Field(None, ge=0, le=1)
    has_solar: Optional[int] = Field(None, ge=0, le=1)
    home_business: Optional[int] = Field(None, ge=0, le=1)

    model_config = {"json_schema_extra": {"example": {
        "csc_area": "Maharagama", "house_type": "Single house - 2 floors", "socio_economic_class": "B",
        "household_members": 4, "n_acs": 1, "ac_hours_week": 35, "n_fans": 4, "n_refrigerators": 1,
        "has_washing_machine": 1, "month": 4}}}


@app.get("/health")
def health():
    meta = load_artifacts()["metadata"]
    return {"status": "ok", "model": "EBM + NGBoost", "trained_at": meta["trained_at"]}


@app.get("/model-info")
def model_info():
    meta = load_artifacts()["metadata"]
    return {k: meta[k] for k in ["trained_at", "target_transform", "features", "categories",
                                 "train_rows", "test_rows", "results", "best_params"]}


@app.get("/categories")
def categories():
    return load_artifacts()["metadata"]["categories"]


@app.post("/predict")
def predict_endpoint(household: Household):
    inputs = {k: v for k, v in household.model_dump().items() if v is not None}
    cats = load_artifacts()["metadata"]["categories"]
    for k, allowed in cats.items():
        if k in inputs and inputs[k] not in allowed:
            raise HTTPException(422, f"'{inputs[k]}' is not a valid {k}. Allowed: {allowed}")
    return predict(inputs)


@app.get("/global-importance")
def importance(top: int = 15):
    return global_importance().head(top).to_dict(orient="records")
