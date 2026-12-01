"""Shared modelling utilities: data split, preprocessing, model builders, metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             median_absolute_error, r2_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (CATEGORICAL_FEATURES, DATASET_FILE, FEATURES, GROUP,
                        NUMERIC_FEATURES, RANDOM_STATE, TARGET)

TEST_SIZE = 0.2
# kWh boundaries of the PUCSL domestic tariff blocks, used for "band accuracy"
TARIFF_EDGES = [0, 30, 60, 90, 120, 180, np.inf]


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATASET_FILE)
    for c in CATEGORICAL_FEATURES:
        df[c] = df[c].astype(str)
    return df


def split(df: pd.DataFrame):
    """Hold out 20% of *households* so no house appears in both train and test."""
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    tr, te = next(gss.split(df, groups=df[GROUP]))
    return df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)


def xy(df: pd.DataFrame):
    return df[FEATURES], df[TARGET].to_numpy(), df[GROUP].to_numpy()


def one_hot_preprocessor(scale: bool = False) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ("num", Pipeline(num_steps), NUMERIC_FEATURES),
    ], verbose_feature_names_out=False)


def log_target(model) -> TransformedTargetRegressor:
    """Train on log1p(kWh) (the target is right-skewed), predict back in kWh."""
    return TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)


def regression_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.clip(np.asarray(y_pred, float), 0, None)
    band_true = np.digitize(y_true, TARIFF_EDGES[1:-1], right=True)
    band_pred = np.digitize(y_pred, TARIFF_EDGES[1:-1], right=True)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
        "MedAE": median_absolute_error(y_true, y_pred),
        "WAPE_%": 100 * np.abs(y_true - y_pred).sum() / y_true.sum(),
        "RMSLE": float(np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred)))),
        "TariffBandAcc_%": 100 * float((band_true == band_pred).mean()),
    }


def interval_metrics(y_true, lower, upper, nominal: float) -> dict:
    y_true = np.asarray(y_true, float)
    inside = (y_true >= lower) & (y_true <= upper)
    p = int(nominal * 100)
    return {f"PICP{p}_%": 100 * float(inside.mean()),
            f"MeanWidth{p}_kWh": float(np.mean(upper - lower))}
