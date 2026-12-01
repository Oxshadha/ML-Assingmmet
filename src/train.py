"""Final training run: fit the models chosen in notebook 05 and save deployable artefacts.

  * EBM (main model, tuned)          -> point prediction + exact explanations
  * NGBoost (LogNormal)              -> 80% prediction interval (conformal-calibrated, NB05b)
  * XGBoost (tuned), Ridge baseline  -> kept for comparison in the app

Hyperparameters come from models/best_params.json (written by notebook 05).
Every run is logged to MLflow (params, CV + test metrics, artefacts) and the EBM
is registered in the MLflow model registry.

Usage:  python -m src.train
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import joblib
import mlflow
import numpy as np
import pandas as pd

from src import models as M
from src.config import (CATEGORICAL_FEATURES, FEATURES, MODELS_DIR, NUMERIC_FEATURES,
                        REPORTS_DIR, ROOT, TARGET, TARGET_TRANSFORM)
from src.evaluation import repeated_group_cv
from src.modeling import interval_metrics, load_dataset, regression_metrics, split, xy


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    best = json.loads((MODELS_DIR / "best_params.json").read_text())
    calib = json.loads((MODELS_DIR / "interval_calibration.json").read_text())["q"]
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("recon-sl-household-electricity")

    df = load_dataset()
    train, test = split(df)
    Xtr, ytr, gtr = xy(train)
    Xte, yte, _ = xy(test)
    print(f"train {len(train):,} rows / {train.household_ID.nunique():,} households | "
          f"test {len(test):,} rows / {test.household_ID.nunique():,} households")

    builders = {
        "ebm": lambda: M.make_ebm(**best["ebm"]),
        "ngboost": M.make_ngboost,
        "xgboost": lambda: M.make_xgb(**best["xgboost"]),
        "ridge": M.make_ridge,
    }
    results, fitted = {}, {}
    with mlflow.start_run(run_name=f"final-{datetime.now():%Y%m%d-%H%M}"):
        mlflow.log_params({"target_transform": TARGET_TRANSFORM, "n_features": len(FEATURES),
                           "train_rows": len(train), "test_rows": len(test)})
        for name, build in builders.items():
            t0 = time.time()
            with mlflow.start_run(run_name=name, nested=True):
                cv = repeated_group_cv(build, Xtr, ytr, gtr, n_splits=5, n_repeats=1)
                model = build().fit(Xtr, ytr)
                pred = model.predict(Xte)
                res = {f"test_{k}": float(v) for k, v in regression_metrics(yte, pred).items()}
                res |= {f"cv_{k}": float(cv[k].mean()) for k in ["MAE", "RMSE", "R2"]}
                if name == "ngboost":
                    for lvl in (0.8, 0.95):
                        lo, hi, _ = M.ngb_interval(model, Xte, lvl)            # raw NGBoost
                        res |= {f"test_raw_{k}": v for k, v in interval_metrics(yte, lo, hi, lvl).items()}
                        lo, hi, _ = M.ngb_interval(model, Xte, lvl, q=calib[f"{lvl:.2f}"])  # conformal
                        res |= {f"test_{k}": v for k, v in interval_metrics(yte, lo, hi, lvl).items()}
                if name in best:
                    mlflow.log_params({f"{name}__{k}": v for k, v in best[name].items()})
                mlflow.log_metrics({k.replace("%", "pct"): v for k, v in res.items()})
                res["fit_seconds"] = time.time() - t0
                results[name], fitted[name] = res, model
                test[f"pred_{name}"] = pred
            print(f"{name:<8} test MAE {res['test_MAE']:6.2f}  R2 {res['test_R2']:.3f}  "
                  f"(CV MAE {res['cv_MAE']:.2f})  {res['fit_seconds']:.0f}s")

        for name, model in fitted.items():
            joblib.dump(model, MODELS_DIR / f"{name}.joblib", compress=3)
            mlflow.log_artifact(str(MODELS_DIR / f"{name}.joblib"), artifact_path="models")
        mlflow.sklearn.log_model(fitted["ebm"], name="ebm_model", serialization_format="cloudpickle",
                                 registered_model_name="recon-sl-ebm-electricity")

        lo, hi, _ = M.ngb_interval(fitted["ngboost"], Xte, 0.8, q=calib["0.80"])
        test.assign(ngb_lo80=lo, ngb_hi80=hi).to_csv(REPORTS_DIR / "test_predictions.csv", index=False)

        metadata = {
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "target": TARGET, "target_transform": TARGET_TRANSFORM,
            "features": FEATURES, "categorical_features": CATEGORICAL_FEATURES,
            "numeric_features": NUMERIC_FEATURES,
            "categories": {c: sorted(train[c].unique().tolist()) for c in CATEGORICAL_FEATURES},
            "numeric_ranges": {c: {"min": float(train[c].min()), "max": float(train[c].max()),
                                   "median": float(train[c].median())} for c in NUMERIC_FEATURES},
            "defaults": {**{c: str(train[c].mode()[0]) for c in CATEGORICAL_FEATURES},
                         **{c: float(train[c].median()) for c in NUMERIC_FEATURES}},
            "train_rows": len(train), "test_rows": len(test),
            "train_households": int(train.household_ID.nunique()),
            "test_households": int(test.household_ID.nunique()),
            "best_params": best, "results": results,
        }
        (MODELS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
        mlflow.log_artifact(str(MODELS_DIR / "metadata.json"))
    print(pd.DataFrame(results).T[["test_MAE", "test_RMSE", "test_R2", "cv_MAE"]].round(3))


if __name__ == "__main__":
    main()
