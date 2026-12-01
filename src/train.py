"""Final training: fit the chosen models on all training homes and save deployable artefacts.

* EBM (tuned, notebook 05)     -> main AC detector with exact explanations
* XGBoost (tuned), logistic regression, mean-kW baseline -> comparison models
* Decision thresholds are chosen from OUT-OF-FOLD predictions on the training homes only
  (the test homes are never used for any choice):
    - "balanced":       maximises F1
    - "high_precision": the lowest threshold whose precision is >= 0.80
* Everything is logged to MLflow and the EBM is registered in the model registry.

Usage:  python -m src.train
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold

from src import models as M
from src.build_dataset import DATASET_FILE
from src.config import GROUP, MODELS_DIR, ROOT
from src.evaluation import classification_metrics
from src.features import MODEL_FEATURES


def oof_predictions(builder, X, y, seed=0):
    p = np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        p[va] = builder().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
    return p


def choose_thresholds(y, p) -> dict:
    grid = np.linspace(0.05, 0.95, 181)
    f1 = [f1_score(y, (p >= t).astype(int)) for t in grid]
    prec, rec, th = precision_recall_curve(y, p)
    ok = np.where(prec[:-1] >= 0.80)[0]
    hp = float(th[ok[0]]) if len(ok) else 0.5
    return {"balanced": float(grid[int(np.argmax(f1))]), "high_precision": hp}


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    best = json.loads((MODELS_DIR / "best_params.json").read_text())
    D = pd.read_csv(DATASET_FILE)
    TR, TE = D[D.split == "train"].set_index(GROUP), D[D.split == "test"].set_index(GROUP)
    X, y = TR[MODEL_FEATURES], TR.has_ac.astype(int).values
    builders = {
        "ebm": lambda: M.make_ebm(**best["ebm"]),
        "xgboost": lambda: M.make_xgb(**best["xgboost"]),
        "logreg": M.make_logreg,
    }
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("smart-meter-ac-detection")
    meta = {"trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "features": MODEL_FEATURES,
            "train_homes": int(len(TR)), "train_ac_homes": int(y.sum()), "test_homes": int(len(TE)),
            "best_params": best, "feature_medians": X.median().to_dict(), "oof": {}, "thresholds": {}}
    with mlflow.start_run(run_name=f"final-{datetime.now():%Y%m%d-%H%M}"):
        mlflow.log_params({"n_features": len(MODEL_FEATURES), "train_homes": len(TR), "test_homes": len(TE)})
        for name, b in builders.items():
            with mlflow.start_run(run_name=name, nested=True):
                p = oof_predictions(b, X, y)
                th = choose_thresholds(y, p)
                oof_m = classification_metrics(y, p, threshold=th["balanced"])
                model = b().fit(X, y)
                joblib.dump(model, MODELS_DIR / f"{name}.joblib", compress=3)
                if name in best:
                    mlflow.log_params({f"{name}__{k}": v for k, v in best[name].items()})
                mlflow.log_metrics({f"oof_{k}": float(v) for k, v in oof_m.items()} | {f"threshold_{k}": v for k, v in th.items()})
                mlflow.log_artifact(str(MODELS_DIR / f"{name}.joblib"), artifact_path="models")
                meta["oof"][name] = {k: float(v) for k, v in oof_m.items()}
                meta["thresholds"][name] = th
                print(f"{name:<8} OOF ROC-AUC {oof_m['ROC_AUC']:.3f}  PR-AUC {oof_m['PR_AUC']:.3f}  F1 {oof_m['F1']:.3f}  thresholds {th}")
                if name == "ebm":
                    mlflow.sklearn.log_model(model, name="ebm_model", serialization_format="cloudpickle",
                                             registered_model_name="smart-meter-ac-ebm")
        baseline = M.make_logreg().fit(X[["mean_kw"]], y)
        joblib.dump(baseline, MODELS_DIR / "baseline_mean_kw.joblib", compress=3)
        (MODELS_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
        mlflow.log_artifact(str(MODELS_DIR / "metadata.json"))


if __name__ == "__main__":
    main()
