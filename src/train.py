"""Final training of the Sinhala AI-text detector, tracked with MLflow.

Steps (all decisions were made in notebooks 03-06; this script only reproduces them):
1. Load SAID-HAT; development data = official train + validation, test = official test.
2. Out-of-fold scores on the development data (5 source-grouped folds, seed 200, the same
   folds as repeat 0 of the NB05 10x5 test). They give honest development metrics and the data
   for Platt scaling (probability calibration, NB06 step 3).
3. Fit the final soft-voting ensemble (char NB-SVM + word NB-SVM + tuned LightGBM) on all
   development texts and save it with its metadata to models/.
4. Score the locked test set once with the saved model, for reporting only (nothing is tuned on it).
5. Log parameters, metrics, the model and its metadata to MLflow (local SQLite store) and
   register the model in the MLflow model registry.

Usage:  python -m src.train              (full run, ~20 min on a laptop)
        python -m src.train --skip-oof   (reuse the NB06 calibration constants, ~5 min)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn import metrics as skm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from src import models as M
from src.config import MAX_WORDS, MODELS_DIR, NORMALISATION, RANDOM_STATE, ROOT
from src.download import load_raw
from src.text import clean

EXPERIMENT = "sinhala-ai-text-detection"
REGISTERED_NAME = "sinhala-ai-text-detector"
MIN_WORDS, WARN_WORDS = 50, 100          # app policy from NB06 step 5c (controlled truncation)


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def all_metrics(y, p) -> dict:
    yhat = (p >= 0.5).astype(int)
    return {"accuracy": skm.accuracy_score(y, yhat), "precision": skm.precision_score(y, yhat), "recall": skm.recall_score(y, yhat),
            "f1": skm.f1_score(y, yhat), "mcc": skm.matthews_corrcoef(y, yhat), "roc_auc": skm.roc_auc_score(y, p),
            "pr_auc": skm.average_precision_score(y, p), "brier": skm.brier_score_loss(y, p), "log_loss": skm.log_loss(y, p), "ece": ece(y, p)}


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def register(model) -> None:
    """Log the model to the active MLflow run and register it. The custom NB-SVM code travels with the model."""
    reqs = [l.strip() for l in (ROOT / "requirements-app.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
    mlflow.sklearn.log_model(model, name="model", registered_model_name=REGISTERED_NAME, code_paths=[str(ROOT / "src")],
                             pip_requirements=reqs,     # explicit: skips MLflow's slow requirement inference
                             # MLflow 3 defaults to skops, which takes hours on 270k-entry vocabularies; cloudpickle = the joblib format
                             serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-oof", action="store_true", help="skip the out-of-fold step and use the NB06 Platt constants")
    args = ap.parse_args()

    df = load_raw()
    df["clean"] = df.text.map(clean)
    dev = df[df.split != "test"].reset_index(drop=True)
    test = df[df.split == "test"].reset_index(drop=True)
    y, groups = dev.label.values, (dev.domain + "|" + dev.source_id).values

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIMENT)
    MODELS_DIR.mkdir(exist_ok=True)
    with mlflow.start_run(run_name=f"final-ensemble-{datetime.now():%Y%m%d-%H%M}") as run:
        mlflow.set_tags({"git_commit": git_commit(), "dataset": "said-sinhala-ai-dataset/said-hat", "stage": "final"})
        mlflow.log_params({"normalisation": NORMALISATION, "max_words": MAX_WORDS, "members": ",".join(M.FINAL_MEMBERS),
                           "voting": "soft", "dev_texts": len(dev), "test_texts": len(test), "random_state": RANDOM_STATE,
                           "nbsvm_char": "char 2-5 tf-idf (75k), binarised, alpha=0.5, C=0.1",
                           "nbsvm_word": "word 1-2 tf-idf (Sinhala tokeniser), binarised, alpha=1.0, C=0.5",
                           **{f"lightgbm_{k}": v for k, v in M.LGB_TUNED.items()}})

        # ---- 1. out-of-fold development scores -> development metrics + Platt scaling
        if args.skip_oof:
            a, b, oof_m = M.PLATT_A, M.PLATT_B, {}
            print(f"using the NB06 Platt constants a={a}, b={b}")
        else:
            oof = np.zeros(len(dev)); members_oof = {m: np.zeros(len(dev)) for m in M.FINAL_MEMBERS}
            for k, (tr, va) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=200).split(dev.clean, y, groups)):
                t0 = time.time()
                m = M.make_final().fit(dev.clean.iloc[tr], y[tr])
                oof[va] = m.predict_proba(dev.clean.iloc[va])[:, 1]
                for name, est in m.named_estimators_.items():
                    members_oof[name][va] = est.predict_proba(dev.clean.iloc[va])[:, 1]
                acc = skm.accuracy_score(y[va], oof[va] >= .5)
                mlflow.log_metric("cv_fold_accuracy", acc, step=k)
                print(f"fold {k}: accuracy {acc:.4f} ({time.time() - t0:.0f} s)")
            platt = LogisticRegression(C=1e6).fit(logit(oof).reshape(-1, 1), y)
            a, b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
            oof_m = {f"dev_oof_{k}": v for k, v in all_metrics(y, oof).items()}
            oof_m |= {f"dev_oof_calibrated_{k}": v for k, v in all_metrics(y, 1 / (1 + np.exp(-(a * logit(oof) + b)))).items()}
            oof_m |= {f"dev_oof_member_{n}_accuracy": skm.accuracy_score(y, p >= .5) for n, p in members_oof.items()}
            print(f"Platt scaling from out-of-fold scores: a={a:.3f}, b={b:+.3f} (NB06: a={M.PLATT_A}, b={M.PLATT_B})")
            mlflow.log_metrics(oof_m)
        mlflow.log_params({"platt_a": round(a, 4), "platt_b": round(b, 4)})
        cal = lambda p: 1 / (1 + np.exp(-(a * logit(p) + b)))

        # ---- 2. final model on all development texts
        t0 = time.time()
        final = M.make_final().fit(dev.clean, y)
        fit_sec = time.time() - t0
        model_file = MODELS_DIR / "final_model.joblib"
        joblib.dump(final, model_file, compress=3)

        # ---- 3. locked test set, scored once for reporting
        p_test = cal(final.predict_proba(test.clean)[:, 1])
        yt = test.label.values
        test_m = all_metrics(yt, p_test)
        by_domain = {d: all_metrics(yt[test.domain == d], p_test[test.domain == d]) for d in sorted(test.domain.unique())}
        mlflow.log_metrics({f"test_{k}": v for k, v in test_m.items()} | {"fit_seconds": fit_sec}
                           | {f"test_{d}_accuracy": v["accuracy"] for d, v in by_domain.items()})

        meta = {"model": "soft vote of char NB-SVM + word NB-SVM + tuned LightGBM", "members": M.FINAL_MEMBERS,
                "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": git_commit(),
                "mlflow_run_id": run.info.run_id, "preprocessing": {"normalisation": NORMALISATION, "max_words": MAX_WORDS},
                "calibration": {"method": "Platt scaling on development out-of-fold scores", "a": a, "b": b},
                "policy": {"min_words": MIN_WORDS, "warn_words": WARN_WORDS, "threshold": 0.5},
                "dev_texts": int(len(dev)), "test_texts": int(len(test)),
                "dev_oof": {k.removeprefix("dev_oof_"): v for k, v in oof_m.items()},
                "test": test_m, "test_by_domain": by_domain}
        meta_file = MODELS_DIR / "metadata.json"
        meta_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        mlflow.log_artifact(str(meta_file))

        # ---- 4. model registry
        register(final)
        print(f"test accuracy {test_m['accuracy']:.4f}, ROC-AUC {test_m['roc_auc']:.4f}, ECE {test_m['ece']:.4f}")
        print(f"saved {model_file.name} and {meta_file.name}; MLflow run {run.info.run_id}")


if __name__ == "__main__":
    main()
