"""Experiment helpers for the AC-detection classifier.

* One row = one home, so a stratified K-fold over rows is already a household-level split.
* Options may change the TRAINING folds only (train_filter); validation folds are untouched,
  so every option is judged on the same homes.
* Nadeau & Bengio (2003) corrected resampled t-test for paired fold scores.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             log_loss, matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import StratifiedKFold


def classification_metrics(y, p, threshold: float | None = None) -> dict:
    """Threshold-free metrics plus F1/MCC at a threshold (default: the one that flags the
    same share of homes as the true positive rate, i.e. 'top-k' at the class prevalence)."""
    y = np.asarray(y).astype(int); p = np.asarray(p, float)
    t = np.quantile(p, 1 - y.mean()) if threshold is None else threshold
    yhat = (p >= t).astype(int)
    return {"ROC_AUC": roc_auc_score(y, p), "PR_AUC": average_precision_score(y, p),
            "F1": f1_score(y, yhat), "MCC": matthews_corrcoef(y, yhat),
            "Brier": brier_score_loss(y, np.clip(p, 0, 1)), "LogLoss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))}


def repeated_cv(make_model: Callable, X: pd.DataFrame, y: np.ndarray, n_splits: int = 5, n_repeats: int = 3,
                train_filter: Callable | None = None, seed: int = 0, subgroup: np.ndarray | None = None) -> pd.DataFrame:
    """subgroup: optional boolean mask (e.g. non-solar homes); its ROC/PR-AUC are also reported per fold."""
    rows = []
    for r in range(n_repeats):
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        for k, (tr, va) in enumerate(cv.split(X, y)):
            Xtr, ytr = X.iloc[tr], y[tr]
            if train_filter is not None:
                keep = train_filter(Xtr.index)
                Xtr, ytr = Xtr[keep], ytr[keep]
            m = make_model().fit(Xtr, ytr)
            p = m.predict_proba(X.iloc[va])[:, 1]
            row = {"repeat": r, "fold": k, "n_train": len(ytr), "n_test": len(va), **classification_metrics(y[va], p)}
            if subgroup is not None:
                sg = subgroup[va]
                row["ROC_AUC_sub"] = roc_auc_score(y[va][sg], p[sg])
                row["PR_AUC_sub"] = average_precision_score(y[va][sg], p[sg])
            rows.append(row)
    return pd.DataFrame(rows)


def corrected_ttest(a, b, n_train: float, n_test: float) -> tuple[float, float]:
    d = np.asarray(a, float) - np.asarray(b, float)
    k, var = len(d), np.var(d, ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    return float(t), float(2 * stats.t.sf(abs(t), df=k - 1))


def compare(results: dict[str, pd.DataFrame], reference: str, metric: str = "ROC_AUC") -> pd.DataFrame:
    ref = results[reference]; rows = []
    for name, res in results.items():
        t, p = (np.nan, np.nan) if name == reference else corrected_ttest(res[metric], ref[metric], res.n_train.mean(), res.n_test.mean())
        extra = {"ROC_AUC_nonsolar": res.ROC_AUC_sub.mean()} if "ROC_AUC_sub" in res else {}
        rows.append({"option": name, f"{metric}": res[metric].mean(), f"{metric}_sd": res[metric].std(), **extra,
                     "PR_AUC": res.PR_AUC.mean(), "F1": res.F1.mean(), "MCC": res.MCC.mean(), "Brier": res.Brier.mean(),
                     "diff_vs_ref": res[metric].mean() - ref[metric].mean(), "t": t, "p_corrected": p})
    return pd.DataFrame(rows).set_index("option")
