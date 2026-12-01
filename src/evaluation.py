"""Experiment helpers: repeated source-grouped stratified CV and the corrected t-test.

Every AI text has a human twin on the same source; grouping by (domain, source_id)
keeps twins in the same fold so shared content cannot leak between train and validation.
Options may change only the TRAINING fold (train_filter / transform); validation folds are
scored on the same texts for every option, so comparisons are paired.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


def scores_of(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def metrics(y, s, threshold: float) -> dict:
    yhat = (s >= threshold).astype(int)
    return {"accuracy": accuracy_score(y, yhat), "macro_F1": f1_score(y, yhat, average="macro"), "ROC_AUC": roc_auc_score(y, s)}


def grouped_cv(make_model: Callable, texts: pd.Series, y: np.ndarray, groups: np.ndarray, domains: np.ndarray | None = None,
               n_splits: int = 5, n_repeats: int = 2, train_filter: Callable | None = None, seed: int = 0) -> pd.DataFrame:
    rows = []
    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        for k, (tr, va) in enumerate(cv.split(texts, y, groups)):
            tr_idx = tr if train_filter is None else tr[train_filter(tr)]
            m = make_model().fit(texts.iloc[tr_idx], y[tr_idx])
            s = scores_of(m, texts.iloc[va])
            thr = 0.5 if hasattr(m, "predict_proba") else 0.0
            row = {"repeat": r, "fold": k, "n_train": len(tr_idx), "n_test": len(va), **metrics(y[va], s, thr)}
            if domains is not None:
                for d in np.unique(domains):
                    msk = domains[va] == d
                    row[f"acc_{d}"] = accuracy_score(y[va][msk], (s[msk] >= thr).astype(int))
            rows.append(row)
    return pd.DataFrame(rows)


def corrected_ttest(a, b, n_train: float, n_test: float) -> tuple[float, float]:
    """Nadeau & Bengio (2003) corrected resampled t-test for paired CV scores."""
    d = np.asarray(a, float) - np.asarray(b, float)
    k, var = len(d), np.var(d, ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    return float(t), float(2 * stats.t.sf(abs(t), df=k - 1))


def compare(results: dict[str, pd.DataFrame], reference: str, metric: str = "accuracy") -> pd.DataFrame:
    ref = results[reference]; rows = []
    for name, res in results.items():
        t, p = (np.nan, np.nan) if name == reference else corrected_ttest(res[metric], ref[metric], res.n_train.mean(), res.n_test.mean())
        extra = {c: res[c].mean() for c in res.columns if c.startswith("acc_")}
        rows.append({"option": name, metric: res[metric].mean(), f"{metric}_sd": res[metric].std(), "macro_F1": res.macro_F1.mean(),
                     "ROC_AUC": res.ROC_AUC.mean(), **extra, "diff_vs_ref": res[metric].mean() - ref[metric].mean(), "p_corrected": p})
    return pd.DataFrame(rows).set_index("option")
