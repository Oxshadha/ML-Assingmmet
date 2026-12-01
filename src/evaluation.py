"""Experiment helpers: repeated household-grouped CV and statistical model comparison.

* Repeated GroupKFold: every fold holds out whole households.
* Nadeau & Bengio (2003) corrected resampled t-test: CV folds share training
  data, so the naive paired t-test is over-confident. The correction inflates
  the variance by (1/k + n_test/n_train).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold

from src.modeling import regression_metrics


def repeated_group_cv(make_model: Callable, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
                      n_splits: int = 5, n_repeats: int = 2, train_filter: Callable | None = None,
                      seed: int = 0) -> pd.DataFrame:
    """Return one row of metrics per (repeat, fold).

    train_filter(X_tr, y_tr) -> (X_tr, y_tr) lets an experiment change ONLY the
    training folds (e.g. remove outliers); validation folds are always untouched,
    so every option is judged on the same real data.
    """
    rows = []
    for r in range(n_repeats):
        cv = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        for k, (tr, va) in enumerate(cv.split(X, y, groups)):
            Xtr, ytr = X.iloc[tr], y[tr]
            if train_filter is not None:
                Xtr, ytr = train_filter(Xtr, ytr)
            model = make_model().fit(Xtr, ytr)
            m = regression_metrics(y[va], model.predict(X.iloc[va]))
            rows.append({"repeat": r, "fold": k, "n_train": len(tr), "n_test": len(va), **m})
    return pd.DataFrame(rows)


def corrected_ttest(scores_a, scores_b, n_train: float, n_test: float) -> tuple[float, float]:
    """Nadeau-Bengio corrected paired t-test on per-fold scores. Returns (t, two-sided p)."""
    d = np.asarray(scores_a, float) - np.asarray(scores_b, float)
    k = len(d)
    var = np.var(d, ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return float(t), float(p)


def compare_to_reference(results: dict[str, pd.DataFrame], reference: str,
                         metric: str = "MAE") -> pd.DataFrame:
    """Summary table: mean ± std of each option and a corrected t-test against `reference`."""
    ref = results[reference]
    rows = []
    for name, res in results.items():
        t, p = (np.nan, np.nan) if name == reference else corrected_ttest(
            res[metric], ref[metric], res.n_train.mean(), res.n_test.mean())
        rows.append({"option": name, f"{metric}_mean": res[metric].mean(), f"{metric}_std": res[metric].std(),
                     "RMSE_mean": res.RMSE.mean(), "R2_mean": res.R2.mean(),
                     f"diff_vs_ref": res[metric].mean() - ref[metric].mean(), "t": t, "p_corrected": p})
    return pd.DataFrame(rows).set_index("option")
