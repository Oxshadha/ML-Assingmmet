"""Model factories for every candidate architecture.

Families compared in notebook 04:
  single model      : mean baseline, Linear Regression, Ridge, Decision Tree
  parallel ensemble : Random Forest (bagging), Voting (average of different models)
  sequential ensem. : XGBoost (gradient boosting), NGBoost (natural-gradient boosting)
  glass-box boosting: EBM - cyclic boosting of one small model per feature (+ pairs)
  stacked ensemble  : base models -> non-negative linear meta-model

All regressors train on the transformed target chosen in notebook 03 and
predict back in kWh. Preprocessing choices also come from notebook 03 (config).
"""
from __future__ import annotations

import numpy as np
from interpret.glassbox import ExplainableBoostingRegressor
from ngboost import NGBRegressor
from ngboost.distns import LogNormal
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.config import (CATEGORICAL_FEATURES, FEATURES, IMPUTE_ADD_FLAG,
                        NUMERIC_FEATURES, RANDOM_STATE, TARGET_TRANSFORM)

_TRANSFORMS = {"raw": (None, None), "sqrt": (np.sqrt, np.square), "log1p": (np.log1p, np.expm1)}


def _num(features):
    return [c for c in NUMERIC_FEATURES if c in features]


def _cat(features):
    return [c for c in CATEGORICAL_FEATURES if c in features]


def preprocessor(scale: bool = False, features=FEATURES) -> ColumnTransformer:
    steps = [("impute", SimpleImputer(strategy="median", add_indicator=IMPUTE_ADD_FLAG))]
    if scale:  # linear models only - notebook 04 part C: log1p + StandardScaler won significantly
        steps += [("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                  ("scale", StandardScaler())]
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), _cat(features)),
        ("num", Pipeline(steps), _num(features)),
    ], verbose_feature_names_out=False)


def with_target_transform(model):
    f, inv = _TRANSFORMS[TARGET_TRANSFORM]
    return model if f is None else TransformedTargetRegressor(regressor=model, func=f, inverse_func=inv)


# ------------------------------------------------------------------ single models
def make_mean():
    return DummyRegressor(strategy="mean")


def make_linear():
    return with_target_transform(Pipeline([("prep", preprocessor(scale=True)), ("model", LinearRegression())]))


def make_ridge(alpha: float = 1.0):
    return with_target_transform(Pipeline([("prep", preprocessor(scale=True)), ("model", Ridge(alpha=alpha))]))


def make_tree(max_depth: int = 8, min_samples_leaf: int = 20):
    return with_target_transform(Pipeline([("prep", preprocessor()), ("model", DecisionTreeRegressor(
        max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=RANDOM_STATE))]))


# ------------------------------------------------------------------ ensembles
def make_rf(**p):
    params = dict(n_estimators=300, min_samples_leaf=5, max_features=0.5)
    params.update(p)
    return with_target_transform(Pipeline([("prep", preprocessor()), ("model", RandomForestRegressor(
        **params, n_jobs=-1, random_state=RANDOM_STATE))]))


def make_xgb(**p):
    params = dict(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0)
    params.update(p)
    return with_target_transform(Pipeline([("prep", preprocessor()), ("model", XGBRegressor(
        **params, tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE))]))


def make_ebm(**p):
    """EBM with median imputation first: EBM's charts cannot display missing values, so
    imputing keeps every learned effect visible. `max_rounds` is capped because notebook
    05 showed more rounds overfit (holdout MAE 56.6 at 300 rounds vs 60.3 at 3,000)."""
    params = dict(learning_rate=0.05, max_rounds=300, max_bins=256, interactions=10, max_leaves=3,
                  min_samples_leaf=4, outer_bags=4)
    params.update(p)
    order = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    types = ["continuous"] * len(NUMERIC_FEATURES) + ["nominal"] * len(CATEGORICAL_FEATURES)
    impute = ColumnTransformer([("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
                                ("cat", "passthrough", CATEGORICAL_FEATURES)],
                               verbose_feature_names_out=False).set_output(transform="pandas")
    return with_target_transform(Pipeline([("impute", impute), ("model", ExplainableBoostingRegressor(
        feature_names=order, feature_types=types, n_jobs=-1, random_state=RANDOM_STATE, **params))]))


def make_ngboost(max_depth: int = 4, min_samples_leaf: int = 20, **p):
    """Probabilistic boosting: predicts a full LogNormal distribution per household-month.
    LogNormal models log(kWh) as Normal, which matches the log-transform finding."""
    params = dict(n_estimators=500, learning_rate=0.05, minibatch_frac=0.8)
    params.update(p)
    return Pipeline([("prep", preprocessor()), ("model", NGBRegressor(
        Dist=LogNormal, Base=DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=min_samples_leaf),
        verbose=False, random_state=RANDOM_STATE, **params))])


def ngb_interval(pipe: Pipeline, X, level: float = 0.8, q: float | None = None):
    """Lower, upper and median kWh for one interval level.

    NGBoost gives log(kWh) ~ Normal(mu, sigma). Without `q` the interval is the model's own
    mu ± z·sigma (found to be over-confident in notebook 05). With `q` from the conformal
    calibration (notebook 05b) it is mu ± q·sigma, which has the promised coverage.
    """
    from scipy.stats import norm
    dist = pipe[-1].pred_dist(pipe[:-1].transform(X))
    mu, sigma = np.log(dist.params["scale"]), dist.params["s"]
    k = norm.ppf((1 + level) / 2) if q is None else q
    return np.exp(mu - k * sigma), np.exp(mu + k * sigma), np.exp(mu)


class AveragingEnsemble(BaseEstimator, RegressorMixin):
    """Parallel 'voting' ensemble: average of the members' kWh predictions."""

    def __init__(self, members):
        self.members = members

    def fit(self, X, y):
        self.fitted_ = [clone(m).fit(X, y) for m in self.members]
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.fitted_], axis=0)


class StackingEnsemble(BaseEstimator, RegressorMixin):
    """Stacked ensemble with out-of-fold base predictions and a non-negative linear meta-model.

    Rows are ordered by household (each house's months are contiguous), so an
    un-shuffled KFold keeps almost every household inside a single inner fold,
    which limits leakage into the meta-model.
    """

    def __init__(self, members, n_splits: int = 5):
        self.members = members
        self.n_splits = n_splits

    def fit(self, X, y):
        oof = np.zeros((len(y), len(self.members)))
        for tr, va in KFold(self.n_splits, shuffle=False).split(X):
            for j, m in enumerate(self.members):
                oof[va, j] = clone(m).fit(X.iloc[tr], y[tr]).predict(X.iloc[va])
        self.meta_ = LinearRegression(positive=True).fit(oof, y)
        self.fitted_ = [clone(m).fit(X, y) for m in self.members]
        return self

    def predict(self, X):
        return self.meta_.predict(np.column_stack([m.predict(X) for m in self.fitted_]))
