"""Model factories for every candidate architecture (notebook 05).

single models     : prior baseline, logistic regression, decision tree, RBF-SVM, k-NN
parallel ensemble : random forest (bagging), soft-voting ensemble
sequential ensem. : XGBoost (gradient boosting)
glass-box         : Explainable Boosting Machine (GA2M) - the main candidate
stacked ensemble  : base models -> logistic meta-model
"""
from __future__ import annotations

import numpy as np
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import RANDOM_STATE

POS_WEIGHT = (1 - 0.1725) / 0.1725      # negatives / positives in the training homes


def _log1p(a):
    return np.log1p(np.clip(a, 0, None))


def _scaled():
    """median imputation + 'was missing' flags, log1p, standardisation (notebook 04, part E)"""
    return [SimpleImputer(strategy="median", add_indicator=True), FunctionTransformer(_log1p), StandardScaler()]


def make_prior():
    return DummyClassifier(strategy="prior")


def make_logreg(C: float = 1.0):
    return make_pipeline(*_scaled(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def make_tree(max_depth: int = 4):
    return make_pipeline(SimpleImputer(strategy="median"), DecisionTreeClassifier(
        max_depth=max_depth, min_samples_leaf=10, class_weight="balanced", random_state=RANDOM_STATE))


def make_svm():
    return make_pipeline(*_scaled(), SVC(C=1.0, kernel="rbf", class_weight="balanced", probability=True, random_state=RANDOM_STATE))


def make_knn(k: int = 25):
    return make_pipeline(*_scaled(), KNeighborsClassifier(n_neighbors=k, weights="distance"))


def make_rf(**p):
    params = dict(n_estimators=500, min_samples_leaf=3, max_features="sqrt", class_weight="balanced_subsample")
    params.update(p)
    return make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(**params, n_jobs=-1, random_state=RANDOM_STATE))


def make_xgb(weighted: bool = True, **p):
    params = dict(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=3, reg_lambda=1.0)
    params.update(p)
    return XGBClassifier(**params, scale_pos_weight=POS_WEIGHT if weighted else 1.0, eval_metric="logloss",
                         tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE)


class EBM(ExplainableBoostingClassifier):
    """EBM with optional class weighting (passed as sample weights) so it fits the same CV loop."""

    def __init__(self, weighted: bool = False, learning_rate=0.02, max_rounds=1000, max_bins=128, interactions=5,
                 max_leaves=3, min_samples_leaf=4, outer_bags=8, early_stopping_rounds=50, random_state=RANDOM_STATE, n_jobs=-1):
        super().__init__(learning_rate=learning_rate, max_rounds=max_rounds, max_bins=max_bins, interactions=interactions,
                         max_leaves=max_leaves, min_samples_leaf=min_samples_leaf, outer_bags=outer_bags,
                         early_stopping_rounds=early_stopping_rounds, random_state=random_state, n_jobs=n_jobs)
        self.weighted = weighted

    def fit(self, X, y, sample_weight=None):
        if self.weighted and sample_weight is None:
            y_ = np.asarray(y)
            sample_weight = np.where(y_ == 1, POS_WEIGHT, 1.0)
        return super().fit(X, y, sample_weight=sample_weight)


def make_ebm(**p):
    return EBM(**p)


def make_voting(members):
    return VotingClassifier([(f"m{i}", m) for i, m in enumerate(members)], voting="soft")


def make_stacking(members):
    return StackingClassifier([(f"m{i}", m) for i, m in enumerate(members)],
                              final_estimator=LogisticRegression(max_iter=2000), stack_method="predict_proba", cv=5)
