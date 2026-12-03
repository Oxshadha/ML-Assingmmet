"""Model factories for Sinhala AI-text detection (compared in notebook 05).

All text models share the representation chosen in notebook 04 (char 2-5 sublinear TF-IDF,
L2, 75k features). Families:
  baselines        : majority class; best single style rule; style-features-only logistic regression
  single models    : Multinomial / Complement Naive Bayes, logistic regression, linear SVM, k-NN, decision tree
  new (not in lectures): NB-SVM (Wang & Manning 2012): naive-Bayes log-count-ratio feature weighting + a linear
                     classifier
  ensembles        : Random Forest, XGBoost, LightGBM (boosting on sparse n-grams), soft voting, stacking

FINAL MODEL (selected in notebook 05, 10 x 5-fold grouped CV, +1.04 points over NB-SVM, p_holm = 0.012):
  soft vote of char NB-SVM + word NB-SVM + tuned LightGBM  -> make_final()
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE, TFIDF_PARAMS
from src.text import WORD_TOKEN
from src.style import StyleFeatures


def tfidf(**override):
    return TfidfVectorizer(**{**TFIDF_PARAMS, **override})


def word_tfidf(**override):
    """Sinhala-aware word 1-2-grams (see WORD_TOKEN: the default scikit-learn pattern breaks Sinhala words)."""
    return TfidfVectorizer(**{**dict(analyzer="word", token_pattern=WORD_TOKEN, ngram_range=(1, 2), min_df=2, sublinear_tf=True), **override})


LGB_TUNED = dict(n_estimators=1200, learning_rate=0.045, num_leaves=23, colsample_bytree=0.10, min_child_samples=11, reg_lambda=0.026)


class NBSVM(ClassifierMixin, BaseEstimator):
    """Naive-Bayes-weighted linear classifier (Wang & Manning, 2012).

    r = log( (p + alpha) / ||p + alpha||_1 ) - log( (q + alpha) / ||q + alpha||_1 ),
    where p and q are the summed feature values in positive and negative training texts.
    The features are multiplied by r, so n-grams typical of one class get larger weights,
    and a regularised logistic regression is trained on the scaled features. Its coefficients
    remain per-n-gram, so explanations stay exact.
    """

    def __init__(self, alpha: float = 1.0, C: float = 4.0, binarize: bool = False):
        self.alpha, self.C, self.binarize = alpha, C, binarize

    def _x(self, X):
        X = sparse.csr_matrix(X)
        return (X > 0).astype(float) if self.binarize else X

    def fit(self, X, y):
        X, y = self._x(X), np.asarray(y)
        p = np.asarray(X[y == 1].sum(0)).ravel() + self.alpha
        q = np.asarray(X[y == 0].sum(0)).ravel() + self.alpha
        self.r_ = np.log(p / p.sum()) - np.log(q / q.sum())
        self.clf_ = LogisticRegression(C=self.C, max_iter=5000).fit(X.multiply(self.r_).tocsr(), y)
        self.classes_ = self.clf_.classes_
        return self

    def predict_proba(self, X):
        return self.clf_.predict_proba(self._x(X).multiply(self.r_).tocsr())

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


class SingleRule(ClassifierMixin, BaseEstimator):
    """The 'strongest simple method' baseline: one style feature and one threshold.

    On the training data it tries every style feature (both directions) and every candidate
    threshold, and keeps the single rule with the best accuracy. No combination of features.
    """

    def fit(self, X, y):
        F = StyleFeatures().transform(X); y = np.asarray(y); best = (-1, None)
        for j in range(F.shape[1]):
            for sign in (1, -1):
                v = sign * F[:, j]
                for t in np.unique(np.quantile(v, np.linspace(0.02, 0.98, 97))):
                    acc = ((v > t).astype(int) == y).mean()
                    if acc > best[0]:
                        best = (acc, (j, sign, t))
        self.feature_, self.sign_, self.threshold_ = best[1]
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        v = self.sign_ * StyleFeatures().transform(X)[:, self.feature_]
        p = 1 / (1 + np.exp(-(v - self.threshold_) / (np.std(v) + 1e-9)))   # monotone score for ROC-AUC
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make(name: str, **p):
    """Return an unfitted pipeline: text -> features -> classifier."""
    if name == "majority":
        return make_pipeline(tfidf(max_features=10), DummyClassifier(strategy="most_frequent"))
    if name == "single_rule":
        return SingleRule()
    if name == "style_logreg":
        return make_pipeline(StyleFeatures(), StandardScaler(), LogisticRegression(max_iter=2000))
    if name == "multinomial_nb":
        return make_pipeline(tfidf(), MultinomialNB(alpha=p.get("alpha", 0.1)))
    if name == "complement_nb":
        return make_pipeline(tfidf(), ComplementNB(alpha=p.get("alpha", 0.3)))
    if name == "logreg":
        return make_pipeline(tfidf(), LogisticRegression(C=p.get("C", 4.0), max_iter=5000))
    if name == "linear_svm":   # calibrated so it outputs probabilities
        return make_pipeline(tfidf(), CalibratedClassifierCV(LinearSVC(C=p.get("C", 0.5)), cv=3))
    if name == "knn":
        return make_pipeline(tfidf(), KNeighborsClassifier(n_neighbors=p.get("k", 25), metric="cosine", weights="distance"))
    if name == "decision_tree":
        return make_pipeline(tfidf(), DecisionTreeClassifier(max_depth=p.get("max_depth", 20), min_samples_leaf=5, random_state=RANDOM_STATE))
    if name == "nbsvm":
        return make_pipeline(tfidf(), NBSVM(alpha=p.get("alpha", 1.0), C=p.get("C", 4.0), binarize=p.get("binarize", False)))
    if name == "random_forest":
        return make_pipeline(tfidf(), RandomForestClassifier(n_estimators=p.get("n_estimators", 400), max_features=p.get("max_features", "sqrt"),
                                                             min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE))
    if name == "xgboost":
        from xgboost import XGBClassifier
        return make_pipeline(tfidf(), XGBClassifier(n_estimators=p.get("n_estimators", 300), learning_rate=p.get("learning_rate", 0.1),
                                                    max_depth=p.get("max_depth", 6), subsample=0.8, colsample_bytree=p.get("colsample_bytree", 0.1),
                                                    tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE, eval_metric="logloss"))
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return make_pipeline(tfidf(), LGBMClassifier(n_estimators=p.get("n_estimators", 600), learning_rate=p.get("learning_rate", 0.05),
                                                     num_leaves=p.get("num_leaves", 31), colsample_bytree=0.3, subsample=0.8, subsample_freq=1,
                                                     n_jobs=-1, random_state=RANDOM_STATE, verbose=-1))
    if name == "nbsvm_char":     # tuned in notebook 05
        return make_pipeline(tfidf(), NBSVM(alpha=0.5, C=0.1, binarize=True))
    if name == "nbsvm_word":     # tuned in notebook 05
        return make_pipeline(word_tfidf(), NBSVM(alpha=1.0, C=0.5, binarize=True))
    if name == "lightgbm_tuned":  # tuned in notebook 05 (Optuna trial 12)
        from lightgbm import LGBMClassifier
        return make_pipeline(tfidf(), LGBMClassifier(**LGB_TUNED, subsample=0.8, subsample_freq=1, n_jobs=-1,
                                                     random_state=RANDOM_STATE, verbose=-1))
    raise ValueError(name)


def make_voting(members: list[str]):
    """Soft voting over separately vectorised members (each member is its own pipeline)."""
    return VotingClassifier([(m, make(m)) for m in members], voting="soft")


def make_stacking(members: list[str]):
    return StackingClassifier([(m, make(m)) for m in members], final_estimator=LogisticRegression(max_iter=2000),
                              stack_method="predict_proba", cv=5)


FINAL_MEMBERS = ["nbsvm_char", "nbsvm_word", "lightgbm_tuned"]


def make_final():
    """The selected model: unweighted soft vote (mean probability) of the three members."""
    return VotingClassifier([(m, make(m)) for m in FINAL_MEMBERS], voting="soft")


# Platt scaling of the vote, fitted in notebook 06 on the out-of-fold development scores of NB05 (never on test data):
# P(AI) = sigmoid(PLATT_A * logit(mean member probability) + PLATT_B). Fixes the vote's under-confidence (test ECE 0.040 -> 0.022).
PLATT_A, PLATT_B = 1.300, -0.042


def calibrate(p_vote):
    p = np.clip(np.asarray(p_vote, float), 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-(PLATT_A * np.log(p / (1 - p)) + PLATT_B)))
