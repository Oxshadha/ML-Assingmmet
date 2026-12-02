"""Hand-crafted style features for Sinhala text (hypotheses confirmed in notebook 02).

Each feature has a reason:
  burstiness           variation of sentence length (AI writes more uniform sentences)
  mean_sentence_words  average sentence length
  n_sentences          number of sentences (0-1 for unpunctuated social media)
  nonstandard_spelling share of non-standard forms in five well-known spelling pairs (humans >> AI)
  mattr                length-independent vocabulary richness (AI slightly richer)
  log_words            text length
  digit_ratio, latin_ratio, punct_ratio   character composition (punctuation by Unicode category)
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

SPELLING_PAIRS = {"සඳහා": "සදහා", "කළ": "කල", "තුළ": "තුල", "වූ": "වු", "ලදී": "ලදි"}
TOKEN = re.compile(r"[඀-෿‍]+|[A-Za-z]+|\d+")
FEATURES = ["burstiness", "mean_sentence_words", "n_sentences", "nonstandard_spelling", "mattr", "log_words",
            "digit_ratio", "latin_ratio", "punct_ratio"]


def _mattr(tk, w=50):
    if len(tk) < w:
        return len(set(tk)) / max(len(tk), 1)
    return float(np.mean([len(set(tk[i:i + w])) / w for i in range(0, len(tk) - w + 1, 5)]))


def style_features(t: str) -> dict:
    tk = TOKEN.findall(t)
    sents = [s for s in re.split(r"[.?!\n]+", t) if s.split()]
    L = np.array([len(s.split()) for s in sents]) if sents else np.array([len(t.split())])
    c = Counter(tk)
    std, non = sum(c[s] for s in SPELLING_PAIRS), sum(c[n] for n in SPELLING_PAIRS.values())
    n = max(len(t), 1)
    return {
        "burstiness": float(L.std() / L.mean()) if len(L) >= 3 and L.mean() > 0 else 0.0,
        "mean_sentence_words": float(L.mean()),
        "n_sentences": len(sents),
        "nonstandard_spelling": non / (std + non) if std + non else 0.0,
        "mattr": _mattr(tk),
        "log_words": float(np.log1p(len(t.split()))),
        "digit_ratio": sum(ch.isdigit() for ch in t) / n,
        "latin_ratio": len(re.findall(r"[A-Za-z]", t)) / n,
        "punct_ratio": sum(unicodedata.category(ch)[0] in "PS" for ch in t) / n,
    }


class StyleFeatures(BaseEstimator, TransformerMixin):
    """sklearn transformer: iterable of texts -> dense matrix of style features."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return pd.DataFrame([style_features(t) for t in X], columns=FEATURES).to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURES)
