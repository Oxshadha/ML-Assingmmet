"""Inference used by the web app and the API: calibrated P(AI), a cautious verdict, warnings and an explanation.

The policy follows the test-set findings of notebook 06:
* below 50 words no verdict is given (accuracy falls to ~78% and false accusations rise sharply);
* 50-100 words: a warning; social-media style text: lower reliability (77.6% vs 90-94%);
* the score is evidence for a person to weigh, never proof.
"""
from __future__ import annotations

import json
import re
import warnings as _warnings
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.config import MAX_WORDS, MODELS_DIR
from src.explain import Explainer
from src.text import clean

_warnings.filterwarnings("ignore", message="X does not have valid feature names")   # LightGBM inside a text pipeline
SINHALA = re.compile(r"[඀-෿]")
LETTER = re.compile(r"[^\W\d_]")
BANDS = [(0.9, "very likely AI-generated"), (0.7, "likely AI-generated"), (0.3, "uncertain"),
         (0.1, "likely human-written"), (0.0, "very likely human-written")]
DOMAINS = {"news": "news article", "wikipedia": "encyclopaedia / formal article", "social_media": "social-media post"}


class Detector:
    def __init__(self, model_path=MODELS_DIR / "final_model.joblib", meta_path=MODELS_DIR / "metadata.json"):
        self.model = joblib.load(model_path)
        self.meta = json.loads(open(meta_path, encoding="utf-8").read())
        self.a, self.b = self.meta["calibration"]["a"], self.meta["calibration"]["b"]
        self.min_words, self.warn_words = self.meta["policy"]["min_words"], self.meta["policy"]["warn_words"]
        self.explainer = Explainer(self.model)

    def calibrate(self, p):
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        return 1 / (1 + np.exp(-(self.a * np.log(p / (1 - p)) + self.b)))

    def analyse(self, text: str, domain: str | None = None, explain: bool = True) -> dict:
        raw_words = len(text.split())
        c = clean(text)
        n_words = len(c.split())
        n_si = len(SINHALA.findall(c))                                   # Sinhala letters and vowel signs
        n_other = len([ch for ch in LETTER.findall(c) if not SINHALA.match(ch)])
        sinhala_share = n_si / max(n_si + n_other, 1)
        members = {k: float(e.predict_proba(pd.Series([c]))[0, 1]) for k, e in self.model.named_estimators_.items()}
        p_vote = float(np.mean(list(members.values())))
        p = float(self.calibrate(p_vote))
        band = next(label for cut, label in BANDS if p >= cut)

        warnings = []
        if n_words < self.min_words:
            status = "too_short"
            warnings.append(f"Only {n_words} words. Below {self.min_words} words the detector is not reliable, so no verdict is given.")
        else:
            status = "ok"
            if n_words < self.warn_words:
                warnings.append(f"Short text ({n_words} words). Below {self.warn_words} words, human texts are flagged as AI much more often.")
        if sinhala_share < 0.5:
            status = "not_sinhala"
            warnings.insert(0, "Most of this text is not Sinhala. The detector was trained on Sinhala only, so no verdict is given.")
        if raw_words > MAX_WORDS:
            warnings.append(f"Only the first {MAX_WORDS} words were analysed.")
        if domain == "social_media":
            warnings.append("Social-media posts are the hardest case (77.6% test accuracy, vs 90-94% for news and Wikipedia).")
        if len({v >= 0.5 for v in members.values()}) > 1:
            warnings.append("The three member models disagree on this text, so treat the result with extra caution.")
        out = {"probability_ai": p, "probability_uncalibrated": p_vote, "verdict": {"ok": band, "too_short": "too short to judge", "not_sinhala": "not Sinhala text"}[status],
               "status": status, "n_words": n_words, "sinhala_share": sinhala_share, "members": members, "warnings": warnings}
        if explain:
            out["explanation"] = self.explainer.explain(c)
        return out


@lru_cache(maxsize=1)
def get_detector() -> Detector:
    return Detector()
