"""Tests for preprocessing, the detector policy, the explanations and the API."""
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.predict import get_detector
from src.text import WORD_TOKEN, clean
import re

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = json.loads((ROOT / "data" / "demo" / "examples.json").read_text(encoding="utf-8"))["examples"]


@pytest.fixture(scope="module")
def det():
    return get_detector()


def test_clean_removes_joiners_and_truncates():
    assert "‍" not in clean("ශ්‍රී ලංකාව")
    assert len(clean(" ".join(["වචනය"] * 800)).split()) == 500


def test_sinhala_tokeniser_keeps_whole_words():
    # the default scikit-learn pattern would cut "ආර්ථිකය" apart at the vowel signs
    assert re.findall(WORD_TOKEN, "ආර්ථිකය ලංකාවේ 2024 AI") == ["ආර්ථිකය", "ලංකාවේ", "2024", "AI"]


def test_short_text_gets_no_verdict(det):
    r = det.analyse("මෙය ඉතා කෙටි පාඨයකි.")
    assert r["status"] == "too_short" and r["verdict"] == "too short to judge"


def test_examples_are_scored_with_valid_probabilities(det):
    for e in EXAMPLES:
        r = det.analyse(e["text"], domain=e["domain"])
        assert 0 <= r["probability_ai"] <= 1 and r["status"] == "ok"
        assert set(r["members"]) == {"nbsvm_char", "nbsvm_word", "lightgbm_tuned"}


def test_clear_examples_are_classified_correctly(det):
    # the first six examples were picked as typical, correctly classified test texts
    for e in EXAMPLES[:6]:
        assert (det.analyse(e["text"], explain=False)["probability_ai"] >= 0.5) == (e["label"] == "AI"), e["title"]


def test_calibration_is_monotone(det):
    p = np.linspace(0.01, 0.99, 50)
    assert np.all(np.diff(det.calibrate(p)) > 0)


def test_explanation_covers_every_word_and_points_the_right_way(det):
    e = EXAMPLES[0]
    r = det.analyse(e["text"])
    words = r["explanation"]["words"]
    assert len(words) == len(clean(e["text"]).split())
    assert sum(v for _, v in words) > 0 if r["probability_ai"] >= 0.5 else sum(v for _, v in words) < 0


def test_social_media_and_disagreement_warnings(det):
    e = next(x for x in EXAMPLES if x["domain"] == "social_media")
    assert any("Social-media" in w for w in det.analyse(e["text"], domain="social_media", explain=False)["warnings"])


def test_api_health_and_predict():
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "ok"
        r = c.post("/predict", json={"text": EXAMPLES[0]["text"], "domain": EXAMPLES[0]["domain"]})
        assert r.status_code == 200
        body = r.json()
        assert 0 <= body["probability_ai"] <= 1 and body["words"]
        assert c.post("/predict", json={"text": "", "domain": "news"}).status_code == 422
        assert c.post("/predict", json={"text": "පාඨය", "domain": "blog"}).status_code == 422
