"""Text normalisation levels for Sinhala AI-text detection (compared in notebook 03).

Level names (cumulative where noted):
  raw          : text as released
  no_artefacts : remove copy/paste and scraping traces that are not writing style:
                 URLs, @mentions, '#' signs, emojis, '**', a leading "(byline)"
  no_joiners   : no_artefacts + remove the invisible zero-width joiner / non-joiner
                 (keyboard-encoding habit, trivially fakeable)
  tidy         : no_joiners + unify quotes, dashes and ellipses, collapse whitespace
  no_punct     : no_artefacts + remove ALL punctuation and symbols (what the dataset
                 already did to social media), making every domain look alike
"""
from __future__ import annotations

import re
import unicodedata

URL = re.compile(r"https?://\S+|www\.\S+")
MENTION = re.compile(r"@\w+")
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿️]")
BYLINE = re.compile(r"^\s*\([^)]{0,80}\)\s*")
ZW = re.compile("[‌‍]")
LEVELS = ["raw", "no_artefacts", "no_joiners", "tidy", "no_punct"]
# A Sinhala word = a run of Sinhala-block characters (letters AND vowel signs) or of Latin letters or digits.
# scikit-learn's default token pattern (\b\w\w+\b) must NOT be used: vowel signs and the virama are
# combining marks, not \w, so it cuts words apart (e.g. "ආර්ථිකය" -> "ආර", "කය"; "ලංකාවේ" is lost).
WORD_TOKEN = r"[\u0D80-\u0DFF\u200D]+|[A-Za-z]+|\d+"


def no_artefacts(t: str) -> str:
    t = URL.sub(" ", t)
    t = MENTION.sub(" ", t)
    t = t.replace("#", " ").replace("**", " ")
    t = EMOJI.sub(" ", t)
    return BYLINE.sub("", t)


def is_punct_or_symbol(c: str) -> bool:
    """Unicode categories P* (punctuation) and S* (symbols). Sinhala vowel signs are category M
    (marks) and must be kept: a regex like [^\\w\\s] wrongly treats them as punctuation."""
    return unicodedata.category(c)[0] in "PS"


def strip_punct(t: str) -> str:
    return "".join(" " if is_punct_or_symbol(c) else c for c in t)


def tidy(t: str) -> str:
    t = re.sub("[“”„\"]", '"', t)
    t = re.sub("[‘’`]", "'", t)
    t = re.sub("[–—]", "-", t)
    t = t.replace("…", "...")
    return re.sub(r"\s+", " ", t).strip()


def normalise(t: str, level: str = "raw") -> str:
    if level == "raw":
        return t
    t = no_artefacts(t)
    if level == "no_artefacts":
        return t
    if level == "no_punct":
        return re.sub(r"\s+", " ", strip_punct(t)).strip()
    t = ZW.sub("", t)
    if level == "no_joiners":
        return t
    if level == "tidy":
        return tidy(t)
    raise ValueError(f"unknown level {level!r}; choose from {LEVELS}")


def truncate(t: str, max_words: int | None) -> str:
    if not max_words:
        return t
    w = t.split()
    return t if len(w) <= max_words else " ".join(w[:max_words])


def clean(t: str) -> str:
    """The preprocessing chosen in NB03, applied identically in training, evaluation and the app."""
    from src.config import MAX_WORDS, NORMALISATION
    return truncate(normalise(t, NORMALISATION), MAX_WORDS)
