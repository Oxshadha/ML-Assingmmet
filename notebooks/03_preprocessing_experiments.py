# %% [markdown]
# # 03 · Preprocessing Experiments: Each Choice Decided by Evidence
#
# Notebooks 01–02 raised preprocessing questions. Each one is answered by a **controlled experiment**, one step at a time:
#
# | Exp | Question | Why it matters (from NB01–02) |
# |---|---|---|
# | E1 | **Text normalisation:** raw · remove artefacts · also remove invisible joiners · also tidy punctuation · remove all punctuation | rare human artefacts (bylines, URLs) and the joiner/encoding habit are fakeable shortcuts; social media has no punctuation at all |
# | E2 | **Truncation** of long texts | long human Wikipedia articles carry topic artefacts; app users paste excerpts |
# | E3 | **Near-copy filtering**: drop DeepSeek "paraphrases" that copy the human text, from training only | effectively label noise (NB01 step 6) |
#
# ### Protocol (same for every experiment)
# * **Development data** = official train + validation (7,644 texts). The official **test set (1,350) stays locked**.
# * **Stratified, source-grouped 5-fold CV × 2 repeats** = 10 paired scores per option. Every human text and its AI twin stay in the same fold (NB01).
# * Two **probe models** with different inductive biases, on the same features (word 1–2-grams + character 2–5-grams, TF-IDF). Words are split with a **Sinhala-aware tokeniser** (`WORD_TOKEN`; scikit-learn's default cuts Sinhala words at vowel signs, see NB04). This notebook was re-run after that fix: every option rose by 1.0–1.6 points, and **no ranking or decision changed**:
#   * logistic regression (probabilistic)
#   * linear SVM (margin-based)
# * Metrics: **accuracy** (balanced data, so fair), macro-F1, ROC-AUC, and **accuracy per domain**.
# * **Nadeau–Bengio corrected t-test** against the reference option.
# * **Decision rule (fixed in advance):**
#   * Prefer the **simplest / most robust** option unless another is **significantly** better (p < 0.05) for at least one probe and not worse for the other.
#   * For normalisation specifically, a *robust* option (one that removes fakeable cues) is preferred **if it costs ≤ 1 accuracy point**: a detector that can be fooled by deleting a URL is not trustworthy.

# %%
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from src.config import FIGURES_DIR, REPORTS_DIR
from src.download import load_raw
from src.text import LEVELS, normalise, truncate, WORD_TOKEN
from src.evaluation import grouped_cv, compare

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 180, "display.max_columns", 30)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"03_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

df = load_raw()
dev = df[df.split != "test"].reset_index(drop=True)
y, groups, domains = dev.label.values, (dev.domain + "|" + dev.source_id).values, dev.domain.values
print(f"development texts: {len(dev):,} | groups (human/AI pairs): {len(set(groups)):,} | test texts locked: {(df.split == 'test').sum():,}")

def features():
    return make_union(TfidfVectorizer(analyzer="word", token_pattern=WORD_TOKEN, ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                      TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=150000))
def probe(kind, level="raw", max_words=None):
    prep = FunctionTransformer(lambda s: s.map(lambda t: truncate(normalise(t, level), max_words)))
    clf = LogisticRegression(C=4, max_iter=3000) if kind == "LogReg" else LinearSVC(C=0.5)
    return lambda: make_pipeline(prep, features(), clf)

CACHE = REPORTS_DIR / "cache"; CACHE.mkdir(parents=True, exist_ok=True)
def cached_cv(key, make_model, **kw):
    """CV scores are saved per (experiment, option, probe) so re-running the notebook to add a cell is fast.
    Delete reports/cache to recompute everything from scratch."""
    f = CACHE / f"03_{key}.csv".replace(" ", "_").replace("·", "-").replace("/", "_")
    if f.exists():
        return pd.read_csv(f)
    r = grouped_cv(make_model, dev.text, y, groups, domains, **kw); r.to_csv(f, index=False); return r

def run(options: dict, reference: str, exp="E", **kw):
    res = {f"{p} · {name}": cached_cv(f"{exp}_{name}_{p}", probe(p, **cfg), **kw) for name, cfg in options.items() for p in ["LogReg", "SVM"]}
    tab = pd.concat([compare({k: v for k, v in res.items() if k.startswith(p)}, f"{p} · {reference}") for p in ["LogReg", "SVM"]])
    return res, tab

def plot(res, title, name):
    long = pd.concat([r.assign(option=k) for k, r in res.items()])
    fig, ax = plt.subplots(figsize=(11, 0.5 * len(res) + 1.5))
    sns.boxplot(data=long, y="option", x="accuracy", ax=ax, color="tab:cyan"); sns.stripplot(data=long, y="option", x="accuracy", ax=ax, color="k", size=3)
    ax.set_title(title); ax.set_xlabel("accuracy over 10 grouped CV folds"); savefig(name)

# %% [markdown]
# ## E1 · Text normalisation level

# %%
E1 = {lv: {"level": lv} for lv in LEVELS}
res1, tab1 = run(E1, "raw", exp="E1")
tab1.round(4)

# %%
plot(res1, "E1: normalisation level", "E1_normalisation")

# %% [markdown]
# **Observation (E1).**
# * **Removing artefacts** (bylines, URLs, hashtags, @mentions, emojis, "**") **costs nothing**: −0.04 points (LogReg) and −0.1 points (SVM), not significant (p ≥ 0.45). The model was not relying on these copy/paste traces, so we gain robustness for free.
# * **Removing the invisible joiners** costs 2.2 points overall (p ≤ 0.001), but the per-domain columns tell a split story:
#   * news **+0.7 to +1.1** and Wikipedia **+0.4 to +0.5** points (slightly *better*)
#   * **social media −7.4 to −8.1 points** (84.1% → 76.1–76.7%)
#
#   In social media, where there is no punctuation at all, the **keyboard-encoding habit is a large part of the signal**.
# * **Removing all punctuation** costs 2.5–2.6 points, mostly in news (−3.8 to −4.2) and Wikipedia (−3.1 to −3.2). Punctuation and sentence rhythm are genuine style signals there (NB02 step 3).
# * "tidy" adds nothing beyond "no_joiners".
#
# **Check before deciding:** is the joiner difference really concentrated in social media?

# %%
zw = dev.assign(has_zwj=dev.text.str.contains("‍")).groupby(["domain", "label"]).has_zwj.mean().unstack().rename(columns={0: "human", 1: "AI"}).mul(100).round(1)
zw.columns = [f"% of {c} texts with a joiner" for c in zw.columns]; zw

# %% [markdown]
# **Observation.** In news and Wikipedia almost every text, human or AI, contains joiners (96–99%). In **social media, not a single human post has a joiner (0.0%), while 65.6% of AI posts do.** An exact zero for thousands of human posts points to **how the human posts were collected or cleaned**, not to how Sinhala people write; real Sinhala phone keyboards do insert joiners for conjunct letters. On raw text the model learned **"joiner present → AI"** in social media, a dataset artefact that would wrongly flag genuine human posts typed on such keyboards.
#
# ## ✅ Decision E1: normalisation level = `no_joiners`
# Remove copy/paste artefacts **and** invisible joiners.
# * It costs nothing for artefacts and slightly **improves** news (+0.7 to +1.1) and Wikipedia (+0.4 to +0.5).
# * The social-media accuracy drops from 84% to **76–77%, and that is the honest figure**: the 84% was inflated by the artefact.
# * The pre-set rule ("accept a robust option only if it costs ≤ 1 point") is **explicitly overridden here, on evidence**. That rule exists to prevent shortcuts, and this one is a proven artefact (0.0% vs 65.6%).
# * Removing *all* punctuation (`no_punct`) is rejected: it removes genuine style signal in news and Wikipedia (−3 to −4 points). For pasted social-media posts with punctuation, the app will warn that social media is the hardest domain.

# %% [markdown]
# ## E2 · Truncating long texts
# Human Wikipedia articles can be 12,000 words long and carry topic artefacts (NB02). App users will paste excerpts. We truncate **both training and validation texts** to the first N words and compare: no limit · 500 · 300 · 150 · 75 words.

# %%
E2 = {"no limit": {"level": "no_joiners"}} | {f"first {n} words": {"level": "no_joiners", "max_words": n} for n in [500, 300, 150, 75]}
res2, tab2 = run(E2, "no limit", exp="E2")
tab2.round(4)

# %%
plot(res2, "E2: truncation (normalisation = no_joiners)", "E2_truncation")

# %% [markdown]
# **Observation (E2).**
# * **Truncating to 500 words costs nothing measurable**: −0.05 (LogReg) and −0.15 (SVM) points, p ≥ 0.41.
# * Below that, accuracy falls steadily: 300 words −0.5 to −0.6 (borderline, p ≈ 0.08), **150 words −1.1 to −1.3 (p ≤ 0.012)**, **75 words −3.3 to −3.4**.
# * **More text = more evidence of style.** Wikipedia (long texts) suffers most from short limits; social media (already short) barely changes.
#
# ## ✅ Decision E2: truncate every text to its first 500 words
# * It costs nothing (p ≥ 0.41).
# * It removes the extreme-length human Wikipedia articles that carried topic artefacts (NB02), speeds up training, and matches what the app will receive.
# * **Practical consequence for the app:** a 75-word excerpt is detected about 3 points less accurately than a full text. The app will **warn that very short texts are less reliable**.

# %% [markdown]
# ## E3 · Removing DeepSeek "near-copies" from training
# NB01 found AI "paraphrases" that copy most of the human text (word overlap with the human twin ≥ 0.8; all from DeepSeek-V3). As training examples they teach the model that human-looking text is "AI", i.e. label noise. Options, applied to the **training folds only**:
# * keep all
# * drop AI texts with overlap ≥ 0.8
# * drop AI texts with overlap ≥ 0.6
# * drop the whole pair (AI text **and** its human twin) when overlap ≥ 0.8
#
# Validation folds always contain every text, so the comparison is fair.

# %%
import re as _re
def _ws(t): return set(t.split())
H = dev[dev.label == 0].set_index(["domain", "source_id"]).text
overlap = np.array([np.nan if l == 0 else len(_ws(t) & _ws(H.loc[(d, s)])) / max(len(_ws(t) | _ws(H.loc[(d, s)])), 1)
                    for t, l, d, s in zip(dev.text, dev.label, dev.domain, dev.source_id)])
pair_overlap = pd.Series(overlap).groupby(groups).transform("max").values
print({f"AI texts with overlap ≥ {c}": int((overlap >= c).sum()) for c in [0.6, 0.8]})
base_cfg = {"level": "no_joiners", "max_words": 500}
filters = {"keep all": None,
           "drop AI near-copies ≥ 0.8": lambda idx: ~(overlap[idx] >= 0.8),
           "drop AI near-copies ≥ 0.6": lambda idx: ~(overlap[idx] >= 0.6),
           "drop whole pair if ≥ 0.8": lambda idx: ~(pair_overlap[idx] >= 0.8)}
res3 = {}
for name, flt in filters.items():
    for p in ["LogReg", "SVM"]:
        res3[f"{p} · {name}"] = cached_cv(f"E3_{name}_{p}".replace("≥", "ge"), probe(p, **base_cfg), train_filter=flt)
tab3 = pd.concat([compare({k: v for k, v in res3.items() if k.startswith(p)}, f"{p} · keep all") for p in ["LogReg", "SVM"]])
tab3.round(4)

# %% [markdown]
# **Observation (E3).**
# * There are 83 AI near-copies (≥ 0.8 overlap) and 222 with ≥ 0.6 among 7,644 development texts.
# * Dropping the ≥ 0.8 near-copies, or their whole pairs, makes **no difference**: −0.1 to +0.03 points, p ≥ 0.63.
# * Dropping at ≥ 0.6 slightly **hurts** (−0.3 points, not significant, p ≥ 0.26), because it throws away useful moderate paraphrases.
# * The near-copies are too few to confuse the model.
#
# ## ✅ Decision E3: keep all texts for training
# This is the simplest option and keeps every piece of data. Near-copies will still be **reported separately** in the final evaluation (NB06), as an honest caveat.

# %% [markdown]
# ## Summary of Notebook 03
# | Exp | Result | Decision |
# |---|---|---|
# | E1 normalisation | artefact removal is free; joiners split by domain (news/Wikipedia +0.4 to +1.1, social −7 to −8); social-media human posts have **0.0%** joiners vs 65.6% AI, a collection artefact; removing all punctuation costs 3–4 points in news/Wikipedia | **`no_joiners`**: remove artefacts + invisible joiners. Honest social-media accuracy ≈ 76% |
# | E2 truncation | 500 words costs nothing (p ≥ 0.41); 150 −1.2 and 75 −3.3 points | **first 500 words**; the app warns on very short texts |
# | E3 near-copies | no effect (p ≥ 0.63); stricter filtering slightly hurts | **keep all** training texts; report near-copies separately |
#
# **Pipeline so far:** `remove artefacts → remove invisible joiners → first 500 words`. Development CV accuracy is about **86%** (LogReg 86.0%, SVM 86.4%), ROC-AUC about 0.94.
#
# **Next → Notebook 04:** how to *represent* the text as numbers: n-gram types, encoding and weighting (counts, binary, TF-IDF, sublinear), normalisation and scaling, vocabulary size, and whether hand-crafted style features (sentence rhythm, spelling) add anything.
