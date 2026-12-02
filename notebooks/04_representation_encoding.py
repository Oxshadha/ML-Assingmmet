# %% [markdown]
# # 04 · Representation, Encoding & Standardisation: Turning Sinhala Text into Numbers
#
# A model cannot read text, so each text becomes a vector. This notebook decides **how**, step by step, each step based on the previous result:
#
# | Step | Question |
# |---|---|
# | A | **Units:** words, word pairs, or character n-grams (inside words, or across word boundaries)? |
# | B | **Encoding and weighting:** raw counts, binary presence, TF-IDF, sublinear TF-IDF? |
# | C | **Standardisation / normalisation:** L2 length-normalisation, max-abs scaling, standard scaling, none? |
# | D | **Vocabulary size:** minimum document frequency and maximum number of features |
# | E | **Hand-crafted style features** (sentence rhythm, spelling, vocabulary richness): do they add anything on top of n-grams? |
#
# Same protocol as NB03: development texts only, source-grouped stratified 5-fold × 2, two probes (logistic regression, linear SVM), corrected t-tests, cached results.
#
# The NB03 preprocessing (remove artefacts + invisible joiners → first 500 words) is **stateless**: it learns nothing from the data. So it is applied once before cross-validation, which is leak-free.

# %%
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC

from src.config import FIGURES_DIR, REPORTS_DIR, NORMALISATION, MAX_WORDS
from src.download import load_raw
from src.text import normalise, truncate, WORD_TOKEN
from src.evaluation import grouped_cv, compare

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 190, "display.max_columns", 30)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"04_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

df = load_raw()
dev = df[df.split != "test"].reset_index(drop=True)
dev["clean"] = dev.text.map(lambda t: truncate(normalise(t, NORMALISATION), MAX_WORDS))
y, groups, domains = dev.label.values, (dev.domain + "|" + dev.source_id).values, dev.domain.values
CACHE = REPORTS_DIR / "cache"; CACHE.mkdir(parents=True, exist_ok=True)

def cached_cv(key, make_model, X=None, **kw):
    f = CACHE / f"04_{key}.csv".replace(" ", "_").replace("·", "-").replace("/", "_").replace("+", "plus").replace("≥", "ge")
    if f.exists(): return pd.read_csv(f)
    r = grouped_cv(make_model, dev.clean if X is None else X, y, groups, domains, **kw); r.to_csv(f, index=False); return r

def clf(kind):
    return LogisticRegression(C=4, max_iter=3000) if kind == "LogReg" else LinearSVC(C=0.5)

def run(options: dict, reference: str, exp: str):
    res = {f"{p} · {n}": cached_cv(f"{exp}_{n}_{p}", (lambda f=f, p=p: make_pipeline(f(), clf(p)))) for n, f in options.items() for p in ["LogReg", "SVM"]}
    return res, pd.concat([compare({k: v for k, v in res.items() if k.startswith(p)}, f"{p} · {reference}") for p in ["LogReg", "SVM"]])

def plot(res, title, name):
    long = pd.concat([r.assign(option=k) for k, r in res.items()])
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(res) + 1.5))
    sns.boxplot(data=long, y="option", x="accuracy", ax=ax, color="tab:cyan"); ax.set_title(title); ax.set_xlabel("accuracy, 10 grouped CV folds"); savefig(name)

# %% [markdown]
# ## Step A · Which text units?
# * **word 1-grams:** single words
# * **word 1–2-grams:** + word pairs (phrases such as "පිළිබඳව ද")
# * **char_wb 2–5:** character 2–5-grams *inside* word boundaries (word parts: endings, spelling)
# * **char 2–5:** character n-grams *across* word boundaries (also captures spacing and word junctions)
# * **combinations** of word and character units
#
# All use sublinear TF-IDF (step B tests the weighting).
#
# **First, what counts as a word?** scikit-learn's default word tokeniser keeps runs of `\w` characters. In Sinhala, the vowel signs (e.g. ා, ේ) and the virama (්) are **combining marks**, which Python does not count as `\w`, so the default tokeniser cuts words apart. An earlier version of this notebook used it by mistake. The cell below shows the damage; all word features now use a Sinhala-aware pattern (`WORD_TOKEN` in `src/text.py`).

# %%
import re
example = "ශ්රී ලංකාවේ ආර්ථිකය සහ විවිධ ක්ෂේත්ර"
print("default tokeniser :", re.findall(r"(?u)\b\w\w+\b", example))
print("Sinhala-aware     :", re.findall(WORD_TOKEN, example))
sample = dev.clean.sample(500, random_state=0)
n_default = sample.map(lambda t: len(re.findall(r"(?u)\b\w\w+\b", t))).sum(); n_fixed = sample.map(lambda t: len(re.findall(WORD_TOKEN, t))).sum()
print(f"500 texts: default finds {n_default:,} tokens, Sinhala-aware {n_fixed:,}, whitespace split {sample.str.split().map(len).sum():,}")

# %%
tf = dict(sublinear_tf=True, min_df=2)
wtf = dict(token_pattern=WORD_TOKEN, **tf)
A = {
    "word 1": lambda: TfidfVectorizer(analyzer="word", ngram_range=(1, 1), **wtf),
    "word 1-2": lambda: TfidfVectorizer(analyzer="word", ngram_range=(1, 2), **wtf),
    "char_wb 2-5": lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=150000, **tf),
    "char 2-5": lambda: TfidfVectorizer(analyzer="char", ngram_range=(2, 5), max_features=150000, **tf),
    "word 1-2 + char_wb 2-5": lambda: make_union(TfidfVectorizer(analyzer="word", ngram_range=(1, 2), **wtf),
                                                 TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=150000, **tf)),
    "word 1-2 + char 2-5": lambda: make_union(TfidfVectorizer(analyzer="word", ngram_range=(1, 2), **wtf),
                                              TfidfVectorizer(analyzer="char", ngram_range=(2, 5), max_features=150000, **tf)),
}
resA, tabA = run(A, "word 1-2 + char_wb 2-5", "A")
tabA.round(4)

# %%
plot(resA, "Step A: text units", "A_units")

# %%
# effect of the tokeniser fix: the same word options with the broken default tokeniser (results kept from the earlier run)
fix = pd.DataFrame({k: {"broken tokeniser": pd.read_csv(CACHE / f"04_Abroken_{k.split(' · ')[1].replace(' ', '_').replace('+', 'plus')}_{k.split(' · ')[0]}.csv").accuracy.mean(),
                        "Sinhala-aware": v.accuracy.mean()} for k, v in resA.items() if "word" in k}).T
fix["gain"] = fix["Sinhala-aware"] - fix["broken tokeniser"]; fix.round(4)

# %% [markdown]
# **Observation (step A, Sinhala-aware word tokeniser).**
# * **The tokeniser fix matters a lot for words:** word 1-grams rise from 72.7% to 81.7–82.0% (+9 points), word 1–2-grams from 75.6–76.0% to 82.3–82.9%. With the broken default tokeniser, words were judged on fragments.
# * **Character n-grams still beat words clearly:** char 2–5 reaches 86.0–86.4%, about 4 points above the best word model (p < 0.001).
#   * Sinhala carries grammar *inside* words (case, tense and politeness endings), and the spelling and encoding habits found in NB02 live at character level.
#   * Whole words also suffer from sparsity: each inflected form is a separate "word".
# * **Crossing word boundaries helps:** `char` beats `char_wb` by about +0.5 points; word junctions (a word ending followed by a particle) are informative.
# * **Adding words to characters now helps slightly** (+0.3 to +0.4 points over char 2–5) instead of hurting, mostly on **social media (+1.7 to +1.9 points)**. The difference is **not significant** (p = 0.22–0.26).
# * The words make **some different errors** from the characters (they help where characters are weakest). That suggests using them as a separate model in an ensemble, rather than mixing them into one feature matrix.
#
# ## ✅ Decision A: character 2–5-grams across word boundaries as the main representation
# * Adding words to the same model is not a significant gain, and it would make the matrix larger and the explanations mixed, so the main representation stays **char 2–5**.
# * The Sinhala-aware **word model is kept as a candidate ensemble member** and tested in NB05, step 5.
#
# The exact n-gram range and vocabulary size are tuned in step D.

# %% [markdown]
# ## Step B · Encoding and weighting
# How should "this n-gram appears in this text" become a number?
# * **raw counts:** how many times it appears
# * **binary:** 1 if present, 0 otherwise (ignores repetition)
# * **TF-IDF:** count × rarity across texts (common n-grams count less)
# * **sublinear TF-IDF:** (1 + log count) × rarity (dampens repetition; long texts no longer dominate)
#
# All rows are L2-normalised here so only the *weighting* changes (step C tests normalisation itself).

# %%
cv = dict(analyzer="char", ngram_range=(2, 5), min_df=2, max_features=150000)
B = {
    "raw counts": lambda: TfidfVectorizer(use_idf=False, sublinear_tf=False, **cv),
    "binary": lambda: TfidfVectorizer(use_idf=False, binary=True, **cv),
    "TF-IDF": lambda: TfidfVectorizer(sublinear_tf=False, **cv),
    "sublinear TF-IDF": lambda: TfidfVectorizer(sublinear_tf=True, **cv),
    "binary + IDF": lambda: TfidfVectorizer(binary=True, **cv),
}
resB, tabB = run(B, "sublinear TF-IDF", "B")
tabB.round(4)

# %%
plot(resB, "Step B: encoding / weighting (char 2-5)", "B_weighting")

# %% [markdown]
# **Observation (step B).**
# * **Raw counts are clearly worst** (−3.0 points, p < 0.001), especially in social media (69–70%). Frequent character sequences and longer texts dominate the numbers.
# * **The IDF ("rarity") weighting is worth about 1 point**: plain binary or plain TF without IDF lose 1.0–1.1 (p ≤ 0.02). N-grams that appear in almost every text carry little information and need down-weighting.
# * **Damping repetition matters:** sublinear TF (1 + log count) and binary presence are both better than raw TF. *Whether* an AI-style pattern occurs matters more than *how often*.
# * **Sublinear TF-IDF and binary + IDF are tied** (±0.1 points, p ≥ 0.69).
#
# ## ✅ Decision B: sublinear TF-IDF
# It ties for best with binary + IDF, which is not significantly different, and it is the standard choice. It keeps a little frequency information that the explanations can use.

# %% [markdown]
# ## Step C · Normalisation and standardisation
# For a **regularised linear model**, feature scale matters: the penalty shrinks all weights equally, so a feature measured on a larger scale is effectively penalised less. Options:
# * **L2 row-normalisation** (each text vector has length 1, so long and short texts are comparable). This is the current choice.
# * **L1 row-normalisation** (values sum to 1)
# * **no normalisation** (long texts get bigger vectors)
# * **no normalisation + MaxAbs scaling** (each *feature* scaled to [0, 1]; keeps sparsity)
# * **L2 + standardisation** (each feature divided by its standard deviation; `with_mean=False` to keep sparsity)
#
# Scalers are fitted **inside each training fold only** (part of the pipeline), so no information leaks from validation texts.

# %%
from sklearn.preprocessing import MaxAbsScaler, StandardScaler
tfv = lambda norm: TfidfVectorizer(sublinear_tf=True, norm=norm, **cv)
C = {
    "L2 row-norm": lambda: tfv("l2"),
    "L1 row-norm": lambda: tfv("l1"),
    "no normalisation": lambda: tfv(None),
    "no norm + MaxAbs scaling": lambda: make_pipeline(tfv(None), MaxAbsScaler()),
    "L2 + standardisation": lambda: make_pipeline(tfv("l2"), StandardScaler(with_mean=False)),
}
resC, tabC = run(C, "L2 row-norm", "C")
tabC.round(4)

# %%
plot(resC, "Step C: normalisation / standardisation", "C_scaling")

# %% [markdown]
# **Observation (step C).**
# * **L2 row-normalisation is best for both models.**
# * **L1 breaks the models**: logistic regression falls to 50% (it predicts one class for everything) and the SVM to 73.5%. With L1, each text's values sum to 1 over thousands of n-grams, so every value becomes tiny, and the fixed regularisation strength shrinks all weights to almost zero.
# * **No normalisation** is fine for logistic regression (−0.3, p = 0.48) but **hurts the SVM by 4 points** (p < 0.001): long texts get much larger vectors and dominate the margin.
# * **Per-feature scaling hurts** (MaxAbs −1.1 / −4.3; standardisation −1.2 / −2.8). Dividing by a rare n-gram's tiny standard deviation **inflates rare, noisy n-grams**, which is the opposite of what IDF + L2 achieve.
# * *Caveat:* scale interacts with the regularisation strength C, which is held fixed here. A re-tuned C might rescue some options; NB05 tunes C for the chosen representation.
#
# ## ✅ Decision C: L2 row-normalisation, no per-feature scaling
# It is best for both models, standard for TF-IDF text, and keeps the matrix sparse.

# %% [markdown]
# ## Step D1 · Character n-gram range
# Short n-grams (1–2 characters) capture letters and vowel signs; long ones (5–6) approach whole morphemes or short words. Ranges compared (sublinear TF-IDF, L2, up to 150,000 features):

# %%
cfg = dict(analyzer="char", sublinear_tf=True, min_df=2, max_features=150000)
D1 = {f"char {a}-{b}": (lambda a=a, b=b: TfidfVectorizer(ngram_range=(a, b), **cfg)) for a, b in [(1, 4), (2, 4), (2, 5), (2, 6), (3, 6), (1, 6)]}
resD1, tabD1 = run(D1, "char 2-5", "D1")
tabD1.round(4)

# %% [markdown]
# **Observation (step D1).** A **plateau**: every range from 1–4 to 1–6 scores within ±0.6 points of char 2–5 (86.0% / 86.4%), with no significant differences (all p ≥ 0.18). Ranges that start at 3 characters are the weakest (−0.4 to −0.6): the 1–2-character units (single letters, vowel signs, short particles) carry some of the spelling signal.
#
# ## ✅ Decision D1: keep character 2–5-grams
# They sit in the middle of the plateau, are never beaten significantly, and need fewer features than 1–6.

# %% [markdown]
# ## Step D2 · Vocabulary size
# * `max_features`: keep only the N most frequent n-grams (smaller = faster and less overfitting, but may drop useful rare patterns)
# * `min_df`: ignore n-grams that appear in fewer than k texts (removes one-off noise)

# %%
D2 = {}
for mf in [30000, 75000, 150000, 300000, None]:
    D2[f"max {mf or 'all'}, min_df 2"] = (lambda mf=mf: TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True, min_df=2, max_features=mf))
D2["max all, min_df 5"] = lambda: TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True, min_df=5)
resD2, tabD2 = run(D2, "max 150000, min_df 2", "D2")
full = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True, min_df=2).fit(dev.clean)
print(f"distinct char 2-5-grams with min_df 2: {len(full.vocabulary_):,}")
tabD2.round(4)

# %%
vs = tabD2.reset_index()
vs["model"] = vs.option.str.split(" · ").str[0]; vs["setting"] = vs.option.str.split(" · ").str[1]
fig, ax = plt.subplots(figsize=(10, 4))
sns.pointplot(data=vs, x="setting", y="accuracy", hue="model", ax=ax); plt.xticks(rotation=20); ax.set_title("Step D2: vocabulary size")
savefig("D2_vocabulary")

# %% [markdown]
# **Observation (step D2).**
# * There are **530,695 distinct character 2–5-grams** (appearing in ≥ 2 texts), but accuracy is **flat from 75,000 features upward** (all differences ≤ 0.15 points, p ≥ 0.42).
# * **30,000 is too few** (−0.4 LogReg / −0.6 SVM, significant for the SVM, p = 0.04).
# * Raising `min_df` to 5 changes nothing.
#
# ## ✅ Decision D2: keep the 75,000 most frequent char 2–5-grams (min_df 2)
# It is the smallest vocabulary with no measurable loss: half of 150k, so the model is faster and smaller for the app, and explanations are easier to read.

# %% [markdown]
# ## Step E · Do hand-crafted style features add anything? (and does scaling matter for them?)
# NB02 proved several style differences: sentence rhythm, non-standard spelling, vocabulary richness (MATTR) and length (`src/style.py`). Do they add information **beyond** the character n-grams?
#
# This is also a **direct test of standardisation**. The style features have very different units (a ratio near 0.01, a sentence length near 18, a count of sentences). Next to L2-normalised TF-IDF values, unscaled features would be over- or under-weighted by the regularisation. Here, unlike step C, **scaling should matter**, so we test both.
# * TF-IDF only (current)
# * TF-IDF + style features, **standardised** (StandardScaler, fitted on training folds only)
# * TF-IDF + style features, **unscaled**
# * style features only (standardised): how far do they get on their own?

# %%
from sklearn.preprocessing import StandardScaler as SS
from src.style import StyleFeatures
tfidf = lambda: TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True, min_df=2, max_features=75000)
E = {"TF-IDF only": tfidf,
     "TF-IDF + style (standardised)": lambda: make_union(tfidf(), make_pipeline(StyleFeatures(), SS())),
     "TF-IDF + style (unscaled)": lambda: make_union(tfidf(), StyleFeatures()),
     "style only (standardised)": lambda: make_pipeline(StyleFeatures(), SS())}
resE, tabE = run(E, "TF-IDF only", "E")
tabE.round(4)

# %% [markdown]
# **Observation (step E).**
# * **Style features add nothing on top of the character n-grams**: −0.2 to −0.7 points, not significant (p ≥ 0.11). The n-grams already contain the spelling, morphology and formality signals these features summarise.
# * **On their own, the style features reach 70.6%** (ROC-AUC 0.78), far above any single rule (best single rule AUC ≤ 0.59 in the feasibility study). So the NB02 hypotheses describe *real* differences; they are simply already captured by the n-grams.
# * **Scaling matters when mixing feature types.** Unscaled style features made the SVM worse and **unstable** (−1.4 points, fold SD 0.014 vs 0.005), while standardised ones barely changed it (−0.2). Mixing a ratio near 0.01 with a sentence length near 18 next to L2-normalised TF-IDF values distorts what the regularisation penalises. This is the textbook reason to standardise mixed numeric features, and here it is measured.
#
# ## ✅ Decision E: TF-IDF only for the model; style features kept for explanations
# They do not improve accuracy, but they are **easy for people to understand** ("very uniform sentence lengths", "textbook-perfect spelling"). The app shows them next to the model's verdict as supporting evidence.

# %% [markdown]
# ## Summary of Notebook 04: the final text representation
# | Step | Question | Evidence | Decision |
# |---|---|---|---|
# | A | units | with a Sinhala-aware tokeniser, char n-grams beat words by ~4 points (p < 0.001); adding words gives +0.3–0.4 (not significant); crossing word boundaries helps | **character n-grams across word boundaries**; word model kept as a candidate ensemble member |
# | B | weighting | raw counts −3 points; no IDF −1 point; sublinear TF-IDF ≈ binary + IDF | **sublinear TF-IDF** |
# | C | normalisation / scaling | L2 best; L1 collapses; no norm −4 (SVM); per-feature scaling inflates rare n-grams | **L2 row-normalisation, no per-feature scaling** |
# | D1 | n-gram range | plateau 1–4 … 1–6 (all p ≥ 0.18) | **2–5** |
# | D2 | vocabulary | flat from 75k; 30k −0.6 (p = 0.04) | **75,000 features, min_df 2** |
# | E | style features | add nothing (p ≥ 0.11); alone 70.6%; must be standardised when mixed | **not in model; kept for human-readable explanations** |
#
# **Representation:** `normalise (no artefacts, no joiners) → first 500 words → char 2–5-gram sublinear TF-IDF, L2, 75k features`. Development CV accuracy **86.1% (LogReg) / 86.4% (SVM)**, ROC-AUC 0.94. This is +1.6 points over the start of NB03 (84.8%), and every step was significance-tested.
#
# **Next → Notebook 05:** which *classifier* on this representation? Naive Bayes variants, NB-SVM, logistic regression, SVM, k-NN, lecture models (decision tree, Random Forest, XGBoost), and voting and stacking ensembles, with tuning, calibration, cross-generator and cross-domain generalisation, and statistical comparison.
