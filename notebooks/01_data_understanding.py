# %% [markdown]
# # 01 · Data Understanding: Human vs AI-Generated Sinhala Text
#
# ## The problem
# Large language models (GPT-4o, Gemini, DeepSeek) can now write fluent **Sinhala**. That creates real risks in Sri Lanka:
# * **Misinformation:** AI-written fake news or social-media posts in Sinhala, especially around elections.
# * **Academic integrity:** Sinhala-medium assignments and exams written by AI.
# * **Trust in news:** newsrooms and fact-checkers need to know whether a text was machine-written.
#
# Most AI-text detectors are built for English. **Goal:** build a detector for Sinhala that says whether a text is human-written or AI-generated, and **explains which words or patterns gave it away**.
#
# ## How this notebook works
# Step by step: each cell's output is **read and interpreted first**, and the next step is decided from what we see.

# %%
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from src.config import FIGURES_DIR, RAW_DIR
from src.download import load_raw

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 170, "display.max_columns", 30, "display.max_colwidth", 80)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"01_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

# %% [markdown]
# ## Step 1 · What is in the dataset?

# %%
df = load_raw()
print(df.shape)
df.head(3)

# %%
df.dtypes.to_frame("dtype").T

# %%
for col in ["label", "domain", "generator", "generation_mode", "split"]:
    print(f"--- {col}"); print(df[col].value_counts(dropna=False).to_string())

# %% [markdown]
# **Observation (step 1).**
# * **8,994 texts, perfectly balanced:** 4,497 human-written and 4,497 AI-generated. Accuracy is therefore a fair headline metric (unlike imbalanced problems), together with F1 and ROC-AUC.
# * **3 domains** (news, social media, Wikipedia; ~3,000 each) and **3 AI generators** (GPT-4o, Gemini 2.5 Pro, DeepSeek-V3; ~1,500 each).
# * **2 generation modes:** `mode_b` = the AI *paraphrased* a human text (3,297); `mode_a` = the AI wrote from a *title only* (1,200).
# * **Official split 70 / 15 / 15** (6,294 / 1,350 / 1,350).
# * ⚠️ `input_tokens`, `output_tokens` are **empty for every human text**, and `generator`, `prompt_id`, `generation_mode` say "human" for human texts. These columns **encode the answer**.
# * ⚠️ The first human news texts begin with a **reporter byline in brackets**, e.g. "(නයනජිව බන්ඩාර)". If AI texts never have bylines, a model could learn "brackets at the start = human", a **shortcut**.
#
# **Next step:** check missing values properly, duplicates, and whether the official split leaks information between train and test.

# %% [markdown]
# ## Step 2 · Missing values: real gaps, or structural?

# %%
miss = df.isna().groupby(df.label).mean().T.mul(100).round(1)
miss.columns = ["% missing in human texts", "% missing in AI texts"]
miss[miss.sum(axis=1) > 0]

# %%
txt = df.text.fillna("")
print("empty texts:", int((txt.str.strip() == "").sum()))
print("texts with < 5 words:", int((df.word_count < 5).sum()))
print("exact duplicate texts:", int(txt.duplicated(keep=False).sum()))
dup = df[txt.duplicated(keep=False)]
if len(dup):
    print(dup.groupby(["label", "split"]).size())

# %% [markdown]
# ## Step 3 · Does the official split leak information?
# Each AI text was made from a human source article/post (`source_id`). If the human original sits in **train** and its AI paraphrase in **test**, the model could recognise the shared content instead of the AI style. That would be **leakage**.

# %%
src_splits = df.groupby(["domain", "source_id"]).split.nunique()
print(f"(domain, source_id) groups: {len(src_splits):,} | groups found in more than one split: {(src_splits > 1).sum()}")
grp = df.groupby(["domain", "source_id"]).agg(texts=("text", "size"), humans=("label", lambda s: (s == 0).sum()), ais=("label", "sum"))
grp.value_counts(["texts", "humans", "ais"]).rename("groups").reset_index()

# %%
pd.crosstab([df.split, df.domain], df.generator)

# %% [markdown]
# **Observation (steps 2–3).**
# * **Missing values are structural, not gaps.** `input_tokens` / `output_tokens` are missing for **100% of human texts and 0% of AI texts**: they describe the AI generation call, which does not exist for a human text. **Imputing them would be meaningless, and using them would leak the label.**
# * **No empty texts, no texts under 5 words, no exact duplicates.** There is nothing to impute or deduplicate in the text itself.
# * **The split is leakage-free.** Every source (domain × source_id) holds **exactly one human text and its one AI counterpart**, and no source appears in more than one split. Generators are evenly spread over splits and domains.
#
# **Decisions.**
# 1. **Model inputs = the text only.** `generator`, `generation_mode`, `prompt_id`, `input_tokens`, `output_tokens` are excluded (label leakage); they are used only for *analysis* (e.g. "is GPT-4o harder to detect?").
# 2. **Keep the official test set locked** (1,350 texts) until the final evaluation.
# 3. **All our own cross-validation must be grouped by source**, so a human text and its AI twin always land in the same fold. A plain random K-fold would leak shared content between folds.
#
# **Next step:** text length, the first thing that might separate the classes, and whether there are length outliers.

# %% [markdown]
# ## Step 4 · Text length and outliers

# %%
df["n_chars"] = df.text.str.len()
df["n_words"] = df.text.str.split().str.len()
print("stored word_count matches our count for", f"{(df.word_count == df.n_words).mean():.1%}", "of texts")
df.groupby(["domain", "label"])[["n_words", "n_chars"]].describe(percentiles=[.5]).round(0)

# %%
fig, axes = plt.subplots(1, 3, figsize=(19, 4.5))
for ax, dom in zip(axes, ["news", "social_media", "wikipedia"]):
    d = df[df.domain == dom]
    sns.histplot(data=d, x=np.log10(d.n_words), hue=d.label.map({0: "human", 1: "AI"}), bins=40, stat="density", common_norm=False, ax=ax)
    ax.set_xlabel("log10(words)"); ax.set_title(f"{dom}: text length")
savefig("length_by_domain")

# %% [markdown]
# ### Hypothesis test: do AI texts differ in length from human texts?
# Length is skewed, so we use the **Mann–Whitney U** test per domain. Effect size: **AUC of length alone** (0.5 = no separation).
#
# We also compare **paired** texts: every AI text has a human twin on the same source, so the **Wilcoxon signed-rank** test on (AI length − human length) per pair is the most powerful comparison.

# %%
from sklearn.metrics import roc_auc_score
rows = []
for dom, d in df.groupby("domain"):
    u, p = stats.mannwhitneyu(d.n_words[d.label == 1], d.n_words[d.label == 0])
    a = roc_auc_score(d.label, d.n_words)
    pair = d.pivot_table(index="source_id", columns="label", values="n_words")
    w = stats.wilcoxon(pair[1], pair[0])
    rows.append({"domain": dom, "median words human": d.n_words[d.label == 0].median(), "median words AI": d.n_words[d.label == 1].median(),
                 "Mann–Whitney p": p, "AUC of length alone": max(a, 1 - a), "median paired diff (AI − human)": (pair[1] - pair[0]).median(), "Wilcoxon p": w.pvalue})
pd.DataFrame(rows).set_index("domain").round(4)

# %% [markdown]
# ### Outliers: unusually short or long texts
# We flag outliers with **Tukey fences on log(length)**, per domain and class: below Q1 − 1.5·IQR or above Q3 + 1.5·IQR. The question is **not** "delete them?" but "are they errors (broken scraping, truncated generations) or genuine texts?" To answer it, we read examples.

# %%
def tukey(s):
    l = np.log10(s); q1, q3 = l.quantile([.25, .75]); i = q3 - q1
    return (l < q1 - 1.5 * i) | (l > q3 + 1.5 * i)
df["length_outlier"] = df.groupby(["domain", "label"]).n_words.transform(tukey)
print(df.groupby(["domain", "label"]).length_outlier.agg(["sum", "mean"]).round(3))
ex = df[df.length_outlier].sort_values("n_words")
pd.concat([ex.head(4), ex.tail(3)])[["domain", "label", "generator", "n_words", "text"]].assign(text=lambda x: x.text.str[:120])

# %% [markdown]
# **Observation (step 4).**
# * The stored `word_count` matches our own count for 100% of texts, so the text column is consistent.
# * **AI texts are a bit shorter in news and Wikipedia** (paired median −12 and −42 words; Wilcoxon p ≈ 0). There is **no difference in social media** (p = 0.86).
# * Length is only a **weak** signal on its own: the AUC of length alone is 0.50–0.63, so length cannot solve the task.
# * **Outliers (2–5% per domain and class) are genuine texts, not errors.** The long ones are full human Wikipedia articles (up to 12,120 words) and long posts; the short ones are real short texts. AI texts never exceed ~2,200 words, so "extremely long" leans human.
#
# **Decisions.**
# * **Keep the outliers.** They are real data in both classes, and deleting them would bias the model towards medium-length texts.
# * **Test truncation of long texts in NB03** (e.g. to the first 300 words). It may remove the "very long = human" cue, and it matches how the app will be used (people paste excerpts).
#
# **Next step:** surface patterns that could act as **shortcuts**: bylines, brackets, links, emojis, Latin letters, digits, line breaks, and Sinhala-specific Unicode details.

# %% [markdown]
# ## Step 5 · Surface patterns: real style differences or shortcuts?
# For each pattern we measure, per text, whether it occurs and how often. Then we test **human vs AI** with **χ² (presence)** and **Mann–Whitney (rate)**, Holm-corrected, and report the **AUC of the pattern alone**.
#
# A pattern with a very high AUC that a writer could trivially add or remove (e.g. a byline) is a **shortcut risk**: a detector relying on it would be easy to fool and would not generalise.

# %%
import re, unicodedata
from statsmodels.stats.multitest import multipletests
ZWJ, ZWNJ = "‍", "‌"
PATTERNS = {
    "starts with (byline)": lambda t: bool(re.match(r"^\s*\(", t)),
    "has brackets ( )": lambda t: "(" in t,
    "has URL": lambda t: bool(re.search(r"https?://|www\.", t)),
    "has hashtag #": lambda t: "#" in t,
    "has @mention": lambda t: bool(re.search(r"@\w", t)),
    "has emoji": lambda t: bool(re.search("[\U0001F300-\U0001FAFF☀-➿]", t)),
    "has line break": lambda t: "\n" in t,
    "has '***' or '**'": lambda t: "**" in t,
    "has curly quotes “ ”": lambda t: bool(re.search("[“”‘’]", t)),
    "has dash – —": lambda t: bool(re.search("[–—]", t)),
    "has ellipsis …/...": lambda t: "…" in t or "..." in t,
    "has zero-width joiner": lambda t: ZWJ in t,
    "has zero-width non-joiner": lambda t: ZWNJ in t,
    "not Unicode NFC-normalised": lambda t: not unicodedata.is_normalized("NFC", t),
}
RATES = {
    "Latin letters / char": lambda t: len(re.findall(r"[A-Za-z]", t)) / max(len(t), 1),
    "digits / char": lambda t: len(re.findall(r"\d", t)) / max(len(t), 1),
    "punctuation / char": lambda t: sum(unicodedata.category(c)[0] in "PS" for c in t) / max(len(t), 1),  # Unicode P*/S* only: Sinhala vowel signs (category M) are not punctuation
    "Sinhala letters / char": lambda t: len(re.findall(r"[඀-෿]", t)) / max(len(t), 1),
    "zero-width joiners / char": lambda t: t.count(ZWJ) / max(len(t), 1),
    "line breaks / word": lambda t: t.count("\n") / max(len(t.split()), 1),
    "avg word length": lambda t: np.mean([len(w) for w in t.split()]),
    "type-token ratio": lambda t: len(set(t.split())) / max(len(t.split()), 1),
}
P = pd.DataFrame({k: df.text.map(f) for k, f in PATTERNS.items()}).astype(int)
Rr = pd.DataFrame({k: df.text.map(f) for k, f in RATES.items()})
rows = []
for c in P:
    ct = pd.crosstab(P[c], df.label)
    p = stats.chi2_contingency(ct)[1] if ct.shape == (2, 2) else 1.0
    a = roc_auc_score(df.label, P[c])
    rows.append({"pattern": c, "% of human texts": 100 * P[c][df.label == 0].mean(), "% of AI texts": 100 * P[c][df.label == 1].mean(), "test": "χ²", "p": p, "AUC alone": max(a, 1 - a)})
for c in Rr:
    a = roc_auc_score(df.label, Rr[c])
    rows.append({"pattern": c, "% of human texts": Rr[c][df.label == 0].median(), "% of AI texts": Rr[c][df.label == 1].median(), "test": "Mann–Whitney (medians shown)",
                 "p": stats.mannwhitneyu(Rr[c][df.label == 0], Rr[c][df.label == 1]).pvalue, "AUC alone": max(a, 1 - a)})
surf = pd.DataFrame(rows); surf["p (Holm)"] = multipletests(surf.p, method="holm")[1]
surf.sort_values("AUC alone", ascending=False).set_index("pattern").round(4)

# %% [markdown]
# **Observation (step 5).**
# * **No single surface pattern separates the classes well.** The best alone reaches AUC 0.62 (brackets). This confirms the feasibility study: *no simple rule solves the task*.
# * Several **"human artefacts"** are very lopsided but rare:
#   * byline at the start: 5.0% of human texts vs 0.4% of AI texts
#   * URL: 5.1% vs 0.4%
#   * hashtags: 2.6% vs 0.2%
#   * emojis and "**": almost only in human texts
#
#   These are traces of real-world posting and scraping, not of *writing style*. When present they almost guarantee "human", which makes them **shortcut risks**.
# * **Sinhala-specific finding: the zero-width joiner (ZWJ)**, the invisible character that forms conjunct letters such as ශ්‍රී, appears in **87% of AI texts but only 66% of human texts**. Many Sinhala keyboards and input methods do not insert it, while AI models write the "textbook" Unicode form. It is a real difference, but **trivially fakeable** (anyone can strip it).
# * Humans also use more brackets, curly quotes, dashes and digits; AI uses a slightly richer vocabulary per text (type-token ratio 0.84 vs 0.80).
# * All texts are already in Unicode NFC form, so no Unicode re-normalisation is needed.
#
# **Decision:** NB03 tests **normalisation levels** (raw → strip artefacts → also remove invisible joiners → also unify punctuation). It measures how much accuracy depends on these fakeable cues. A trustworthy detector should rely on **language style**.
#
# **Next step:** how close are AI paraphrases to their human originals? This tells us which cases will be hardest.

# %% [markdown]
# ## Step 6 · How similar is each AI text to its human twin?
# For every human/AI pair we compute the **word overlap** (Jaccard similarity of word sets) and the **character 4-gram overlap**. Paraphrases (`mode_b`) should be much closer to the original than texts written from a title (`mode_a`). The closer the AI text is to the human one, the harder detection should be.

# %%
def jacc(a, b):
    a, b = set(a), set(b); return len(a & b) / max(len(a | b), 1)
def grams(t, n=4):
    t = re.sub(r"\s+", " ", t); return {t[i:i + n] for i in range(len(t) - n + 1)}
H = df[df.label == 0].set_index(["domain", "source_id"]).text
A = df[df.label == 1].set_index(["domain", "source_id"])
pairs = A[["generator", "generation_mode", "split"]].copy()
pairs["word_jaccard"] = [jacc(H.loc[i].split(), A.text.loc[i].split()) for i in A.index]
pairs["char4_jaccard"] = [jacc(grams(H.loc[i]), grams(A.text.loc[i])) for i in A.index]
print(pairs.groupby(["generation_mode"])[["word_jaccard", "char4_jaccard"]].describe(percentiles=[.5]).round(3))
print(pd.crosstab(pairs.index.get_level_values("domain"), pairs.generation_mode))

# %%
fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
sns.boxplot(data=pairs.reset_index(), x="domain", y="word_jaccard", hue="generation_mode", ax=ax[0]); ax[0].set_title("Word overlap with the human twin")
sns.boxplot(data=pairs.reset_index(), x="generator", y="word_jaccard", hue="generation_mode", ax=ax[1]); ax[1].set_title("…by generator")
savefig("pair_similarity")
k = stats.kruskal(*[g.word_jaccard for _, g in pairs[pairs.generation_mode == "mode_b"].groupby("generator")])
print(f"paraphrases only: does overlap differ between generators? Kruskal–Wallis p = {k.pvalue:.2e}")

# %% [markdown]
# ### Near-copies: AI "paraphrases" that barely changed the human text
# Some paraphrase pairs reach a word overlap of 1.0, i.e. the same words. Such an AI text is practically the human text, so **no detector could tell them apart**. How many are there, and which generator made them?

# %%
print(pairs.groupby("generator").word_jaccard.median().round(3).rename("median word overlap (all modes)"))
for cut in [0.6, 0.8, 0.9]:
    nc = pairs[pairs.word_jaccard >= cut]
    print(f"pairs with word overlap ≥ {cut}: {len(nc)} ({len(nc) / len(pairs):.1%}) | by generator: {nc.generator.value_counts().to_dict()} | by split: {nc.split.value_counts().to_dict()}")
top = pairs.sort_values("word_jaccard", ascending=False).head(3).index
for i in top:
    print("\nHUMAN:", H.loc[i][:160].replace("\n", " ")); print("AI   :", A.text.loc[i][:160].replace("\n", " "), f"  [{A.generator.loc[i]}, overlap {pairs.word_jaccard.loc[i]:.2f}]")

# %% [markdown]
# **Observation (step 6).**
# * **Paraphrases (`mode_b`) stay close to the original:** median word overlap 0.32 (char-4-gram 0.39). **Texts written from a title (`mode_a`) share almost nothing** with the human twin (word overlap 0.07). So mode_a texts differ in *content* as well as style, and paraphrases differ mainly in *style*. Paraphrases should be the harder case.
# * Social media contains **only paraphrases** (1,500); news and Wikipedia contain both modes.
# * Generators paraphrase differently (Kruskal–Wallis p ≈ 10⁻⁵⁷): **DeepSeek-V3 stays closest** to the original (median 0.30), GPT-4o changes the most (0.23).
# * ⚠️ **Near-copies:** 97 AI texts (2.2%) share ≥ 80% of their words with the human original, and **all of them come from DeepSeek-V3**. In 46 cases (≥ 90%) the "paraphrase" is practically a **copy** of the human text (examples above). These are *labelled* AI but *written* by a human, which is effectively **label noise**. 14 of them are in the test set.
#
# **Decisions.**
# * NB03 tests whether **dropping near-copies from training** helps the model learn real AI style (training folds only; validation and test untouched).
# * The final evaluation reports accuracy on near-copies **separately**, since no detector can be expected to catch a copied human text.

# %% [markdown]
# ## Summary of Notebook 01
# | # | Finding | Evidence | Decision |
# |---|---|---|---|
# | 1 | 8,994 texts, balanced 50/50, 3 domains × 3 generators × 2 modes | counts | accuracy, F1 and ROC-AUC are all fair metrics |
# | 2 | `input_tokens`, `output_tokens`, `generator`, `prompt_id`, `generation_mode` encode the label | 100% vs 0% missing | **text-only inputs**; metadata used only for analysis |
# | 3 | no empty texts or duplicates | checks | nothing to impute or deduplicate |
# | 4 | official split is leakage-free (pairs never cross splits) | group check | keep it; test locked; **our CV grouped by source** |
# | 5 | length is a weak signal (AUC ≤ 0.63); outliers are genuine long human texts | Mann–Whitney, Wilcoxon, Tukey + reading | keep outliers; **test truncation** in NB03 |
# | 6 | no single surface pattern > AUC 0.62; but rare *human artefacts* (bylines, URLs, hashtags, emojis) and the **ZWJ** difference are fakeable cues | χ² / Mann–Whitney, Holm | **test normalisation levels** in NB03 |
# | 7 | paraphrases are close to the original; DeepSeek sometimes copies (97 pairs ≥ 0.8 overlap) | Jaccard, Kruskal–Wallis | **test dropping near-copies** in training; report them separately |
#
# **Next → Notebook 02 (EDA on training texts only):** *which* words and character patterns differ between human and AI Sinhala, and are those differences significant?
