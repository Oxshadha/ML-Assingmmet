# %% [markdown]
# # 02 · Exploratory Analysis: How Does AI-Written Sinhala Differ from Human Sinhala?
#
# **Training texts only.** The official validation and test splits are not looked at here, so nothing we learn in EDA can leak into the final evaluation.
#
# We go step by step, each step decided from the previous output:
# 1. Which **words** does AI over- or under-use? (weighted log-odds with an informative Dirichlet prior, which gives a z-score per word)
# 2. Are those differences **consistent across domains**, or domain-specific?
# 3. **Sentence rhythm:** is AI writing more uniform? (paired tests on human/AI twins)
# 4. Lexical diversity and punctuation habits, controlling for length
# 5. Which **character patterns** (sub-word) differ, which matters for a language with rich morphology like Sinhala?

# %%
import sys, re, warnings
from pathlib import Path
from collections import Counter
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.config import FIGURES_DIR
from src.download import load_raw

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 170, "display.max_columns", 30, "display.max_colwidth", 60)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"02_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

df = load_raw()
tr = df[df.split == "train"].copy()
print(f"training texts: {len(tr):,} ({tr.label.mean():.1%} AI)")

# %% [markdown]
# ## Step 1 · Which words mark AI vs human Sinhala?
# **Method.** For each word w: log-odds of w in AI texts minus log-odds in human texts, smoothed by its frequency in all texts (the prior) and divided by its standard error. The result is a **z-score**: |z| > 1.96 means p < 0.05 for that word; we also apply a Bonferroni cut for the thousands of words tested. Words are whitespace tokens with punctuation stripped.

# %%
def tokens(t):
    return re.findall(r"[඀-෿‍]+|[A-Za-z]+|\d+", t)
cnt_ai = Counter(w for t in tr.text[tr.label == 1] for w in tokens(t))
cnt_hu = Counter(w for t in tr.text[tr.label == 0] for w in tokens(t))
vocab = [w for w in set(cnt_ai) | set(cnt_hu) if cnt_ai[w] + cnt_hu[w] >= 20]
prior = {w: cnt_ai[w] + cnt_hu[w] for w in vocab}
n_ai, n_hu, a0 = sum(cnt_ai.values()), sum(cnt_hu.values()), sum(prior.values())
rows = []
for w in vocab:
    y_i, y_j, a_w = cnt_ai[w], cnt_hu[w], prior[w]
    d = np.log((y_i + a_w) / (n_ai + a0 - y_i - a_w)) - np.log((y_j + a_w) / (n_hu + a0 - y_j - a_w))
    var = 1 / (y_i + a_w) + 1 / (y_j + a_w)
    rows.append({"word": w, "AI count": y_i, "human count": y_j, "z": d / np.sqrt(var)})
lo = pd.DataFrame(rows).sort_values("z")
bonf = stats.norm.ppf(1 - 0.025 / len(lo))
print(f"words tested: {len(lo):,} | Bonferroni |z| cut: {bonf:.2f} | significant: {(lo.z.abs() > bonf).sum():,} "
      f"({(lo.z > bonf).sum()} AI-marker, {(lo.z < -bonf).sum()} human-marker)")
pd.concat([lo.tail(15).iloc[::-1].assign(side="AI uses more"), lo.head(15).assign(side="human uses more")]).set_index(["side", "word"]).round(2)

# %% [markdown]
# **Observation (step 1).** 111 words differ significantly after Bonferroni correction (84 more used by AI, 27 more by humans). Two clear patterns:
# * **AI writes "textbook" formal Sinhala.** It over-uses formal connectives and copulas: සහ ("and"), මෙම ("this", formal), ඇත / වේ (formal "is"), ලෙස ("as"), පිළිබඳව ("regarding"), සමඟ ("with"), and **විවිධ ("various")**, a typical filler of AI writing (like "various/diverse" in English AI text).
# * **Humans write the way people actually type.** Their marker words are mostly **non-standard or informal spellings**:
#   * සදහා instead of සඳහා (the nasal ඳ dropped)
#   * කල / තුල instead of කළ / තුළ (the ල/ළ confusion)
#   * වු / ලදි instead of වූ / ලදී (short instead of long vowel)
#   * informal මේ / ඒ ("this / that") instead of formal මෙම
# * ⚠️ A few human markers are **topic or scraping artefacts** from long Wikipedia articles: a run-together table header (අපේක්ෂකයාපක්ෂයසංකේතයඡන්ද, "candidate-party-symbol-votes"), plus words from an article on Judaism and from election tables. These are content, not style; long single articles dominate the counts. This supports the **truncation experiment** (NB03) and **grouped CV**.
#
# **Next step:** turn the spelling observation into a formal **hypothesis test**, and check whether word differences are **consistent across the three domains**.

# %% [markdown]
# ## Step 2a · Hypothesis: humans use non-standard spellings more than AI
# For five well-known spelling pairs (standard → common non-standard), we count, per text, how often the **non-standard** form is used out of all uses of the pair. **H0:** the non-standard share is the same for human and AI texts. We use a **paired Wilcoxon test** on human/AI twins (same source), per domain.

# %%
PAIRS = {"සඳහා": "සදහා", "කළ": "කල", "තුළ": "තුල", "වූ": "වු", "ලදී": "ලදි"}
def nonstd_share(t):
    tk = Counter(tokens(t)); std = sum(tk[s] for s in PAIRS); non = sum(tk[n] for n in PAIRS.values())
    return np.nan if std + non == 0 else non / (std + non)
tr["nonstd_share"] = tr.text.map(nonstd_share)
rows = []
for dom, d in tr.groupby("domain"):
    pv = d.pivot_table(index="source_id", columns="label", values="nonstd_share").dropna()
    w = stats.wilcoxon(pv[0], pv[1]) if len(pv) > 10 else None
    rows.append({"domain": dom, "texts using the pairs (human)": int(d[d.label == 0].nonstd_share.notna().sum()),
                 "mean non-standard share, human": d[d.label == 0].nonstd_share.mean(), "mean non-standard share, AI": d[d.label == 1].nonstd_share.mean(),
                 "pairs compared": len(pv), "Wilcoxon p": w.pvalue if w else np.nan})
pd.DataFrame(rows).set_index("domain").round(4)

# %%
per_word = []
for s, n in PAIRS.items():
    for lab, name in [(0, "human"), (1, "AI")]:
        c = Counter(w for t in tr.text[tr.label == lab] for w in tokens(t))
        per_word.append({"pair": f"{s} / {n}", "writer": name, "non-standard %": 100 * c[n] / max(c[s] + c[n], 1)})
pw = pd.DataFrame(per_word)
fig, ax = plt.subplots(figsize=(9, 4)); sns.barplot(data=pw, x="pair", y="non-standard %", hue="writer", ax=ax)
ax.set_title("How often each spelling pair is written the non-standard way"); savefig("spelling_variants")
pw.pivot(index="pair", columns="writer", values="non-standard %").round(1)

# %% [markdown]
# ## Step 2b · Are the word differences the same in every domain?
# We recompute the word z-scores **separately per domain** and correlate them (Spearman). High correlation means the AI "signature" is general; low correlation means each domain has its own markers, and a detector may not transfer between domains (as the feasibility test suggested for social media).

# %%
def logodds(sub):
    ca = Counter(w for t in sub.text[sub.label == 1] for w in tokens(t)); ch = Counter(w for t in sub.text[sub.label == 0] for w in tokens(t))
    na, nh = sum(ca.values()), sum(ch.values()); out = {}
    for w in vocab:
        a_w = prior[w]; d_ = np.log((ca[w] + a_w) / (na + a0 - ca[w] - a_w)) - np.log((ch[w] + a_w) / (nh + a0 - ch[w] - a_w))
        out[w] = d_ / np.sqrt(1 / (ca[w] + a_w) + 1 / (ch[w] + a_w))
    return pd.Series(out)
Z = pd.DataFrame({dom: logodds(d) for dom, d in tr.groupby("domain")})
print("Spearman correlation of word z-scores between domains:"); print(Z.corr(method="spearman").round(3))
top_ai = lo.tail(30).word
print("\nshare of the 30 strongest overall AI-markers that also lean AI (z > 0) in each domain:")
print((Z.loc[top_ai] > 0).mean().round(2))

# %% [markdown]
# **Observation (step 2).**
# * **The spelling hypothesis is strongly confirmed in every domain** (paired Wilcoxon p ≈ 0). Per text, the share of non-standard spellings is **9% / 35% / 27%** for humans (news / social media / Wikipedia) against only **2% / 3% / 4%** for AI. Per spelling pair, humans write the non-standard form 13–34% of the time and AI only 1–7%; the AI cases are probably paraphrases that copied the original's spelling. **AI writes near-perfect textbook Sinhala; people do not.**
# * **The word differences are only partly shared across domains.** Over the whole vocabulary, the z-scores correlate weakly between domains (ρ ≈ 0.11–0.14), so most word preferences are domain-specific. But the **30 strongest AI markers lean AI in every domain** (100% in news and Wikipedia, 83% in social media).
# * There is therefore a **small, general "AI signature"** (formal connectives, correct spelling) plus a lot of domain-specific vocabulary. This explains why the feasibility test transferred worse to an unseen domain.
#
# **Decision:** train on all domains together, and measure cross-domain transfer explicitly (leave-one-domain-out) in NB05–06.
#
# **Next step:** sentence rhythm. Are AI sentences more uniform than human ones?

# %% [markdown]
# ## Step 3 · Sentence rhythm ("burstiness")
# Studies of English AI text find that AI writes **more uniform sentence lengths**, while humans mix short and long sentences. We test whether this holds in Sinhala.
# * Sentences are split on `.`, `?`, `!` and line breaks; only texts with at least 3 sentences are used.
# * **Burstiness** = coefficient of variation of sentence length (sd ÷ mean); higher means more varied.
# * **Paired Wilcoxon test** on human/AI twins per domain. **H0:** same burstiness.

# %%
def sentences(t):
    return [s for s in re.split(r"[.?!\n]+", t) if len(s.split()) >= 1]
def rhythm(t):
    L = np.array([len(s.split()) for s in sentences(t)])
    if len(L) < 3: return pd.Series({"n_sent": len(L), "mean_sent_len": np.nan, "burstiness": np.nan})
    return pd.Series({"n_sent": len(L), "mean_sent_len": L.mean(), "burstiness": L.std() / L.mean()})
tr = tr.join(tr.text.apply(rhythm))
rows = []
for dom, d in tr.groupby("domain"):
    for col in ["mean_sent_len", "burstiness"]:
        pv = d.pivot_table(index="source_id", columns="label", values=col).reindex(columns=[0, 1]).dropna()
        if len(pv) < 20:   # too few texts with >= 3 sentences on both sides (short social-media posts)
            rows.append({"domain": dom, "measure": col, "pairs": len(pv), "Wilcoxon p": np.nan}); continue
        w = stats.wilcoxon(pv[0], pv[1])
        rows.append({"domain": dom, "measure": col, "human median": pv[0].median(), "AI median": pv[1].median(), "pairs": len(pv), "Wilcoxon p": w.pvalue,
                     "share of pairs where AI is lower": (pv[1] < pv[0]).mean()})
rh = pd.DataFrame(rows); ok = rh["Wilcoxon p"].notna()
rh.loc[ok, "p (Holm)"] = multipletests(rh.loc[ok, "Wilcoxon p"], method="holm")[1]
print("texts with >= 3 sentences:", tr.groupby(["domain", "label"]).burstiness.count().unstack().to_dict())
rh.set_index(["domain", "measure"]).round(4)

# %%
fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
sns.boxplot(data=tr, x="domain", y="mean_sent_len", hue=tr.label.map({0: "human", 1: "AI"}), showfliers=False, ax=ax[0]); ax[0].set_title("Average sentence length (words)")
sns.boxplot(data=tr, x="domain", y="burstiness", hue=tr.label.map({0: "human", 1: "AI"}), showfliers=False, ax=ax[1]); ax[1].set_title("Burstiness (variation of sentence length)")
savefig("sentence_rhythm")

# %% [markdown]
# **Check:** why does no social-media text have 3 or more sentences? The dataset card says AI social-media posts were "fluently punctuated" while human posts were not, and that the authors fixed this as a cleaning step. We verify what the released social-media texts contain.

# %%
sm = tr[tr.domain == "social_media"]
chk = pd.DataFrame({"texts": sm.groupby("label").size(),
                    "% with any . ? !": sm.groupby("label").text.apply(lambda s: 100 * s.str.contains(r"[.?!]").mean()),
                    "% with a comma": sm.groupby("label").text.apply(lambda s: 100 * s.str.contains(",").mean()),
                    "% with a line break": sm.groupby("label").text.apply(lambda s: 100 * s.str.contains("\n").mean())}).rename(index={0: "human", 1: "AI"})
chk.round(1)

# %% [markdown]
# **Observation (step 3).**
# * **AI writes far more uniform sentences**, which confirms the English "burstiness" finding for Sinhala:
#   * news: burstiness 0.29 (AI) vs 0.41 (human); the AI twin is more uniform in **71%** of pairs
#   * Wikipedia: 0.36 vs 0.66; the AI twin is more uniform in **92%** of pairs
#
#   Both p ≈ 0 after Holm correction. In Wikipedia, AI sentences are also longer (15.8 vs 12.7 words).
# * **Social media cannot be measured**: it contains **no punctuation or line breaks at all, in either class**. The dataset card explains that the authors **deliberately removed all punctuation from social-media texts in both classes**, because human posts were almost never punctuated (0.5%) while AI posts were (97%). That would have been a trivial shortcut. Social-media detection therefore has to rely on **words alone**, which explains why it is the hardest domain.
#
# **Decision:** sentence-rhythm and punctuation cues help in news and Wikipedia but do not exist in social media. NB03 tests a **"remove all punctuation everywhere"** normalisation. A real user may paste a *punctuated* social-media post the model never saw in training, so a punctuation-free model may be more **consistent across domains**, at the cost of losing this signal in news and Wikipedia. That is a trade-off to measure.
#
# **Next step:** vocabulary richness controlled for length, and sub-word (character) patterns.

# %% [markdown]
# ## Step 4 · Vocabulary richness (length-controlled) and character patterns
# A plain type-token ratio falls as texts get longer, so we use **MATTR** (moving-average type-token ratio over 50-word windows), which is length-independent. Paired Wilcoxon per domain.

# %%
def mattr(t, w=50):
    tk = tokens(t)
    if len(tk) < w: return len(set(tk)) / max(len(tk), 1)
    return np.mean([len(set(tk[i:i + w])) / w for i in range(0, len(tk) - w + 1, 5)])
tr["mattr"] = tr.text.map(mattr)
rows = []
for dom, d in tr.groupby("domain"):
    pv = d.pivot_table(index="source_id", columns="label", values="mattr").reindex(columns=[0, 1]).dropna()
    rows.append({"domain": dom, "MATTR human": pv[0].median(), "MATTR AI": pv[1].median(), "pairs": len(pv),
                 "AI richer in % of pairs": 100 * (pv[1] > pv[0]).mean(), "Wilcoxon p": stats.wilcoxon(pv[0], pv[1]).pvalue})
pd.DataFrame(rows).set_index("domain").round(4)

# %% [markdown]
# **Character n-grams.** Sinhala words carry grammar in their endings (case, tense, politeness), so whole-word counts miss a lot. We repeat the weighted log-odds test on **character 3-grams inside words**, to see which word *parts* mark AI vs human writing.

# %%
def char_grams(t, n=3):
    return [w[i:i + n] for w in tokens(t) for i in range(len(w) - n + 1)]
ca = Counter(g for t in tr.text[tr.label == 1] for g in char_grams(t)); ch = Counter(g for t in tr.text[tr.label == 0] for g in char_grams(t))
gv = [g for g in set(ca) | set(ch) if ca[g] + ch[g] >= 50]; pr = {g: ca[g] + ch[g] for g in gv}
na, nh, ga0 = sum(ca.values()), sum(ch.values()), sum(pr.values())
cz = pd.DataFrame([{"char 3-gram": g, "AI": ca[g], "human": ch[g],
                    "z": (np.log((ca[g] + pr[g]) / (na + ga0 - ca[g] - pr[g])) - np.log((ch[g] + pr[g]) / (nh + ga0 - ch[g] - pr[g]))) / np.sqrt(1 / (ca[g] + pr[g]) + 1 / (ch[g] + pr[g]))} for g in gv]).sort_values("z")
cbonf = stats.norm.ppf(1 - 0.025 / len(cz))
print(f"char 3-grams tested: {len(cz):,} | significant after Bonferroni: {(cz.z.abs() > cbonf).sum():,} (word level: {(lo.z.abs() > bonf).sum()} of {len(lo):,})")
pd.concat([cz.tail(10).iloc[::-1].assign(side="AI"), cz.head(10).assign(side="human")]).set_index(["side", "char 3-gram"]).round(2)

# %% [markdown]
# **Observation (step 4).**
# * **AI uses a slightly richer vocabulary** at equal length (MATTR): it is richer in 65% of news pairs and 60% of Wikipedia pairs. In social media it is a toss-up (47%). All differences are significant (Wilcoxon p ≈ 0).
# * **Character patterns carry more signal than whole words:** 197 significant character 3-grams vs 111 significant words.
# * The strongest *human* character markers reveal **how people's keyboards encode Sinhala conjunct letters.** People often type the conjunct "ප්‍ර" as **ප්ර** (no invisible joiner) or **ප‍්‍ර** (an older encoding order), while AI always writes the standard Unicode sequence (්‍ර is an AI marker). Also present: the spelling variants (සදහ, තුල) and colloquial verb endings (-න්න).
# * *AI* character markers: formal word parts such as මෙම, පිළි**බඳව**, -**ේදී** ("at the time of"), සමඟ.
#
# **Decisions.**
# * **Character n-grams belong in the feature set.** They capture spelling, morphology and encoding habits that whole words miss (tested formally in NB04).
# * The **encoding signal** is a genuine trait of human typing, but it is **fakeable**. NB03's "remove invisible joiners" normalisation measures how much the detector depends on it.

# %% [markdown]
# ## Summary of Notebook 02: how AI Sinhala differs from human Sinhala
# | # | Hypothesis / question | Test | Result |
# |---|---|---|---|
# | 1 | Do some words mark AI vs human? | weighted log-odds z, Bonferroni | **111 words**: AI = formal connectives (සහ, මෙම, ඇත, වේ, විවිධ); human = informal / non-standard forms |
# | 2 | Humans use non-standard spelling more | paired Wilcoxon per domain | **confirmed** (human 9–35% vs AI 2–4% per text; p ≈ 0) |
# | 3 | Are word markers shared across domains? | Spearman of z-scores | weakly (ρ ≈ 0.12), but the top-30 AI markers hold in every domain |
# | 4 | AI sentences are more uniform | paired Wilcoxon (burstiness) | **confirmed**: AI more uniform in 71% (news) / 92% (Wikipedia) of pairs; untestable in social media (no punctuation by design) |
# | 5 | AI vocabulary is richer at equal length | paired Wilcoxon (MATTR) | yes in news and Wikipedia; mixed in social media |
# | 6 | Do sub-word patterns add signal? | char 3-gram log-odds | **197 significant 3-grams**, including spelling and **keyboard-encoding habits** |
#
# **What this means for modelling:**
# * Signal lives in **formal word choice, spelling correctness, encoding habits, sentence rhythm and morphology**. A model needs **word and character n-grams**.
# * Some signals are fakeable (joiners, artefacts) or absent in some domains (punctuation), and NB03 measures their weight.
# * Long human Wikipedia articles bring topic artefacts, so truncation is tested.
#
# **Next → Notebook 03:** preprocessing experiments (normalisation levels, punctuation, truncation, near-copy filtering), each decided by grouped cross-validation and corrected significance tests.
