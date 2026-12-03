# %% [markdown]
# # 07 · Explainable AI: why does the detector decide what it decides?
#
# A detector that accuses a writer of using AI must be able to say **why**. This notebook explains the final model (soft vote of char NB-SVM + word NB-SVM + tuned LightGBM, fixed in NB05 and evaluated in NB06) at two levels:
#
# | Level | Question | Method |
# |---|---|---|
# | **Global** | Which patterns push the model towards "AI" or "human" overall? | exact NB-SVM weights (char and word); TreeSHAP for LightGBM |
# | **Local** | Why was *this* text flagged? | exact per-n-gram / per-word contributions, shown on the text itself |
# | **Faithfulness** | Do the explanations describe what the model really uses? | deletion test against random deletion; agreement between members and with LIME |
# | **Link to EDA** | Does the model use the human-vs-AI differences found in NB02? | weights of NB02's marker words, spelling pairs, encoding and punctuation groups |
#
# ### Why NB-SVM explanations are exact
# Each NB-SVM member is a logistic regression on binary n-gram presence $x_j \in \{0,1\}$ scaled by the Naive-Bayes ratio $r_j$:
#
# $$\text{logit } P(\text{AI}) = b + \sum_j x_j \, r_j \, w_j .$$
#
# So the contribution of n-gram $j$ to a text's score is exactly $r_j w_j$ if it occurs and 0 otherwise. No approximation is needed, unlike LIME or SHAP on a black box. For the tree model we use **TreeSHAP**, which is also exact for tree ensembles.
#
# All explanations use the **final model trained on the development data** (saved in NB06). Examples come from the test set, which is fine: we are describing the model, not choosing it.

# %%
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")

import joblib, html
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from IPython.display import HTML, display

from src.config import FIGURES_DIR, REPORTS_DIR, NORMALISATION, MAX_WORDS
from src.download import load_raw
from src.text import normalise, truncate
from src.models import calibrate

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["font.family"] = ["DejaVu Sans", "Sinhala MN"]   # Sinhala glyphs in figures
pd.set_option("display.width", 190, "display.max_columns", 30, "display.max_colwidth", 60)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"07_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

df = load_raw()
df["clean"] = df.text.map(lambda t: truncate(normalise(t, NORMALISATION), MAX_WORDS))
dev, test = df[df.split != "test"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)
CACHE = REPORTS_DIR / "cache"
final = joblib.load(CACHE / "06_final_model.joblib")
probs = pd.read_csv(CACHE / "06_test_probs.csv")
M = final.named_estimators_
p_now = final.predict_proba(test.clean)[:, 1]
print("members:", list(M))
print(f"largest difference from the NB06 test probabilities: {np.abs(p_now - probs['final ensemble']).max():.1e}")

# %% [markdown]
# **Check.** The saved model reproduces the NB06 test probabilities, so we are explaining exactly the model that was evaluated.
#
# ## Step 1 · Global explanation of the two NB-SVM members
# For every n-gram the **weight** $r_j w_j$ is its exact contribution to the log-odds of "AI" when it occurs. A weight of +0.5 multiplies the odds of "AI" by $e^{0.5} = 1.65$.
#
# A large weight on a rare n-gram matters little overall, so we also report **how often it fires** in the development texts. The **total impact** is weight × number of development texts containing the n-gram.

# %%
def weight_table(pipe, X_text, y):
    vec, nb = pipe.steps[0][1], pipe.steps[-1][1]
    X = (vec.transform(X_text) > 0).astype(np.int8).tocsc()
    n_ai, n_hu = np.asarray(X[y == 1].sum(0)).ravel(), np.asarray(X[y == 0].sum(0)).ravel()
    t = pd.DataFrame({"feature": vec.get_feature_names_out(), "r": nb.r_, "w": nb.clf_.coef_[0],
                      "weight": nb.r_ * nb.clf_.coef_[0], "AI texts": n_ai, "human texts": n_hu})
    t["impact"] = t.weight * (t["AI texts"] + t["human texts"])
    return t

y_dev = dev.label.values
W = {"char": weight_table(M["nbsvm_char"], dev.clean, y_dev), "word": weight_table(M["nbsvm_word"], dev.clean, y_dev)}
show = lambda s: s.replace(" ", "␣").replace("\n", "↵").replace("\xa0", "⍽")   # make spaces, line breaks, non-breaking spaces visible
for k, t in W.items():
    print(f"{k} NB-SVM: {len(t):,} n-grams | weight range {t.weight.min():+.2f} … {t.weight.max():+.2f} | "
          f"share of |weight| held by the top 1,000: {t.weight.abs().nlargest(1000).sum() / t.weight.abs().sum():.0%}")

def top(t, n=15, by="impact"):
    a = t.nlargest(n, by).assign(side="→ AI"); h = t.nsmallest(n, by).assign(side="→ human")
    out = pd.concat([a, h])[["side", "feature", "weight", "AI texts", "human texts"]]
    out["feature"] = out.feature.map(show); return out.round(3).set_index(["side", "feature"])
top(W["word"])

# %%
top(W["char"])

# %%
fig, ax = plt.subplots(1, 2, figsize=(14, 7))
for a, (k, t) in zip(ax, W.items()):
    s = pd.concat([t.nlargest(12, "impact"), t.nsmallest(12, "impact")]).sort_values("impact")
    a.barh(s.feature.map(show), s.impact, color=np.where(s.impact > 0, "#c0392b", "#2c7fb8"))
    a.set(title=f"{k} NB-SVM: largest total impact", xlabel="weight × development texts containing it  (+ = AI, − = human)")
savefig("global_nbsvm")

# %% [markdown]
# **Observation (step 1).**
# * **The model's main evidence for "AI" is formal, "textbook" Sinhala.** The highest-impact AI words are the formal connectives and copulas NB02 found: මෙම ("this", formal), ඇත / වේ (formal "is"), සහ ("and"), පිළිබඳව ("regarding"), සමඟ ("with"), and word pairs such as ඇත␣මෙම ("… is. This …"). Each fires in thousands of texts, so their small weights (+0.1 to +0.7) add up.
# * **The main evidence for "human" is non-standard spelling**, with much larger weights per occurrence:
#   * වු instead of වූ: −2.1, so it multiplies the odds of "AI" by about 0.12
#   * පිළිබද instead of පිළිබඳ: −1.9
#   * සදහා instead of සඳහා: −1.6
#   * තුල / කල instead of තුළ / කළ: about −1.0 to −1.2
#
#   These are exactly the spelling variants of NB02 step 2.
# * **The character member adds punctuation and typing habits.**
#   * AI evidence: the sentence-joining comma pattern අතර, ("while, …") and a sentence that opens with මෙම after a full stop.
#   * Human evidence: a **space before a comma** (" ,": 313 human texts, 4 AI), no space after a full stop (".ත", ".ම"), a line break after a full stop, parentheses, and a non-breaking space after a full stop.
# * ⚠️ **Two kinds of human evidence are not real writing style:**
#   * the word "references" (91 human texts, 6 AI), a leftover from scraped Wikipedia pages;
#   * the non-breaking space, a copy-from-web artefact.
#
#   They fire in few texts (about 100–300), so their total impact is small, but a user could trigger them by accident. This is the same "artefact" risk NB02 flagged, and it is listed as a limitation.
#
# **Next step:** test the link to NB02 directly. Do the NB02 marker words and spelling pairs get the weights the EDA predicts? And how much of each decision comes from punctuation rather than letters?

# %% [markdown]
# ## Step 2 · Does the model use the differences found in the EDA (NB02)?
# **(a) Spelling pairs.** NB02 found that humans write the non-standard form of these words far more often. If the model learned this, the **standard form** should have a higher (more "AI") weight than the **non-standard form** in every pair.

# %%
ww = W["word"].set_index("feature")
pairs = [("සඳහා", "සදහා"), ("කළ", "කල"), ("තුළ", "තුල"), ("වූ", "වු"), ("ලදී", "ලදි"), ("පිළිබඳ", "පිළිබද"), ("පිළිබඳව", "පිළිබදව"), ("මෙම", "මේ")]
sp = pd.DataFrame([{"standard": s, "non-standard / informal": n,
                    "weight standard": ww.weight.get(s, np.nan), "weight non-standard": ww.weight.get(n, np.nan),
                    "texts with standard": int(ww["AI texts"].get(s, 0) + ww["human texts"].get(s, 0)),
                    "texts with non-standard": int(ww["AI texts"].get(n, 0) + ww["human texts"].get(n, 0))} for s, n in pairs])
sp["gap (standard − non-standard)"] = sp["weight standard"] - sp["weight non-standard"]
print(f"standard form weighted more towards AI in {(sp['gap (standard − non-standard)'] > 0).sum()} of {len(sp)} pairs "
      f"(sign test p = {stats.binomtest(int((sp['gap (standard − non-standard)'] > 0).sum()), len(sp)).pvalue:.4f})")
sp.round(3)

# %% [markdown]
# **(b) NB02's marker words.** NB02 listed 111 words whose use differs significantly between AI and human texts (log-odds z-test, Bonferroni). We recompute that test on the development texts with the same tokeniser and check whether the model's word weights point the same way.

# %%
from collections import Counter
from src.text import WORD_TOKEN
import re
tok = re.compile(WORD_TOKEN)
ca = Counter(w for t in dev.clean[y_dev == 1] for w in tok.findall(t)); ch = Counter(w for t in dev.clean[y_dev == 0] for w in tok.findall(t))
voc = [w for w in set(ca) | set(ch) if ca[w] + ch[w] >= 20]; prior = {w: ca[w] + ch[w] for w in voc}
na, nh, a0 = sum(ca.values()), sum(ch.values()), sum(prior.values())
lo = pd.DataFrame([{"feature": w, "z": (np.log((ca[w] + prior[w]) / (na + a0 - ca[w] - prior[w])) - np.log((ch[w] + prior[w]) / (nh + a0 - ch[w] - prior[w])))
                    / np.sqrt(1 / (ca[w] + prior[w]) + 1 / (ch[w] + prior[w]))} for w in voc])
bonf = stats.norm.ppf(1 - 0.025 / len(lo))
lo = lo.merge(W["word"][["feature", "weight"]], on="feature")
sig = lo[lo.z.abs() > bonf]
rho_all, rho_sig = stats.spearmanr(lo.z, lo.weight)[0], stats.spearmanr(sig.z, sig.weight)[0]
agree = (np.sign(sig.z) == np.sign(sig.weight)).mean()
print(f"words tested: {len(lo):,} | significant EDA markers: {len(sig)} ({(sig.z > 0).sum()} AI, {(sig.z < 0).sum()} human)")
print(f"Spearman(EDA z, model weight): all words ρ = {rho_all:.2f} | significant markers ρ = {rho_sig:.2f}")
print(f"significant markers whose model weight points the same way as the EDA: {agree:.0%} "
      f"(sign test p = {stats.binomtest(int(agree * len(sig)), len(sig)).pvalue:.1e})")
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(lo.z, lo.weight, s=4, alpha=.25, color="grey", label="all words")
ax.scatter(sig.z, sig.weight, s=12, color="#c0392b", label=f"EDA markers (|z| > {bonf:.1f})")
ax.axhline(0, color="k", lw=.5); ax.axvline(0, color="k", lw=.5)
ax.set(xlabel="EDA log-odds z (+ = used more by AI)", ylabel="word NB-SVM weight (+ = AI)", title="Model weights vs EDA word differences"); ax.legend()
savefig("weights_vs_eda")

# %% [markdown]
# **(c) Letters or punctuation?** Each character n-gram is put into one group by what it contains: **punctuation or layout** (full stop, comma, brackets, quotes, line breaks, special spaces), **digits or Latin letters**, or **Sinhala letters only** (spaces allowed). For every test text we add up the absolute contributions of the n-grams it contains, per group. This shows what share of the character member's evidence comes from each kind of pattern, per domain.

# %%
vc, nbc = M["nbsvm_char"].steps[0][1], M["nbsvm_char"].steps[-1][1]
feat_c = vc.get_feature_names_out(); wc = nbc.r_ * nbc.clf_.coef_[0]
def group(g):
    if re.search(r"[^඀-෿\sA-Za-z0-9]", g) or re.search(r"[\n\t\xa0]", g): return "punctuation / layout"
    if re.search(r"[A-Za-z0-9]", g): return "digits / Latin"
    return "Sinhala letters"
grp = pd.Series([group(g) for g in feat_c])
Xt = (vc.transform(test.clean) > 0).astype(float).tocsr()
contrib = Xt.multiply(wc).tocsc()
share = pd.DataFrame({g: np.asarray(abs(contrib[:, (grp == g).values]).sum(1)).ravel() for g in grp.unique()})
share = share.div(share.sum(1), axis=0); share["domain"] = test.domain.values
print("n-grams per group:", grp.value_counts().to_dict())
(share.groupby("domain").mean() * 100).round(1).assign(**{"texts": test.domain.value_counts()})

# %% [markdown]
# **Observation (step 2).**
# * **(a) Spelling pairs:** in **7 of 8 pairs** the model treats the standard spelling as more "AI" than the non-standard one, and the gaps are large: 1.1–2.2 log-odds units, i.e. the non-standard form cuts the odds of "AI" by a factor of 3–9. The one exception is ලදී / ලදි, where both forms get the same weight (+0.23 / +0.24). With only 8 pairs the sign test is borderline (p = 0.07), but the size of the gaps leaves no doubt about the direction.
# * **(b) Marker words:** the model's word weights follow the EDA test (Spearman ρ = 0.41 over 6,744 words and **0.59 over the 105 significant markers**). **78% of the EDA markers** get a model weight pointing the same way (sign test p = 6 × 10⁻⁹). The rest are mostly words whose effect the model attributes to a word pair that contains them, so the single-word weight is not needed.
# * **(c) Letters vs punctuation:** about **a quarter of the character member's evidence** in news and Wikipedia comes from punctuation and layout (26–27%), the rest mainly from Sinhala letter patterns. In social media it is **0%**, because the dataset authors removed all punctuation there (NB02). This explains part of the domain gap seen in NB06: social media loses one whole source of evidence.
#
# **Conclusion:** the model is not a black box that found an unexplained shortcut. It mostly uses the same differences the EDA found by hypothesis testing: **formal connectives for AI, non-standard spelling and informal typing habits for humans**, plus punctuation where it exists.
#
# ## Step 3 · Local explanations: why was *this* text flagged?
# For one text we compute every member's contribution in log-odds units and place it on the text:
# * **char NB-SVM:** each character n-gram's weight is spread evenly over its characters, then added up per word;
# * **word NB-SVM:** each word's weight goes to that word, and a word pair's weight is split between its two words;
# * **LightGBM:** TreeSHAP value of each n-gram that occurs, spread the same way. Trees can also use the **absence** of an n-gram, which cannot be shown on the text, so that part is reported as a separate number.
#
# The highlight is the **mean of the three members' contributions** (the final model averages the members). Red pushes towards AI, blue towards human. First a check that the contributions add up exactly to each member's score.

# %%
vw, nbw = M["nbsvm_word"].steps[0][1], M["nbsvm_word"].steps[-1][1]
lgb_vec, lgb = M["lightgbm_tuned"].steps[0][1], M["lightgbm_tuned"].steps[-1][1]
voc_c, voc_w = vc.vocabulary_, vw.vocabulary_
ww_arr = nbw.r_ * nbw.clf_.coef_[0]; feat_l = lgb_vec.get_feature_names_out(); feat_w = vw.get_feature_names_out()
WS = re.compile(r"\s\s+")   # the char analyzer collapses runs of whitespace before cutting n-grams

def spread_char(s, values):
    """values: dict char-n-gram -> contribution. Spread each over its characters (all occurrences)."""
    occ = {}
    for n in range(2, 6):
        for i in range(len(s) - n + 1):
            g = s[i:i + n]
            if g in values: occ.setdefault(g, []).append(i)
    score = np.zeros(len(s))
    for g, starts in occ.items():
        for i in starts: score[i:i + len(g)] += values[g] / (len(g) * len(starts))
    return score

def explain(text):
    s = WS.sub(" ", text.lower())
    xc = (vc.transform([text]) > 0).astype(float)
    char_vals = {feat_c[j]: wc[j] for j in xc.indices}
    sc_char = spread_char(s, char_vals)
    # word member: word -> unigram weight; word pair -> split between its two words
    sc_word = np.zeros(len(s)); toks = [(m.group(), m.start(), m.end()) for m in tok.finditer(s)]
    grams = [((t,), [k]) for k, (t, _, _) in enumerate(toks)] + [((toks[k][0], toks[k + 1][0]), [k, k + 1]) for k in range(len(toks) - 1)]
    present = {}
    for g, idx in grams:
        j = voc_w.get(" ".join(g))
        if j is not None: present.setdefault(j, []).append(idx)
    for j, occs in present.items():
        for idx in occs:
            for k in idx:
                _, a, b = toks[k]; sc_word[a:b] += ww_arr[j] / (len(occs) * len(idx) * (b - a))
    # LightGBM TreeSHAP (log-odds units)
    xl = lgb_vec.transform([text]); shap = lgb.booster_.predict(xl, pred_contrib=True)
    shap = shap.toarray().ravel() if hasattr(shap, "toarray") else np.asarray(shap).ravel()
    lgb_vals = {feat_l[j]: shap[j] for j in xl.indices if shap[j] != 0}
    sc_lgb = spread_char(s, lgb_vals)
    absent = shap[:-1].sum() - sum(lgb_vals.values())
    logit = lambda p: np.log(p / (1 - p))
    member_p = {k: e.predict_proba(pd.Series([text]))[0, 1] for k, e in M.items()}
    check = {"char NB-SVM": (nbc.clf_.intercept_[0] + sum(char_vals.values()), logit(member_p["nbsvm_char"])),
             "word NB-SVM": (nbw.clf_.intercept_[0] + sum(ww_arr[j] for j in present), logit(member_p["nbsvm_word"])),
             "LightGBM": (shap.sum(), logit(member_p["lightgbm_tuned"]))}
    return dict(s=s, char=sc_char, word=sc_word, lgb=sc_lgb, absent=absent, member_p=member_p, check=check,
                char_vals=char_vals, word_vals={feat_w[j]: ww_arr[j] for j in present}, lgb_vals=lgb_vals)

e = explain(test.clean[0])
pd.DataFrame(e["check"], index=["sum of contributions + intercept", "member log-odds"]).T.round(6)

# %%
def word_scores(e):
    total = (e["char"] + e["word"] + e["lgb"]) / 3
    return [(m.group(), total[m.start():m.end()].sum()) for m in re.finditer(r"\S+", e["s"])]

def render(i, title=""):
    row = test.iloc[i]; e = explain(row.clean); ws = word_scores(e)
    vmax = max(abs(v) for _, v in ws) or 1
    spans = []
    for w, v in ws:
        a = min(abs(v) / vmax, 1) * .85; col = f"rgba(192,57,43,{a:.2f})" if v > 0 else f"rgba(44,127,184,{a:.2f})"
        spans.append(f'<span title="{v:+.3f}" style="background:{col};padding:1px 2px;border-radius:3px">{html.escape(w)}</span>')
    p_cal = calibrate(final.predict_proba(pd.Series([row.clean]))[:, 1])[0]
    mp = " · ".join(f"{k} {v:.2f}" for k, v in e["member_p"].items())
    head = (f"<b>{title}</b> — truth: <b>{'AI (' + row.generator + ')' if row.label else 'human'}</b>, domain {row.domain}, "
            f"{len(row.clean.split())} words<br>final calibrated P(AI) = <b>{p_cal:.2f}</b> &nbsp;|&nbsp; members: {mp} "
            f"&nbsp;|&nbsp; LightGBM evidence from absent n-grams: {e['absent']:+.2f}")
    display(HTML(f'<div style="font-family:Sinhala MN,Iskoola Pota,sans-serif;line-height:1.9;max-width:900px;margin-bottom:6px">{head}<br>{" ".join(spans)}</div>'))
    top_w = sorted(ws, key=lambda x: -abs(x[1]))[:8]
    return pd.DataFrame(top_w, columns=["word", "mean contribution (log-odds)"]).round(3).T

p_cal = calibrate(probs["final ensemble"]); test["p"] = p_cal; nw = test.clean.str.split().str.len()
mid = nw.between(60, 160)
picks = {"confident and correct: AI": test[mid & (test.label == 1)].p.idxmax(),
         "confident and correct: human": test[mid & (test.label == 0)].p.idxmin(),
         "worst false accusation (human text flagged as AI)": test[mid & (test.label == 0)].p.idxmax(),
         "worst miss (AI text judged human)": test[mid & (test.label == 1)].p.idxmin()}
print({k: (v, round(test.p[v], 3)) for k, v in picks.items()})

# %%
render(picks["confident and correct: AI"], "Example 1 · confident and correct: AI")

# %%
render(picks["confident and correct: human"], "Example 2 · confident and correct: human")

# %%
render(picks["worst false accusation (human text flagged as AI)"], "Example 3 · worst false accusation")

# %%
render(picks["worst miss (AI text judged human)"], "Example 4 · worst miss")

# %% [markdown]
# **Observation (step 3).**
# * **The check passes exactly.** For every member, intercept + the sum of contributions equals the member's log-odds to six decimals. The explanation is the model's actual computation, not an approximation.
# * **Example 1 (AI, correct, P = 1.00):** the evidence is spread over many formal words: අතර, ("while, …"), මෙම, ඇත., සමඟ, සහ. This is the "textbook Sinhala" signature of NB02.
# * **Example 2 (human, correct, P = 0.00):** colloquial spoken-news verb forms (පවසනවා, "is saying"; ක්‍රියාත්මකයි) and non-standard spellings (පිළිබදව, සදහා) push strongly towards human, plus informal මේ.
# * **Example 3 (worst false accusation, P = 0.96):** a **human Wikipedia article on nuclear fusion written in formal, encyclopaedic Sinhala**. It uses the same connectives AI uses (අතර,, මෙම, ඇත., සහ, හැඳින්වේ). The only human cue is the empty bracket "()" (a scraping artefact where a foreign term was removed), which is not enough. **This is the main limitation:** carefully written formal human text looks like AI to a style-based detector. The highlight shows a user *why*, so the decision can be challenged.
# * **Example 4 (worst miss, P = 0.04):** an AI paraphrase (mode_b) that **reuses 100% of the human twin's words**, including its colloquial verb forms (පවසනවා, කියාසිටියේ) and its non-standard spelling තුලදී. No text-only detector can tell such a near-copy from the original. This is the near-copy effect found in NB06 (0 of 14 caught).
# * Two of the three members agree with the final decision in every example. The model is wrong when **human and AI style really overlap**, not at random.
#
# ## Step 4 · Global explanation of LightGBM with TreeSHAP
# LightGBM computes exact TreeSHAP values natively (`pred_contrib=True`; the same algorithm as `shap.TreeExplainer`). We take the mean absolute SHAP value of every n-gram over the 1,350 test texts and compare the ranking with the char NB-SVM, which uses the same character n-gram vocabulary.

# %%
Xl = lgb_vec.transform(test.clean)
S = lgb.booster_.predict(Xl, pred_contrib=True); S = S.toarray() if hasattr(S, "toarray") else np.asarray(S)
S, base = S[:, :-1], S[0, -1]
print(f"SHAP sums + base value reproduce the LightGBM log-odds: max error {np.abs(S.sum(1) + base - lgb.predict_proba(Xl, raw_score=True)).max():.1e}")
pres = (Xl > 0).toarray() if Xl.shape[1] * Xl.shape[0] < 2e8 else None
shp = pd.DataFrame({"feature": feat_l, "mean |SHAP|": np.abs(S).mean(0),
                    "mean SHAP when present": np.where(pres.sum(0) > 0, (S * pres).sum(0) / np.maximum(pres.sum(0), 1), np.nan),
                    "mean SHAP when absent": np.where((~pres).sum(0) > 0, (S * ~pres).sum(0) / np.maximum((~pres).sum(0), 1), np.nan),
                    "test texts with it": pres.sum(0)})
used = (np.abs(S).sum(0) > 0).sum()
print(f"n-grams used by the trees: {used:,} of {len(feat_l):,}; the top 50 carry {shp['mean |SHAP|'].nlargest(50).sum() / shp['mean |SHAP|'].sum():.0%} of total |SHAP|")
t20 = shp.nlargest(20, "mean |SHAP|").copy(); t20["feature"] = t20.feature.map(show)
t20.round(3).set_index("feature")

# %%
cm = W["char"].set_index("feature")
both = shp.set_index("feature").join(cm[["weight", "impact"]])
rho = stats.spearmanr(both["mean |SHAP|"], both.impact.abs())[0]
k = 100; top_l, top_c = set(shp.nlargest(k, "mean |SHAP|").feature), set(cm.impact.abs().nlargest(k).index)
sign_ok = (np.sign(both.loc[list(top_l), "mean SHAP when present"]) == np.sign(both.loc[list(top_l), "weight"])).mean()
print(f"Spearman(LightGBM mean |SHAP|, char NB-SVM |impact|) over all n-grams: ρ = {rho:.2f}")
print(f"top-{k} overlap: {len(top_l & top_c)} n-grams shared (Jaccard {len(top_l & top_c) / len(top_l | top_c):.2f})")
print(f"LightGBM top-{k}: direction when present agrees with the NB-SVM weight for {sign_ok:.0%}")
fig, ax = plt.subplots(1, 2, figsize=(14, 6))
s = t20.iloc[::-1]
ax[0].barh(s.feature, s["mean |SHAP|"], color=np.where(s["mean SHAP when present"] > 0, "#c0392b", "#2c7fb8"))
ax[0].set(title="LightGBM: top 20 n-grams by mean |SHAP| (test set)", xlabel="mean |SHAP| (log-odds); red = pushes to AI when present")
ax[1].scatter(both.impact.abs() + 1e-3, both["mean |SHAP|"] + 1e-5, s=4, alpha=.3, color="grey")
ax[1].set(xscale="log", yscale="log", xlabel="char NB-SVM |impact|", ylabel="LightGBM mean |SHAP|", title=f"Do the two char models rely on the same n-grams? ρ = {rho:.2f}")
savefig("shap_lightgbm")

# %% [markdown]
# **Observation (step 4).**
# * TreeSHAP is exact here too: SHAP values + base value reproduce LightGBM's log-odds (error 4 × 10⁻¹³).
# * **LightGBM is sparse:** it uses only 8,458 of the 75,000 n-grams, and the top 50 carry a quarter of all its evidence.
# * **Its strongest evidence is punctuation and layout:**
#   * "line break after a full stop" and "space before a comma" → human (SHAP −3.1 and −2.3 when present);
#   * a normal comma or full stop followed by a space → AI;
#   * then the same formal words as the NB-SVM (මෙම, සහ, අතර,) and spellings (වු, තුල).
#
#   It leans on punctuation more than the NB-SVM does, which fits NB06: LightGBM was the member hurt most when punctuation is missing (social media).
# * **The trees also use absence.** Not having a ", " in the text pushes towards human (−0.29). A linear NB-SVM cannot do this, which is one reason the two members make different errors (NB05) and the ensemble helps.
# * **Two very different algorithms learned the same patterns:**
#   * 72 of the top 100 n-grams are shared;
#   * for 99% of LightGBM's top 100, the direction agrees with the NB-SVM weight.
#
#   Over all 75,000 n-grams the agreement is weaker (ρ = 0.32), because the trees ignore most n-grams. The agreement at the top makes the explanations more credible: they describe the data, not one algorithm's quirk.
#
# ## Step 5 · Faithfulness: do the highlighted words really drive the decision?
# An explanation can look sensible and still be wrong. **Deletion test:** for 200 random test texts (100 AI, 100 human, at least 30 words) we delete the *k* words the explanation says support the model's decision most, and re-score the text. As a control we delete *k* random words (5 random draws per text). If the explanation is faithful, deleting its top words should lower the model's confidence **much more** than deleting random words.
#
# * **H₀:** the drop in P(predicted class) is the same for explanation-chosen and random words.
# * **Test:** paired Wilcoxon signed-rank, one-sided.

# %%
f_del = CACHE / "07_deletion.csv"
rng = np.random.default_rng(0)
elig = test[test.clean.str.split().str.len() >= 30]
sample = pd.concat([elig[elig.label == c].sample(100, random_state=0) for c in (0, 1)]).index
def drop_words(s, spans, kill):
    keep, last = [], 0
    for j, (a, b) in enumerate(spans):
        if j in kill: keep.append(s[last:a]); last = b
    keep.append(s[last:]); return re.sub(r"  +", " ", "".join(keep))
rows, texts = [], []
for i in (sample if not f_del.exists() else []):
    e = explain(test.clean[i]); ws = word_scores(e); spans = [m.span() for m in re.finditer(r"\S+", e["s"])]
    pred_ai = final.predict_proba(pd.Series([e["s"]]))[0, 1] >= .5   # the model's decision on this text
    sup = np.array([v if pred_ai else -v for _, v in ws])
    for k in (3, 5, 10):
        texts.append((i, k, "explanation", drop_words(e["s"], spans, set(np.argsort(-sup)[:k]))))
        for r in range(5): texts.append((i, k, f"random {r}", drop_words(e["s"], spans, set(rng.choice(len(ws), k, replace=False)))))
    rows.append((i, pred_ai, e["s"]))
if f_del.exists(): pert = pd.read_csv(f_del)
else:
    base = pd.DataFrame(rows, columns=["i", "pred_ai", "s"]).set_index("i")
    base["p0"] = calibrate(final.predict_proba(base.s)[:, 1])
    pert = pd.DataFrame(texts, columns=["i", "k", "how", "s"])
    pert["p"] = calibrate(final.predict_proba(pert.s)[:, 1])
    pert = pert.join(base[["pred_ai", "p0"]], on="i").drop(columns="s"); pert.to_csv(f_del, index=False)
conf = lambda p, ai: np.where(ai, p, 1 - p)
pert["drop"] = conf(pert.p0, pert.pred_ai) - conf(pert.p, pert.pred_ai)
pert["flip"] = (pert.p >= .5) != pert.pred_ai
pert["kind"] = np.where(pert.how == "explanation", "explanation", "random")
per = pert.groupby(["i", "k", "kind"])[["drop", "flip"]].mean().unstack("kind")
res = []
for k in (3, 5, 10):
    d = per.xs(k, level="k")
    res.append({"words deleted": k, "mean drop, explanation": d[("drop", "explanation")].mean(), "mean drop, random": d[("drop", "random")].mean(),
                "decision flipped, explanation": d[("flip", "explanation")].mean(), "decision flipped, random": d[("flip", "random")].mean(),
                "explanation drop larger (share of texts)": (d[("drop", "explanation")] > d[("drop", "random")]).mean(),
                "Wilcoxon p (one-sided)": stats.wilcoxon(d[("drop", "explanation")], d[("drop", "random")], alternative="greater").pvalue})
res = pd.DataFrame(res).set_index("words deleted"); res["Wilcoxon p (one-sided)"] = res["Wilcoxon p (one-sided)"].map("{:.1e}".format)
res.round(3)

# %%
d = per.xs(5, level="k")
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.hist(d[("drop", "random")], bins=30, alpha=.7, label="5 random words", color="grey")
ax.hist(d[("drop", "explanation")], bins=30, alpha=.7, label="5 top words of the explanation", color="#c0392b")
ax.set(xlabel="drop in the model's confidence in its own decision", ylabel="texts", title="Deletion test (200 test texts)"); ax.legend()
savefig("deletion_test")

# %% [markdown]
# **Observation (step 5).**
# * **The explanations are faithful.** Deleting the 5 words the explanation ranks highest lowers the model's confidence in its decision by **29 points** on average, against **1 point** for 5 random words. The explanation's words cause a larger drop in **100% of the 200 texts**, at every *k* (Wilcoxon p ≈ 0, so H₀ is rejected).
# * Deleting just 3 highlighted words flips the decision for 26% of texts, 10 words for 62%; random deletion flips 2–3%.
# * **Two consequences:**
#   * for the app, the highlighted words really are the reason for the verdict, so they can be shown to users;
#   * as NB06's spelling attack already showed, the decision rests on a **small number of words**. Someone who knows which words to change can flip it. Explanations make the model transparent, and therefore also easier to game. This trade-off is stated in the report.
#
# ## Step 6 · Comparison with LIME (model-agnostic)
# LIME explains any black box by deleting random words, re-scoring, and fitting a small linear model. It needs no knowledge of the model but is slow and random. We explain 30 test texts with LIME (1,000 samples each) and compare with our exact explanation, summed per distinct word as LIME reports it:
# * **rank agreement:** Spearman ρ between the two word scores, per text;
# * **top-5 overlap:** how many of LIME's 5 strongest words are also among our 5 strongest;
# * **cost:** seconds per explanation.

# %%
import time
from lime.lime_text import LimeTextExplainer
f_lime = CACHE / "07_lime.csv"
if f_lime.exists(): lime_res = pd.read_csv(f_lime)
else:
    lx = LimeTextExplainer(class_names=["human", "AI"], split_expression=r"\s+", bow=True, random_state=0)
    out = []
    for i in sample[::len(sample) // 30][:30]:
        t0 = time.time(); e = explain(test.clean[i]); ours = pd.DataFrame(word_scores(e), columns=["w", "v"]).groupby("w").v.sum(); t_ours = time.time() - t0
        t0 = time.time(); le = lx.explain_instance(e["s"], lambda xs: final.predict_proba(pd.Series(xs)), num_features=len(ours), num_samples=1000)
        lime_w = pd.Series(dict(le.as_list())); t_lime = time.time() - t0
        j = ours.index.intersection(lime_w.index)
        out.append({"i": i, "words": len(j), "spearman": stats.spearmanr(ours[j], lime_w[j])[0],
                    "top5 overlap": len(set(ours[j].abs().nlargest(5).index) & set(lime_w[j].abs().nlargest(5).index)),
                    "sign agreement top5 LIME": (np.sign(ours[lime_w[j].abs().nlargest(5).index]) == np.sign(lime_w[j].abs().nlargest(5).pipe(lambda s: lime_w[s.index]))).mean(),
                    "sec ours": t_ours, "sec LIME": t_lime})
    lime_res = pd.DataFrame(out); lime_res.to_csv(f_lime, index=False)
print(f"texts: {len(lime_res)} | median Spearman ρ = {lime_res.spearman.median():.2f} (IQR {lime_res.spearman.quantile(.25):.2f}–{lime_res.spearman.quantile(.75):.2f})")
print(f"top-5 overlap: mean {lime_res['top5 overlap'].mean():.1f} of 5 | LIME's top-5 words with the same sign in our explanation: {lime_res['sign agreement top5 LIME'].mean():.0%}")
print(f"time per explanation: ours {lime_res['sec ours'].median():.2f} s, LIME {lime_res['sec LIME'].median():.1f} s ({lime_res['sec LIME'].median() / lime_res['sec ours'].median():.0f}× slower)")
lime_res.describe().loc[["mean", "50%", "min", "max"]].round(2)

# %% [markdown]
# **Observation (step 6).**
# * **LIME and the exact explanation tell the same story.**
#   * Median Spearman ρ = 0.71 between the two word rankings (IQR 0.63–0.85).
#   * On average 4 of LIME's 5 strongest words are also among ours.
#   * Every one of LIME's top-5 words pushes in the same direction in our explanation (100%).
# * **The exact method is better for the app.** It is about 12× faster (0.13 s vs 1.5 s), deterministic (LIME changes with its random seed), and exact by construction (step 3), while LIME is an approximation. The remaining differences come mainly from LIME's random sampling and from its treating a word and all its repeats as one unit.
#
# **Decision:** the app shows the **exact member-based explanation** (highlighted text plus a top-words table). LIME is used only here, as an independent check.
#
# ## Summary of Notebook 07: explainable AI
# | # | Question | Method | Result |
# |---|---|---|---|
# | 1 | What does the model use overall? | exact NB-SVM weights (char + word) | **AI** ← formal connectives (මෙම, ඇත, සහ, පිළිබඳව); **human** ← non-standard spelling (වු, සදහා, තුල, කල), informal verb forms, typing habits (space before a comma) |
# | 2 | Does it match the EDA (NB02)? | spelling pairs, log-odds z vs weight, punctuation share | standard spelling more "AI" in 7/8 pairs; 78% of EDA markers agree (p = 6 × 10⁻⁹); punctuation is ~¼ of the evidence in news / Wikipedia and 0 in social media |
# | 3 | Why *this* text? | exact per-word contributions (sum check to 10⁻⁶) | correct cases are driven by style words; errors come from **formal human writing** and **near-copy AI paraphrases** |
# | 4 | What does LightGBM use? | TreeSHAP (exact) | punctuation / layout first, then the same words; 72 of the top 100 n-grams shared with the NB-SVM, 99% the same direction; also uses absence |
# | 5 | Are explanations faithful? | deletion test vs random, Wilcoxon | deleting 5 top words: −29 points vs −1 for random; larger in 100% of texts (p = 7 × 10⁻³⁵) |
# | 6 | Do they agree with a model-agnostic method? | LIME, 30 texts | ρ = 0.71, 4 of the top 5 words shared, 100% same sign; the exact method is 12× faster |
#
# **Limitations stated in the report:**
# * A few human cues are collection artefacts ("references", the non-breaking space).
# * Formal human writing is pushed towards AI.
# * Because the decision rests on few words, explanations also show an attacker what to change (see the NB06 spelling attack).
#
# **Next →** packaging: training script with MLflow tracking, then the app (calibrated P(AI), "too short" rule, highlighted explanation, domain reliability).
