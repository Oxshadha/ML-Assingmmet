# %% [markdown]
# # 06 · Final Evaluation on the Locked Test Set
#
# Everything up to NB05 used only the **development data** (official train + validation, 7,644 texts). The official **test split (1,350 texts) was never looked at**: not in EDA, preprocessing, representation or model selection. This notebook opens it **once**.
#
# ### What is evaluated (all fixed in NB05, before this notebook)
# | Role | Model |
# |---|---|
# | **Final model** | soft vote of char NB-SVM + word NB-SVM + tuned LightGBM |
# | Best single model | char NB-SVM |
# | Lecture references | tuned LightGBM, logistic regression (C = 11) |
# | Gate (strongest simple method) | single style rule |
#
# ### Protocol
# * All models are retrained on **all 7,644 development texts** with the settings from NB05. The official validation split is merged in: model selection was done by grouped CV, so a separate validation set is no longer needed, and more training data helps.
# * The threshold stays at **0.5**. It is not tuned on the test set.
# * **Uncertainty:** 95% confidence intervals by a **cluster bootstrap** over source groups. Each human text and its AI rewrite share a source, so they are resampled together, not as independent texts.
# * Metrics: accuracy, precision, recall, F1, MCC, ROC-AUC, PR-AUC, Brier score, log loss, plus the confusion matrix. "Positive" = AI-generated.

# %%
import sys, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn import metrics as skm
from scipy import stats

from src.config import FIGURES_DIR, REPORTS_DIR, NORMALISATION, MAX_WORDS
from src.download import load_raw
from src.text import normalise, truncate
from src.models import make, make_final, tfidf, calibrate

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 190, "display.max_columns", 30)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"06_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

df = load_raw()
df["clean"] = df.text.map(lambda t: truncate(normalise(t, NORMALISATION), MAX_WORDS))
dev, test = df[df.split != "test"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)
test["group"] = test.domain + "|" + test.source_id
print(f"development: {len(dev):,} texts | test: {len(test):,} texts, {test.group.nunique()} source groups")
print("source groups shared between development and test:", len(set(test.group) & set(dev.domain + "|" + dev.source_id)))
pd.crosstab([test.domain], [test.label.map({0: "human", 1: "AI"})], margins=True)

# %%
MODELS = {"final ensemble": make_final,
          "char NB-SVM": lambda: make("nbsvm_char"),
          "tuned LightGBM": lambda: make("lightgbm_tuned"),
          "logistic regression": lambda: make("logreg", C=11.0),
          "single style rule": lambda: make("single_rule")}
CACHE = REPORTS_DIR / "cache"; f = CACHE / "06_test_probs.csv"
if f.exists():
    probs = pd.read_csv(f)
else:
    probs = test[["text_id", "label", "domain", "generator", "generation_mode", "group"]].copy(); fit_sec = {}
    for name, build in MODELS.items():
        t0 = time.time(); m = build().fit(dev.clean, dev.label.values)
        probs[name] = m.predict_proba(test.clean)[:, 1]; fit_sec[name] = time.time() - t0
        print(f"{name:22s} trained and scored in {fit_sec[name]:.0f} s")
        if name == "final ensemble":   # member probabilities, for error analysis
            for mem, est in m.named_estimators_.items(): probs[f"member {mem}"] = est.predict_proba(test.clean)[:, 1]
    probs.to_csv(f, index=False)
probs.head(3)

# %% [markdown]
# **Check.** 1,350 test texts in 675 source groups (one human text and one AI text each), balanced in every domain, and **0 source groups shared with the development data**: no leakage.
#
# ## Step 1 · Overall test metrics with 95% cluster-bootstrap confidence intervals

# %%
NAMES = list(MODELS)
def all_metrics(y, p):
    yhat = (p >= 0.5).astype(int)
    return {"accuracy": skm.accuracy_score(y, yhat), "precision": skm.precision_score(y, yhat, zero_division=0),
            "recall": skm.recall_score(y, yhat), "F1": skm.f1_score(y, yhat), "MCC": skm.matthews_corrcoef(y, yhat),
            "ROC_AUC": skm.roc_auc_score(y, p), "PR_AUC": skm.average_precision_score(y, p),
            "Brier": skm.brier_score_loss(y, p), "log_loss": skm.log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))}

rng = np.random.default_rng(42); G = probs.group.unique(); idx_of = probs.groupby("group").indices
BOOT = [np.concatenate([idx_of[g] for g in rng.choice(G, len(G), replace=True)]) for _ in range(2000)]   # same resamples for every model
fb = CACHE / "06_bootstrap.pkl"
if fb.exists(): boot = pd.read_pickle(fb)
else:
    boot = {n: pd.DataFrame([all_metrics(probs.label.values[b], probs[n].values[b]) for b in BOOT]) for n in NAMES}; pd.to_pickle(boot, fb)

point = pd.DataFrame({n: all_metrics(probs.label, probs[n]) for n in NAMES}).T
ci = {n: boot[n].quantile([0.025, 0.975]) for n in NAMES}
show = pd.DataFrame({n: {m: f"{point.loc[n, m]:.3f} [{ci[n].loc[0.025, m]:.3f}, {ci[n].loc[0.975, m]:.3f}]" for m in point.columns} for n in NAMES}).T
show

# %% [markdown]
# **Is the ensemble better than the best single model on unseen data?** The same 2,000 bootstrap resamples are used for both models, so the paired difference keeps the pairing. McNemar's test compares them text by text: both predict the same 1,350 texts, and here the training set is fixed, so the test is valid.

# %%
from statsmodels.stats.contingency_tables import mcnemar
rows = []
for ref in ["char NB-SVM", "tuned LightGBM", "logistic regression", "single style rule"]:
    d = boot["final ensemble"].accuracy - boot[ref].accuracy
    a, b = (probs["final ensemble"] >= .5) == probs.label, (probs[ref] >= .5) == probs.label
    rows.append({"final ensemble vs": ref, "accuracy diff": point.loc["final ensemble", "accuracy"] - point.loc[ref, "accuracy"],
                 "95% CI": f"[{d.quantile(.025):+.3f}, {d.quantile(.975):+.3f}]", "bootstrap P(diff ≤ 0)": (d <= 0).mean(),
                 "only ensemble right": int((b & ~a).sum()), "only other right": int((a & ~b).sum()),
                 "McNemar p": mcnemar(pd.crosstab(a, b).values, exact=False, correction=True).pvalue})
pd.DataFrame(rows).set_index("final ensemble vs").round(4)

# %%
fig, ax = plt.subplots(1, 3, figsize=(19, 5))
for n in NAMES:
    fpr, tpr, _ = skm.roc_curve(probs.label, probs[n]); ax[0].plot(fpr, tpr, label=f"{n} (AUC {point.loc[n, 'ROC_AUC']:.3f})")
    pr, rc, _ = skm.precision_recall_curve(probs.label, probs[n]); ax[1].plot(rc, pr, label=f"{n} (AP {point.loc[n, 'PR_AUC']:.3f})")
ax[0].plot([0, 1], [0, 1], "k:"); ax[0].set(xlabel="false positive rate (human flagged as AI)", ylabel="true positive rate", title="ROC, test set"); ax[0].legend(fontsize=8)
ax[1].set(xlabel="recall (AI caught)", ylabel="precision", title="Precision-recall, test set"); ax[1].legend(fontsize=8)
cm = skm.confusion_matrix(probs.label, (probs["final ensemble"] >= .5).astype(int))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax[2], xticklabels=["pred human", "pred AI"], yticklabels=["human", "AI"])
ax[2].set_title("Final ensemble: confusion matrix (threshold 0.5)")
savefig("overall")

# %% [markdown]
# Accuracy uses only the 0.5 threshold. The ranking (ROC-AUC, PR-AUC) and probability-quality (Brier, log loss) metrics use the full probabilities. Paired bootstrap for **every** metric, final ensemble minus char NB-SVM (for Brier and log loss, lower is better, so a negative difference favours the ensemble):

# %%
better_if_low = {"Brier", "log_loss"}
pb = pd.DataFrame({m: {"ensemble − NB-SVM": point.loc["final ensemble", m] - point.loc["char NB-SVM", m],
                       "95% CI low": (boot["final ensemble"][m] - boot["char NB-SVM"][m]).quantile(.025),
                       "95% CI high": (boot["final ensemble"][m] - boot["char NB-SVM"][m]).quantile(.975),
                       "share of resamples favouring ensemble": ((boot["final ensemble"][m] < boot["char NB-SVM"][m]) if m in better_if_low
                                                                  else (boot["final ensemble"][m] > boot["char NB-SVM"][m])).mean()}
                   for m in point.columns}).T
pb.round(4)

# %% [markdown]
# **Observation (overall, locked test set).**
# * **The final ensemble detects AI-written Sinhala with 87.4% accuracy [85.7, 89.1]**, F1 0.873, MCC 0.748, ROC-AUC 0.951 [0.940, 0.960], in line with the development CV (87.95%). **No sign of overfitting to the development data.**
# * **Against the gate:** the single style rule reaches 62.2%, so the final model is **+25.2 points** better [+23.0, +27.4] (McNemar p < 0.001). The ML is clearly needed.
# * **Against char NB-SVM alone, the test set shows a tie, not the CV gain:**
#   * accuracy 87.4% vs 87.6% (−0.15 points, 95% CI [−1.3, +1.0]); 38 texts only the ensemble gets right, 36 only NB-SVM.
#   * The ensemble is ahead on **every probability-based metric**: ROC-AUC +0.004 (96% of resamples), PR-AUC +0.004 (95%), Brier −0.003 (93%), log loss −0.017 (97%). It also has higher **precision** (+1.0 points, 92%).
#   * NB-SVM has higher **recall** (+1.6 points, 97%).
#   * None of these differences is significant at the 95% level: all intervals include 0, though ROC-AUC and log loss only just.
# * **Why the CV gain does not show in test accuracy.** With 1,350 texts in 675 pairs, the 95% interval for an accuracy difference is about ±1.1 points. A real +1-point gain is **too small for this test set to detect**, and the CV estimate (+1.04) lies inside the test interval. The development CV used 50 folds over 7,644 texts and is the more powerful evidence; the test set confirms the level of performance, not small differences between close models.
#
# **Decision.** The final model stays the **soft-vote ensemble**:
# * It was fixed in NB05, **before** the test set was opened. Switching models after seeing test results would turn the test set into a second validation set, and the reported score would no longer be an honest estimate.
# * On the test set it is **no worse** than NB-SVM on any threshold metric, and slightly better on every probability metric. That matters here because **the app shows the probability itself**, and its explanations depend on well-ranked scores.
# * Its higher precision means fewer **genuine human writers wrongly flagged as AI**, which is the more harmful error for a teacher or editor using the tool.
#
# The report will state the result as: *significantly better than NB-SVM in development (+1.04 points, p_holm = 0.012); on the test set, equal in accuracy and slightly better calibrated and ranked (differences not significant).*

# %% [markdown]
# ## Step 2 · Where does the model work, and where not?
# Broken down by **domain**, by **which AI generator** wrote the text and by **generation mode** (mode_a = written from a title, mode_b = paraphrase of the human text), and for **near-copies** (AI paraphrases sharing ≥ 0.8 of their words with the human original; NB01, same definition).
# * Within a domain, both classes are present, so accuracy, precision, recall and the **false-positive rate** (humans wrongly flagged) are all shown.
# * Generators, modes and near-copies only exist for AI texts, so for those slices the metric is **recall**: the share of AI texts caught.

# %%
p = probs.assign(pred=(probs["final ensemble"] >= .5).astype(int), pred_nb=(probs["char NB-SVM"] >= .5).astype(int))
p["text"] = test.text
H = p[p.label == 0].set_index("group").text
p["overlap"] = [np.nan if l == 0 else len(set(t.split()) & set(H[g].split())) / max(len(set(t.split()) | set(H[g].split())), 1)
                for t, l, g in zip(p.text, p.label, p.group)]

def wilson(k, n, z=1.96):
    c = (k + z * z / 2) / (n + z * z); h = z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z); return c - h, c + h

dom = []
for d, q in p.groupby("domain"):
    tn, fp, fn, tp = skm.confusion_matrix(q.label, q.pred).ravel()
    lo, hi = wilson(tp + tn, len(q))
    dom.append({"domain": d, "n": len(q), "accuracy": (tp + tn) / len(q), "acc 95% CI": f"[{lo:.3f}, {hi:.3f}]",
                "precision": tp / (tp + fp), "recall (AI caught)": tp / (tp + fn), "false-positive rate (human flagged)": fp / (fp + tn),
                "ROC_AUC": skm.roc_auc_score(q.label, q["final ensemble"]), "NB-SVM accuracy": (q.pred_nb == q.label).mean()})
pd.DataFrame(dom).set_index("domain").round(3)

# %%
ai = p[p.label == 1].copy()
ai["near-copy"] = np.where(ai.overlap >= 0.8, "near-copy (≥ 0.8 overlap)", "not a near-copy")
rec = []
for col in ["generator", "generation_mode", "near-copy"]:
    for v, q in ai.groupby(col):
        lo, hi = wilson(q.pred.sum(), len(q))
        rec.append({"slice": col, "value": v, "n AI texts": len(q), "recall (AI caught)": q.pred.mean(), "95% CI": f"[{lo:.3f}, {hi:.3f}]",
                    "NB-SVM recall": q.pred_nb.mean(), "median overlap with human": q.overlap.median()})
rec = pd.DataFrame(rec).set_index(["slice", "value"]); rec.round(3)

# %%
from scipy import stats
tests = {}
for col in ["generator", "generation_mode"]:
    ct = pd.crosstab(ai[col], ai.pred); chi2, pv, dof, _ = stats.chi2_contingency(ct); tests[f"recall differs by {col}"] = (chi2, dof, pv)
ct = pd.crosstab(p.domain, p.pred == p.label); chi2, pv, dof, _ = stats.chi2_contingency(ct); tests["accuracy differs by domain"] = (chi2, dof, pv)
pd.DataFrame(tests, index=["chi2", "dof", "p"]).T.round(4)

# %%
fig, ax = plt.subplots(1, 3, figsize=(19, 4.8))
dd = pd.DataFrame(dom).set_index("domain")
dd[["accuracy", "recall (AI caught)", "false-positive rate (human flagged)"]].plot.bar(ax=ax[0], rot=0); ax[0].set_ylim(0, 1); ax[0].set_title("Final ensemble by domain (test)")
r = rec.reset_index(); r = r[r.slice != "near-copy"]
sns.barplot(data=r, x="value", y="recall (AI caught)", hue="slice", ax=ax[1], dodge=False); ax[1].set_ylim(0, 1); ax[1].set_title("Share of AI texts caught, by generator and mode"); ax[1].set_xlabel("")
sns.boxplot(data=ai, x="generation_mode", y="final ensemble", hue="generator", ax=ax[2]); ax[2].axhline(0.5, color="red", ls="--")
ax[2].set_title("Ensemble P(AI) for AI texts"); ax[2].set_ylabel("P(AI)")
savefig("slices")

# %% [markdown]
# **Check for confounding.** Social media contains **only paraphrases** (mode_b); title-based texts (mode_a) exist only in news and Wikipedia. The generators also differ in how often they paraphrase closely. So the effects of domain, mode and generator overlap. Two checks separate them: recall within each generator × mode cell, and a **logistic regression of "AI text caught"** on all three factors together, which gives each one's effect *holding the others fixed*.

# %%
display(pd.crosstab([ai.generator], [ai.generation_mode], values=ai.pred, aggfunc="mean").round(3).assign(
    n_mode_b=pd.crosstab(ai.generator, ai.generation_mode)["mode_b"]))
import statsmodels.formula.api as smf
lr = smf.logit("pred ~ C(generator, Treatment('gpt-4o')) + C(domain, Treatment('news')) + C(generation_mode) + overlap",
               data=ai.assign(pred=ai.pred.astype(int))).fit(disp=0)
coef = pd.DataFrame({"odds ratio": np.exp(lr.params), "95% CI low": np.exp(lr.conf_int()[0]), "95% CI high": np.exp(lr.conf_int()[1]), "p": lr.pvalues})
coef.index = coef.index.str.replace(r"C\((\w+).*?\)\[T\.", r"\1 = ", regex=True).str.replace("]", "")
coef.drop("Intercept").round(3)

# %% [markdown]
# **Observation (where it works).**
# * **By domain** (χ² = 62.4, p < 0.001):
#   * news **94.0%** [91.6, 95.8], only 5.3% of human articles wrongly flagged;
#   * Wikipedia **90.4%**;
#   * social media **77.6%** [73.6, 81.2], with **19.3% of human posts wrongly flagged**.
#
#   This matches the development CV per domain (93 / 94 / 77%). Social media remains the weak spot, as expected from NB01–03: short, unpunctuated posts, and every AI post there is a paraphrase.
# * **By mode:** texts written from a title (mode_a) are caught **99.5%** of the time. Paraphrases (mode_b) are caught **80.9%** of the time. But the regression shows that what matters is the **overlap with the human original**, not the mode itself: the odds ratio is 0.005 per unit of overlap (p < 0.001), and once overlap is included, mode adds nothing (p = 0.17). **The more an AI text copies a human text, the more human it looks**, as it should.
# * **Near-copies** (14 AI texts with ≥ 0.8 word overlap, median 0.91): **0 of 14 caught**. These are essentially human texts with an "AI" label. No style-based detector can or should flag them, and they are reported separately as a known limit of the dataset.
# * **By generator, holding domain, mode and overlap fixed:** **GPT-4o is the hardest to detect.** Gemini 2.5 Pro texts have 3.7× higher odds of being caught [1.9, 7.1], and DeepSeek-V3 2.2× [1.2, 4.2]. Among paraphrases: Gemini 90.6%, DeepSeek 76.4%, GPT-4o 75.8%.
# * NB-SVM alone shows the same pattern; the ensemble's lower recall (−1.6 points) is spread over all generators.
#
# **Consequences for the app and the report.**
# * The app will **state its reliability per domain**: about 94% on news-style text, 90% on encyclopaedic text and 78% on social-media posts. It will also warn that the result for a social-media post is less certain.
# * The report will name the main limitation: a light paraphrase of a human text (especially by GPT-4o) is the hardest case. A near-copy cannot be detected by style at all.

# %% [markdown]
# ## Step 3 · Calibration: can the probability be taken at face value?
# The app shows "P(AI) = 0.83". That is only honest if, among texts scored about 0.83, roughly 83% really are AI. Checks:
# * a **reliability diagram** (10 equal-count bins);
# * the **expected calibration error (ECE)**: the average gap between predicted and observed rate;
# * the **Spiegelhalter z-test**: H0 = the probabilities are calibrated.
#
# NB-SVM's strong regularisation and the averaging in the vote both affect calibration, so the members are shown too.

# %%
def ece(y, p, bins=10):
    q = pd.qcut(p, bins, labels=False, duplicates="drop"); d = pd.DataFrame({"y": y, "p": p, "b": q}).groupby("b")
    return float((d.size() / len(y) * (d.p.mean() - d.y.mean()).abs()).sum())
def spiegelhalter(y, p):
    z = np.sum((y - p) * (1 - 2 * p)) / np.sqrt(np.sum((1 - 2 * p) ** 2 * p * (1 - p))); return z, 2 * stats.norm.sf(abs(z))

CAL = ["final ensemble", "member nbsvm_char", "member nbsvm_word", "member lightgbm_tuned", "logistic regression"]
cal = pd.DataFrame({n: {"ECE": ece(probs.label, probs[n]), "Brier": skm.brier_score_loss(probs.label, probs[n]),
                        "Spiegelhalter z": spiegelhalter(probs.label.values, probs[n].values)[0],
                        "p (H0: calibrated)": spiegelhalter(probs.label.values, probs[n].values)[1],
                        "mean confidence when correct": probs[n][(probs[n] >= .5) == probs.label].sub(.5).abs().add(.5).mean(),
                        "mean confidence when wrong": probs[n][(probs[n] >= .5) != probs.label].sub(.5).abs().add(.5).mean()} for n in CAL}).T
cal.round(4)

# %%
from sklearn.calibration import calibration_curve
fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
for n in CAL:
    fr, mp = calibration_curve(probs.label, probs[n], n_bins=10, strategy="quantile")
    ax[0].plot(mp, fr, "o-", label=f"{n} (ECE {cal.loc[n, 'ECE']:.3f})", lw=2.5 if n == "final ensemble" else 1, alpha=1 if n == "final ensemble" else .7)
ax[0].plot([0, 1], [0, 1], "k:"); ax[0].set(xlabel="predicted P(AI), bin mean", ylabel="observed share of AI texts", title="Reliability diagram, test set"); ax[0].legend(fontsize=8)
conf = probs["final ensemble"].sub(.5).abs().add(.5); ok = (probs["final ensemble"] >= .5) == probs.label
ax[1].hist([conf[ok], conf[~ok]], bins=20, stacked=True, label=["correct", "wrong"], color=["tab:green", "tab:red"])
ax[1].set(xlabel="confidence of the final ensemble (max of P(AI), P(human))", ylabel="texts", title="Confidence of correct vs wrong predictions"); ax[1].legend()
savefig("calibration")

# %%
# accuracy when the model is confident: a basis for the app's "uncertain" band
band = pd.DataFrame({"confidence ≥": [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]})
band["share of texts"] = [(conf >= c).mean() for c in band["confidence ≥"]]
band["accuracy on those"] = [ok[conf >= c].mean() for c in band["confidence ≥"]]
band["share of errors kept"] = [(~ok & (conf >= c)).sum() / (~ok).sum() for c in band["confidence ≥"]]
band.round(3)

# %% [markdown]
# **Observation (calibration).**
# * The ensemble's probabilities are **close but not perfect**: ECE = 0.040 (on average 4 points between predicted and observed), and Spiegelhalter **rejects** perfect calibration (z = −4.2, p < 0.001).
# * The **negative z means under-confidence**: the vote's scores sit too close to 0.5. This is a known effect of averaging; the members disagree on hard texts, and the average pulls toward the middle. LightGBM alone is the opposite, **over-confident** (z = +7.3). Char NB-SVM and word NB-SVM alone are well calibrated (p = 0.64 and 0.15).
# * **Confidence is still very informative:** 48% of texts get confidence ≥ 0.9, and on those the ensemble is **98.5%** correct, keeping only 6% of all errors. Below 0.7 confidence (23% of texts), accuracy falls to about 65%.
#
# **Fix: Platt scaling, learned on development data only.** A one-feature logistic regression, P = σ(a · logit(vote) + b), is fitted on the **out-of-fold** ensemble scores from NB05's 10 × 5 CV (repeat 0, 7,644 texts, never trained on themselves). It is then applied unchanged to the test scores. This rescales the probabilities **without changing their order**, so accuracy at 0.5 may move slightly, while ROC-AUC stays exactly the same.

# %%
oof_dev = pd.concat([pd.read_csv(f) for f in sorted((CACHE / "05_rep10").glob("r0_k*.csv"))])
vote_dev = oof_dev[["nbsvm", "lightgbm_tuned", "word_nbsvm"]].mean(1).values
def lgt(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
platt = LogisticRegression(C=1e6).fit(lgt(vote_dev).reshape(-1, 1), oof_dev.y)
print(f"Platt scaling learned on {len(oof_dev):,} out-of-fold development scores: a = {platt.coef_[0, 0]:.3f}, b = {platt.intercept_[0]:+.3f}")
print("(a > 1 stretches the scores away from 0.5, as expected for an under-confident model)")
probs["final ensemble (calibrated)"] = platt.predict_proba(lgt(probs["final ensemble"].values).reshape(-1, 1))[:, 1]

cmp = pd.DataFrame({n: {"ECE": ece(probs.label, probs[n]), "Brier": skm.brier_score_loss(probs.label, probs[n]),
                        "log_loss": skm.log_loss(probs.label, probs[n]), "Spiegelhalter z": spiegelhalter(probs.label.values, probs[n].values)[0],
                        "p (H0: calibrated)": spiegelhalter(probs.label.values, probs[n].values)[1],
                        "accuracy @0.5": ((probs[n] >= .5) == probs.label).mean(), "ROC_AUC": skm.roc_auc_score(probs.label, probs[n])}
                    for n in ["final ensemble", "final ensemble (calibrated)", "member nbsvm_char"]}).T
cmp.round(4)

# %%
fig, ax = plt.subplots(figsize=(7, 6))
for n, st in [("final ensemble", "o--"), ("final ensemble (calibrated)", "o-")]:
    fr, mp = calibration_curve(probs.label, probs[n], n_bins=10, strategy="quantile"); ax.plot(mp, fr, st, label=f"{n} (ECE {cmp.loc[n, 'ECE']:.3f})")
ax.plot([0, 1], [0, 1], "k:"); ax.set(xlabel="predicted P(AI)", ylabel="observed share of AI", title="Before and after Platt scaling (test set)"); ax.legend()
savefig("calibration_platt")

# %% [markdown]
# **Observation (after Platt scaling).** Learned on development data only (a = 1.30, b = −0.04), the rescaling **fixes the calibration on the unseen test set**:
# * ECE 0.040 → **0.022**;
# * the Spiegelhalter test no longer rejects calibration (z = −0.33, **p = 0.74**);
# * Brier 0.0902 → 0.0885 and log loss 0.291 → 0.284 both improve;
# * ROC-AUC is unchanged (0.951), as expected for an order-preserving rescaling;
# * accuracy at 0.5 moves from 87.41% to **87.63%** (3 more texts right), now level with char NB-SVM (87.56%). That is a tie, not a win.
#
# ## ✅ Decision: the deployed model = soft-vote ensemble + Platt scaling (a = 1.30, b = −0.04, fitted on development OOF scores)
# * The probability shown in the app is now **honest**: "P(AI) = 0.80" means about 80% of such texts are AI-written.
# * The confidence bands above become the app's guidance: **confidence ≥ 0.9 → "very likely"** (98.5% accurate); **below 0.7 → "uncertain, do not act on this alone"**.

# %% [markdown]
# ## Step 4 · Residual and error analysis
# For a classifier the **residual** is `label − P(AI)` (calibrated): 0 = perfect; near +1 = an AI text the model thought human (missed AI); near −1 = a human text the model thought AI (false accusation).
# 1. Do the residuals depend on **text length**, **overlap with the human original** or **domain**? A good model has residuals centred on 0 everywhere; a trend means a systematic weakness.
# 2. How do **errors differ from correct predictions** in their style features (NB02)? Mann–Whitney tests, Holm-adjusted.
# 3. Do the **members disagree** on the errors? If so, the errors are genuinely ambiguous texts rather than a blind spot of one model.

# %%
from src.style import StyleFeatures, FEATURES
P = probs.assign(p=probs["final ensemble (calibrated)"], text=test.text, clean=test.clean, overlap=p.overlap.values)
P["resid"] = P.label - P.p; P["words"] = P.clean.str.split().map(len); P["wrong"] = (P.p >= .5) != P.label
P["error type"] = np.select([P.wrong & (P.label == 0), P.wrong & (P.label == 1)], ["false accusation (human → AI)", "missed AI (AI → human)"], "correct")
print(P["error type"].value_counts().to_string()); print()
print(P.groupby("domain")["error type"].value_counts().unstack(fill_value=0))

fig, ax = plt.subplots(1, 3, figsize=(19, 5))
for a, (x, lab) in zip(ax[:2], [("words", "text length (words, after truncation to 500)"), ("overlap", "AI texts: word overlap with the human original")]):
    d = P if x == "words" else P[P.label == 1]
    sns.scatterplot(data=d, x=x, y="resid", hue="domain", alpha=.35, s=14, ax=a)
    sns.regplot(data=d, x=x, y="resid", lowess=True, scatter=False, ax=a, color="black"); a.axhline(0, color="red", ls="--")
    a.set(xlabel=lab, ylabel="residual = label − P(AI)", xscale="log" if x == "words" else "linear")
ax[0].set_title("Residuals vs length (black: LOWESS trend)"); ax[1].set_title("Residuals vs overlap (AI texts)")
sns.boxplot(data=P, x="domain", y="resid", hue="label", ax=ax[2]); ax[2].axhline(0, color="red", ls="--"); ax[2].set_title("Residuals by domain and true class (0 = human, 1 = AI)")
savefig("residuals")

# %%
# residual trend tests: Spearman correlation of |residual| with length (all texts, per domain) and with overlap (AI texts)
rt = [{"test": "|residual| vs length, all", **dict(zip(["rho", "p"], stats.spearmanr(P.words, P.resid.abs())))}]
rt += [{"test": f"|residual| vs length, {d}", **dict(zip(["rho", "p"], stats.spearmanr(q.words, q.resid.abs())))} for d, q in P.groupby("domain")]
rt += [{"test": "residual vs overlap, AI texts", **dict(zip(["rho", "p"], stats.spearmanr(P[P.label == 1].overlap, P[P.label == 1].resid)))}]
pd.DataFrame(rt).set_index("test").round(4)

# %%
S = pd.DataFrame(StyleFeatures().transform(P.clean), columns=FEATURES, index=P.index)
rows = []
for cls, name in [(0, "human texts: falsely accused vs correctly cleared"), (1, "AI texts: missed vs caught")]:
    m = P.label == cls
    for ftr in FEATURES:
        a, b = S.loc[m & P.wrong, ftr], S.loc[m & ~P.wrong, ftr]
        rows.append({"group": name, "feature": ftr, "median wrong": a.median(), "median correct": b.median(),
                     "p": stats.mannwhitneyu(a, b).pvalue, "effect r": 1 - 2 * stats.mannwhitneyu(a, b).statistic / (len(a) * len(b))})
err = pd.DataFrame(rows)
from statsmodels.stats.multitest import multipletests
err["p_holm"] = err.groupby("group").p.transform(lambda s: multipletests(s, method="holm")[1])
err[err.p_holm < 0.05].set_index(["group", "feature"]).round(4)

# %%
mem = ["member nbsvm_char", "member nbsvm_word", "member lightgbm_tuned"]
votes = (P[mem] >= .5).astype(int); P["members agreeing with truth"] = (votes.values == P.label.values[:, None]).sum(1)
pd.crosstab(P["error type"], P["members agreeing with truth"], margins=True)

# %%
# accuracy by text length: the basis for the app's short-text warning
P["length band"] = pd.cut(P.words, [0, 25, 50, 100, 200, 500], labels=["≤ 25", "26–50", "51–100", "101–200", "201–500"])
lb = P.groupby("length band", observed=True).agg(texts=("wrong", "size"), accuracy=("wrong", lambda w: 1 - w.mean()),
                                                 social_media_share=("domain", lambda d: (d == "social_media").mean()))
lb["95% CI"] = [f"[{wilson((1 - q.wrong).sum(), len(q))[0]:.3f}, {wilson((1 - q.wrong).sum(), len(q))[1]:.3f}]" for _, q in P.groupby("length band", observed=True)]
lb.round(3)

# %% [markdown]
# **Observation (residuals and errors).**
# * **167 errors out of 1,350**: 94 missed AI texts and 73 false accusations of human writers. **100 of the 167 (60%) are social-media posts**, although social media is only 34% of the test set.
# * **Residuals shrink with length.** |residual| vs words: Spearman ρ = −0.51 overall, and still ρ = −0.19 to −0.29 **within each domain** (all p < 0.001), so length matters on its own, not only through social media.
#   * Accuracy is **77.6%** for texts of ≤ 25 words, 81.7% for 26–50 words, and **91–92%** from 51 words up (flat after that).
#   * Short texts and social media overlap almost completely (all texts ≤ 25 words are social media).
# * **Residuals grow with copying:** for AI texts, the residual rises with the overlap with the human original (ρ = +0.44, p < 0.001). Close paraphrases look human (Step 2).
# * **What the errors look like** (Mann–Whitney, Holm-adjusted; effect r > 0 means lower in the errors):
#   * Both kinds of error are **short, single-"sentence", unpunctuated texts**: median 1 sentence vs 5–6, punctuation 0 vs ~1.2%, burstiness 0 (it cannot be measured without sentences), r = 0.22–0.36. With no rhythm or punctuation, the model has only word and character choice to go on.
#   * **Falsely accused humans write "cleanly":** fewer non-standard spellings (r = 0.22), no digits (r = 0.28) and a slightly richer vocabulary (MATTR 0.93 vs 0.90). NB02 found these are the marks of AI text, so these human writers genuinely resemble AI style.
#   * **Missed AI texts contain more non-standard spellings** (r = −0.13): AI text that happens to look like everyday human writing.
# * **Members on the errors:** for 85 of the 167 errors (51%), **all three members were wrong**. These are genuinely ambiguous texts, not a blind spot of one model; no combination of these models could fix them. On the other 82, the members disagreed. On correct predictions they agree 86% of the time (1,014 / 1,183).
#
# **Consequences.**
# * **App:** warn when a text has **fewer than 50 words** ("short texts are detected about 10–15 points less accurately"). Show member **disagreement** as an extra "uncertain" signal.
# * **Report (limitations):** the detector reads *style*. A careful human writer with standard spelling can be flagged, and an AI text close to a human original can pass. **The output is evidence for a human to weigh, not proof.**

# %% [markdown]
# ## Step 5 · Robustness
# The test set comes from the same generators and domains as the training data. Real use will not. Four stress tests, all with the **fixed final model** (vote + Platt scaling):
# * **(a) Unseen AI generator:** retrain without one generator's AI texts in the development data. Then measure how many of that generator's **test** AI texts are still caught, and the false-accusation rate on all test human texts.
# * **(b) Unseen domain:** retrain without one domain (both classes), then test on that domain.
# * **(c) Controlled length:** cut the **same** test texts to their first 25 / 50 / 100 words. This separates the length effect from the domain effect (Step 4).
# * **(d) Spelling attack:** NB02 found that humans use non-standard spellings (සදහා for සඳහා, කල for කළ …) far more often. If the model leaned on that cue, an AI user could evade it by swapping a few spellings. So the five standard forms in **AI** test texts are replaced by their non-standard forms, and the reverse is done to **human** texts.

# %%
f_rob = CACHE / "06_robustness.csv"
if f_rob.exists():
    rob = pd.read_csv(f_rob)
else:
    rows = []; ylab = dev.label.values
    for g in ["gpt-4o", "gemini-2.5-pro", "deepseek-v3"]:
        # drop generator g's AI texts AND their human twins, so the training data stays balanced (1 human : 1 AI)
        gpairs = set((dev.domain + "|" + dev.source_id)[(dev.label == 1) & (dev.generator == g)])
        keep = ~(dev.domain + "|" + dev.source_id).isin(gpairs).values
        t0 = time.time(); m = make_final().fit(dev.clean[keep], ylab[keep]); pp = calibrate(m.predict_proba(test.clean)[:, 1])
        tg, th = ((test.label == 1) & (test.generator == g)).values, (test.label == 0).values
        ref = probs["final ensemble (calibrated)"].values
        rows.append({"test": "unseen generator", "held out": g, "train texts": int(keep.sum()), "train AI share": ylab[keep].mean(),
                     "AI caught (held-out generator)": (pp[tg] >= .5).mean(), "humans falsely accused": (pp[th] >= .5).mean(),
                     "ROC_AUC (held-out AI vs humans)": skm.roc_auc_score(np.r_[np.ones(tg.sum()), np.zeros(th.sum())], np.r_[pp[tg], pp[th]]),
                     "in-distribution reference": (ref[tg] >= .5).mean(),
                     "in-distribution ROC_AUC": skm.roc_auc_score(np.r_[np.ones(tg.sum()), np.zeros(th.sum())], np.r_[ref[tg], ref[th]])})
        print(g, f"{time.time() - t0:.0f} s")
    for d in ["news", "social_media", "wikipedia"]:
        keep = (dev.domain != d).values
        m = make_final().fit(dev.clean[keep], ylab[keep]); pp = calibrate(m.predict_proba(test.clean)[:, 1]); td = (test.domain == d).values
        rows.append({"test": "unseen domain", "held out": d, "train texts": int(keep.sum()),
                     "accuracy (held-out domain)": ((pp[td] >= .5) == test.label.values[td]).mean(),
                     "AI caught (held-out generator)": np.nan, "ROC_AUC (held-out domain)": skm.roc_auc_score(test.label[td], pp[td]),
                     "in-distribution reference": ((probs["final ensemble (calibrated)"][td] >= .5) == test.label[td]).mean(),
                     "in-distribution ROC_AUC": skm.roc_auc_score(test.label[td], probs["final ensemble (calibrated)"][td])})
        print(d, "done")
    rob = pd.DataFrame(rows); rob.to_csv(f_rob, index=False)
rob.set_index(["test", "held out"]).dropna(axis=1, how="all").round(3)

# %% [markdown]
# ### (c) Controlled length and (d) spelling attack
# One final model, trained once on all development data, is reused for both (cached). The test texts are changed; the model is not.

# %%
import joblib
f_model = CACHE / "06_final_model.joblib"
if f_model.exists(): final = joblib.load(f_model)
else: final = make_final().fit(dev.clean, dev.label.values); joblib.dump(final, f_model)
def score(texts): return calibrate(final.predict_proba(pd.Series(list(texts)))[:, 1])
base = score(test.clean)
print(f"check: reloaded model reproduces the test accuracy: {((base >= .5) == test.label).mean():.4f}")

# %%
long_ = test.clean.str.split().map(len) > 100   # only texts that are long enough to be cut
L = []
for n in [25, 50, 100, None]:
    pp = base[long_] if n is None else score(test.clean[long_].map(lambda t: " ".join(t.split()[:n])))
    yy = test.label[long_].values
    L.append({"first N words": "full (101–500)" if n is None else n, "texts": int(long_.sum()), "accuracy": ((pp >= .5) == yy).mean(),
              "ROC_AUC": skm.roc_auc_score(yy, pp), "AI caught": (pp[yy == 1] >= .5).mean(), "humans falsely accused": (pp[yy == 0] >= .5).mean()})
pd.DataFrame(L).set_index("first N words").round(3)

# %%
from src.style import SPELLING_PAIRS
import re
def swap(t, mapping):
    return re.sub("|".join(map(re.escape, sorted(mapping, key=len, reverse=True))), lambda m: mapping[m.group(0)], t)
to_nonstd, to_std = SPELLING_PAIRS, {v: k for k, v in SPELLING_PAIRS.items()}
ai_m, hu_m = (test.label == 1).values, (test.label == 0).values
ai_att = test.clean[ai_m].map(lambda t: " ".join(swap(w, to_nonstd) if w in to_nonstd else w for w in t.split(" ")))
hu_att = test.clean[hu_m].map(lambda t: " ".join(swap(w, to_std) if w in to_std else w for w in t.split(" ")))
changed_ai, changed_hu = (ai_att != test.clean[ai_m]).values, (hu_att != test.clean[hu_m]).values
pa, ph = score(ai_att), score(hu_att)
att = pd.DataFrame([
    {"attack": "AI texts: standard → non-standard spelling", "texts changed": f"{changed_ai.sum()} / {ai_m.sum()}",
     "AI caught before (changed texts)": (base[ai_m][changed_ai] >= .5).mean(), "AI caught after": (pa[changed_ai] >= .5).mean(),
     "mean P(AI) before": base[ai_m][changed_ai].mean(), "mean P(AI) after": pa[changed_ai].mean(),
     "Wilcoxon p": stats.wilcoxon(base[ai_m][changed_ai], pa[changed_ai]).pvalue},
    {"attack": "human texts: non-standard → standard spelling", "texts changed": f"{changed_hu.sum()} / {hu_m.sum()}",
     "humans accused before (changed texts)": (base[hu_m][changed_hu] >= .5).mean(), "humans accused after": (ph[changed_hu] >= .5).mean(),
     "mean P(AI) before": base[hu_m][changed_hu].mean(), "mean P(AI) after": ph[changed_hu].mean(),
     "Wilcoxon p": stats.wilcoxon(base[hu_m][changed_hu], ph[changed_hu]).pvalue}]).set_index("attack")
att.T

# %% [markdown]
# **Observation (robustness).**
#
# **(a) Unseen AI generator: it generalises, with a moderate loss.** When retrained without one generator (and its human twins, so training stays balanced 1 : 1), the model still catches **74–85%** of that generator's test texts. It loses 7–8 points of recall, and ROC-AUC falls by 0.03–0.04 (to 0.89–0.95). False accusations of humans stay at the normal ~10–11%. GPT-4o remains the hardest (74%). So the model has learned **general traits of LLM-written Sinhala**, not just one model's habits: a new LLM would be caught somewhat less often, but far above chance.
#
# **(b) Unseen domain: it does not transfer to social media.**
# * Trained without news, it reaches 83.1% on news (ROC-AUC 0.93), against 94% when news is included.
# * Without Wikipedia: 76.2% (0.89), against 91%.
# * **Without social media: 52.0%, chance level** (ROC-AUC 0.71).
# * Formal written domains share enough style to partly transfer; short, unpunctuated posts are a different kind of text. (These retrainings also use ~2,500 fewer texts, which explains part of the loss.) **The model must be trained on the kind of text it is used on.**
#
# **(c) Controlled length: short excerpts of long texts cause false accusations.** The same 644 long test texts, cut to their first N words:
# * accuracy 91.3% (full) → 83.7% (100 words) → 78.0% (50 words) → 72.2% (25 words);
# * almost all of the loss is **false accusations of humans: 8% → 26% → 35% → 36%**, while AI recall stays high;
# * the opening lines of human news and Wikipedia articles are formal "lead" sentences that look like AI style.
#
# This confirms, with domain held fixed, that **short texts are unreliable**, and in the **harmful direction**.
#
# **(d) Spelling attack: a real weakness.** The attack swaps the 5 spelling pairs from NB02, on average only **2–3 words per text**:
# * AI texts written with the non-standard forms: **AI caught 91.0% → 61.8%**, mean P(AI) 0.87 → 0.59 (Wilcoxon p < 0.001);
# * human texts "corrected" to the standard forms: **humans falsely accused 0.7% → 10.7%**, mean P(AI) 0.04 → 0.13.
#
# Non-standard spelling is a **genuine** difference between the classes (NB02: humans 9–35%, AI 2–4%), but it is **cheap to fake**. A user who knows it can evade detection by changing a handful of words. A carefully spelled human text is more likely to be flagged.
#
# **Consequences.**
# * **App:** below 50 words, show **"too short to judge reliably"** instead of a verdict; 50–100 words, show a strong warning; social-media posts, show the lower reliability (78%). Never present the score as proof.
# * **Report (limitations):** state the spelling-attack result plainly. Style-based detection, by any classical or neural method, is evadable by deliberate editing. Spelling-normalised training is a possible mitigation, at the cost of a real signal; it is left as future work.
#
# ## NB06 summary
# | Question | Answer on the locked test set |
# |---|---|
# | How accurate is the final model? | **87.6%** [85.7, 89.1], F1 0.87, MCC 0.75, ROC-AUC **0.951**, calibrated (ECE 0.022) |
# | Is ML needed? | yes: **+25 points** over the strongest simple rule (62.2%), p < 0.001 |
# | Ensemble vs best single model? | significantly better in development (+1.04, 50 folds); on this 1,350-text test set equal accuracy, better probabilities (not significant) |
# | Where does it work? | news 94%, Wikipedia 90%, social media 78%; texts ≥ 51 words 91–92% |
# | Where does it fail? | short texts (false accusations), close paraphrases and near-copies, GPT-4o, unseen domains (social media), deliberate spelling changes |
# | Is the probability honest? | yes, after Platt scaling fitted on development data (Spiegelhalter p = 0.74) |
#
# **Next → NB07: explainable AI.** Exact per-n-gram and per-word contributions from both NB-SVM members, SHAP for LightGBM, and the link back to the style findings of NB02.
