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

from src.config import FIGURES_DIR, REPORTS_DIR, NORMALISATION, MAX_WORDS
from src.download import load_raw
from src.text import normalise, truncate
from src.models import make, make_final, tfidf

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
boot = {n: pd.DataFrame([all_metrics(probs.label.values[b], probs[n].values[b]) for b in BOOT]) for n in NAMES}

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
