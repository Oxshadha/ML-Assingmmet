# %% [markdown]
# # 05 · Model Selection: Which Classifier Detects AI-Written Sinhala Best?
#
# Representation fixed in NB03–04: remove artefacts and joiners → first 500 words → char 2–5 sublinear TF-IDF (L2, 75k features).
#
# ### Candidates and why
# | Family | Model | Why include it | In lectures? |
# |---|---|---|---|
# | **The gate: strongest simple method** | single style rule (best feature + threshold, chosen per training fold) | the ML must clearly beat this, or it isn't needed | – |
# | Baselines | majority class; logistic regression on style features only | floor and "no n-grams" reference | – |
# | Probabilistic | Multinomial NB, Complement NB | classic fast text classifiers | partly |
# | Linear | logistic regression, linear SVM (calibrated) | strong on sparse text | yes |
# | Instance-based | k-NN (cosine) | "nearest similar texts" | yes |
# | Single tree | decision tree | lecture baseline | yes |
# | **New** | **NB-SVM** (Wang & Manning 2012) | NB log-count-ratio weighting + linear model; a strong classical text classifier with exact per-n-gram weights | **no** |
# | Parallel ensemble | Random Forest | bagging | yes |
# | Sequential ensembles | XGBoost, LightGBM | boosting on sparse n-grams | XGB yes |
#
# ### Protocol, step by step
# 1. **Screening:** every model on the **same 5 source-grouped folds** (one repeat; boosting models are slow). Cost in seconds is reported as a practical criterion.
# 2. Top candidates: full **5 × 2** CV, Optuna tuning, voting and stacking ensembles, Friedman and Holm-corrected tests.
# 3. **Robustness:** unseen AI generator and unseen domain (leave-one-out).
# 4. Calibration and learning curve.

# %%
import sys, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from src.config import FIGURES_DIR, REPORTS_DIR, NORMALISATION, MAX_WORDS
from src.download import load_raw
from src.text import normalise, truncate
from src.evaluation import grouped_cv, compare, corrected_ttest
from src.models import make

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 190, "display.max_columns", 30)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"05_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

df = load_raw()
dev = df[df.split != "test"].reset_index(drop=True)
dev["clean"] = dev.text.map(lambda t: truncate(normalise(t, NORMALISATION), MAX_WORDS))
y, groups, domains = dev.label.values, (dev.domain + "|" + dev.source_id).values, dev.domain.values
CACHE = REPORTS_DIR / "cache"; CACHE.mkdir(parents=True, exist_ok=True)

def cached_cv(key, builder, **kw):
    f = CACHE / f"05_{key}.csv"
    if f.exists(): return pd.read_csv(f)
    t0 = time.time(); r = grouped_cv(builder, dev.clean, y, groups, domains, **kw)
    r["sec_per_fit"] = (time.time() - t0) / len(r); r.to_csv(f, index=False); return r

def table(res):
    return pd.DataFrame({k: {"accuracy": v.accuracy.mean(), "sd": v.accuracy.std(), "macro_F1": v.macro_F1.mean(), "ROC_AUC": v.ROC_AUC.mean(),
                             "acc news": v.acc_news.mean(), "acc social": v.acc_social_media.mean(), "acc wiki": v.acc_wikipedia.mean(),
                             "sec/fit": v.sec_per_fit.iloc[0]} for k, v in res.items()}).T.sort_values("accuracy", ascending=False)

# %% [markdown]
# ## Step 1 · Screening on 5 identical grouped folds

# %%
SCREEN = ["majority", "single_rule", "style_logreg", "multinomial_nb", "complement_nb", "knn", "decision_tree",
          "logreg", "linear_svm", "nbsvm", "random_forest", "lightgbm", "xgboost"]
screen = {m: cached_cv(f"screen_{m}", lambda m=m: make(m), n_repeats=1) for m in SCREEN}
screen_tab = table(screen); screen_tab.round(4)

# %%
long = pd.concat([r.assign(model=k) for k, r in screen.items()])
order = screen_tab.index
fig, ax = plt.subplots(1, 2, figsize=(18, 6), gridspec_kw={"width_ratios": [2, 1]})
sns.boxplot(data=long, y="model", x="accuracy", order=order, ax=ax[0], color="tab:cyan"); ax[0].axvline(0.5, color="grey", ls=":")
ax[0].set_title("Screening: accuracy on 5 source-grouped folds")
ax[1].barh(order[::-1], screen_tab.loc[order[::-1], "sec/fit"], color="tab:orange"); ax[1].set_xscale("log"); ax[1].set_title("Cost: seconds per fit (log scale)"); ax[1].set_yticklabels([])
savefig("screening")

# %% [markdown]
# **Observation (screening).**
# * **The gate is passed by a wide margin.** The best single style rule reaches **63.2%** accuracy (ROC-AUC 0.60), and it fails completely on social media (50%, a coin flip). Every n-gram model beats it: logistic regression by **+23 points**, LightGBM by **+23.4**. So ML is clearly needed here; no one-line rule does the job.
# * **Top group:** LightGBM 86.7%, logistic regression 86.3%, XGBoost 85.3%. LightGBM has the best ROC-AUC (0.948) but costs **~250 s per fit, 18× logistic regression** (14 s).
# * **NB-SVM came 5th (83.2%), not 1st as in the quick non-grouped smoke test (83.6%).** It loses mostly on social media (68.0% vs 74.4% for logistic regression). Its log-count ratio is computed on sublinear TF-IDF values with default settings; Wang & Manning use binarised counts and tune α and C. So it is untuned, not ruled out.
# * Naive Bayes (75–76%), the decision tree (73%), k-NN (72%) and style-only logistic regression (70.5%) are far behind.
# * Social media is the hardest domain for every model (59–74%), which agrees with NB01–03: short, unpunctuated texts.
#
# Five folds give little statistical power, so the next cell tests the differences before anything is dropped.

# %%
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); m = len(p)
    adj[o] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o])); return adj

rows = []
for ref in ["single_rule", "lightgbm"]:
    c = compare({k: v for k, v in screen.items() if k != "majority"}, reference=ref).drop(ref)
    c["p_holm"] = holm(c.p_corrected); c["reference"] = ref; rows.append(c[["reference", "accuracy", "diff_vs_ref", "p_corrected", "p_holm"]])
tests = pd.concat(rows); tests.round(4)

# %%
acc = pd.DataFrame({k: v.accuracy.values for k, v in screen.items() if k != "majority"})
chi2, p_fried = stats.friedmanchisquare(*[acc[c] for c in acc])
print(f"Friedman test over {acc.shape[1]} models x {acc.shape[0]} folds: chi2 = {chi2:.1f}, p = {p_fried:.2e}")
print("Mean rank (1 = best):"); print(acc.rank(axis=1, ascending=False).mean().sort_values().round(2).to_string())

# %% [markdown]
# **Observation (tests).** Friedman: the 12 models clearly differ (χ² = 54.3, p = 1e-7). Against the gate, **every model is significantly better** (Holm p ≤ 0.001). Against the leader LightGBM (Nadeau–Bengio corrected t-test, Holm-adjusted):
# * logistic regression: −0.4 pt, p = 0.30 → **tied**;
# * XGBoost, linear SVM, NB-SVM: −1.4 to −3.5 pts, p_holm = 0.065 → not significant with 5 folds, but lower;
# * Random Forest, both NB, the tree, k-NN and the style models: **significantly worse** (p_holm ≤ 0.005).
#
# **Decision.**
# * **Drop:** Random Forest, Multinomial/Complement NB, decision tree, k-NN, style-only logistic regression. They are significantly worse than the leader, and none is cheaper than logistic regression in a way that matters.
# * **Drop XGBoost from tuning:** it is lower than LightGBM in every domain and costs twice as much (494 s vs 252 s per fit). It stays in the table as the lecture boosting reference.
# * **Shortlist for tuning:** logistic regression, linear SVM, NB-SVM (all ~14 s per fit) and LightGBM (the leader, but slow).
#
# ## Step 2 · Hyper-parameter tuning (Optuna, TPE sampler)
# **How tuning avoids fooling ourselves.**
# * Tuning uses the **same 5 grouped folds as the screening** (seed 0). The representation is fixed by NB04, so each fold's TF-IDF matrix is built **once, on that fold's training part only**, and reused by every trial. This is fast and has no leakage.
# * Picking the best of many trials on the same folds is optimistic. So the tuned models are then **re-evaluated on fresh 5 × 2 folds (different seeds)**. Only that confirmation result is used to compare models.
# * The test set stays locked until NB06.

# %%
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
import optuna
from src.models import tfidf, NBSVM
optuna.logging.set_verbosity(optuna.logging.WARNING)

def fold_matrices(seed):
    out = []
    for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(dev.clean, y, groups):
        v = tfidf(dtype=np.float32); out.append((v.fit_transform(dev.clean.iloc[tr]), v.transform(dev.clean.iloc[va]), tr, va))
    return out

t0 = time.time(); FOLDS = fold_matrices(seed=0)
print(f"5 fold matrices built in {time.time() - t0:.0f} s; train shape {FOLDS[0][0].shape}, "
      f"memory {sum(a.data.nbytes + b.data.nbytes for a, b, *_ in FOLDS) / 1e9:.2f} GB")

def cv_acc(build):
    return float(np.mean([( (build().fit(Xtr, y[tr]).predict_proba(Xva)[:, 1] >= 0.5) == y[va]).mean() for Xtr, Xva, tr, va in FOLDS]))

# %%
SPACES = {
    "logreg":     lambda t: (lambda: LogisticRegression(C=t.suggest_float("C", 0.1, 200, log=True), max_iter=5000)),
    "linear_svm": lambda t: (lambda: CalibratedClassifierCV(LinearSVC(C=t.suggest_float("C", 0.01, 10, log=True)), cv=3)),
    "nbsvm":      lambda t: (lambda: NBSVM(alpha=t.suggest_float("alpha", 0.01, 10, log=True), C=t.suggest_float("C", 0.1, 200, log=True),
                                           binarize=t.suggest_categorical("binarize", [False, True]))),
}
def tune(name, n_trials):
    f = CACHE / f"05_optuna_{name}.csv"
    if f.exists(): return pd.read_csv(f)
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    st.optimize(lambda t: cv_acc(SPACES[name](t)), n_trials=n_trials)
    d = st.trials_dataframe(); d.to_csv(f, index=False); return d

trials = {m: tune(m, 30) for m in SPACES}
best = pd.DataFrame({m: {"screen acc (defaults)": screen[m].accuracy.mean(), "tuned acc (same folds)": d.value.max(),
                         **{c.replace("params_", ""): d.loc[d.value.idxmax(), c] for c in d if c.startswith("params_")}}
                     for m, d in trials.items()}).T
best

# %% [markdown]
# **Observation.** Tuning lifts logistic regression only slightly (86.3 → 86.4%, best C ≈ 11) and the linear SVM a little (84.3 → 84.9%). **NB-SVM gains 3.9 points (83.2 → 87.1%)** with binarised features (as in Wang & Manning's original), a small smoothing α ≈ 0.05 and strong regularisation C ≈ 0.10.
#
# **But C = 0.103 sits on the lower edge of the search range (0.1)**, so the true optimum may lie outside it. The search plots below show this, and a second study widens the range before anything is concluded.

# %%
d = trials["nbsvm"]; fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
for a, p in zip(ax, ["params_C", "params_alpha"]):
    sns.scatterplot(data=d, x=p, y="value", hue="params_binarize", ax=a); a.set_xscale("log"); a.set_title(f"NB-SVM trials: accuracy vs {p[7:]}")
for m, dd in trials.items(): ax[2].plot(dd.value.cummax().values, label=m)
ax[2].set_title("Best accuracy so far vs trial"); ax[2].set_xlabel("trial"); ax[2].legend()
savefig("tuning_trace")

# %%
SPACES["nbsvm_wide"] = lambda t: (lambda: NBSVM(alpha=t.suggest_float("alpha", 0.001, 1, log=True), C=t.suggest_float("C", 0.002, 1, log=True), binarize=True))
trials["nbsvm_wide"] = tune("nbsvm_wide", 30)
d = trials["nbsvm_wide"]; print("best:", round(d.value.max(), 4), d.loc[d.value.idxmax(), ["params_C", "params_alpha"]].to_dict())
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for a, p in zip(ax, ["params_C", "params_alpha"]):
    sns.scatterplot(data=d, x=p, y="value", ax=a); a.set_xscale("log"); a.set_title(f"NB-SVM (binarised), wider range: accuracy vs {p[7:]}")
savefig("tuning_nbsvm_wide")

# %%
d.sort_values("value", ascending=False)[["value", "params_C", "params_alpha"]].head(8).round(4)

# %% [markdown]
# **Observation.** With the wider range the best C is **≈ 0.08–0.10, inside the range**, so the earlier edge was close to the real optimum. Accuracy forms a **plateau around 87.0–87.1%** for C between 0.07 and 0.24. α hardly matters (0.16 to 0.94 give the same accuracy). **Binarised features win clearly** (first study), which agrees with Wang & Manning: presence of an n-gram matters more than how often it occurs.
#
# **Decision.** NB-SVM: binarize = True, C = 0.1 and α = 0.5 (round values in the middle of the plateau, not the single luckiest trial). Logistic regression: C = 11. Linear SVM is dropped: it is the weakest of the three linear models even after tuning (84.9%).
#
# **Model set from here on (kept small on purpose):**
# | Role | Model |
# |---|---|
# | **Main model (not in lectures)** | **NB-SVM** |
# | Lecture comparison, linear | logistic regression |
# | Lecture comparison, boosting | LightGBM (screening defaults; each fit takes ~4 min, so it is not tuned) |
# | Gate | single style rule |
#
# ## Step 3 · Confirmation on fresh folds
# The settings above were chosen on the seed-0 folds. To remove that selection optimism, all four are re-scored on **new 5 × 2 grouped folds (seeds 100, 101)**. Only these results are used for the final comparison.

# %%
FINAL = {"nbsvm":       lambda: make("nbsvm", alpha=0.5, C=0.1, binarize=True),
         "logreg":      lambda: make("logreg", C=11.0),
         "lightgbm":    lambda: make("lightgbm"),
         "single_rule": lambda: make("single_rule")}
confirm = {k: cached_cv(f"confirm_{k}", b, n_repeats=2, seed=100) for k, b in FINAL.items()}
table(confirm).round(4)

# %%
c = compare(confirm, reference="nbsvm").drop("nbsvm"); c["p_holm"] = holm(c.p_corrected)
c[["accuracy", "diff_vs_ref", "p_corrected", "p_holm"]].round(4)

# %%
long = pd.concat([r.assign(model=k) for k, r in confirm.items()])
fig, ax = plt.subplots(1, 2, figsize=(16, 5))
sns.boxplot(data=long, x="model", y="accuracy", order=table(confirm).index, ax=ax[0], color="tab:cyan"); ax[0].set_title("Fresh 5 x 2 folds: accuracy")
dl = long.melt(id_vars="model", value_vars=["acc_news", "acc_social_media", "acc_wikipedia"], var_name="domain", value_name="acc")
sns.barplot(data=dl, x="domain", y="acc", hue="model", hue_order=table(confirm).index, ax=ax[1], errorbar="sd"); ax[1].set_ylim(0.4, 1); ax[1].set_title("Accuracy by domain")
savefig("confirmation")

# %% [markdown]
# **Observation (fresh folds).** The tuned NB-SVM scores **86.8%** on new folds, down from 87.1% on the tuning folds. That 0.3-point drop is the selection optimism, now removed.
# * NB-SVM and LightGBM are **tied**: 86.8% vs 86.8%, ROC-AUC 0.947 vs 0.947, same accuracy in every domain, p_holm = 0.93. **NB-SVM is 11× cheaper** (12 s vs 135 s per fit).
# * Logistic regression is 0.6 points lower, not significant (p_holm = 0.93), with a lower ROC-AUC (0.940).
# * All three beat the gate by **~23 points** (p_holm < 0.001).
#
# **Decision.** NB-SVM is the single model to beat. It matches the best lecture model at a fraction of the cost and keeps exact per-n-gram explanations.
#
# ## Step 4 · Can an ensemble beat NB-SVM?
# | Family | Tested where | Expectation |
# |---|---|---|
# | Parallel (bagging) | Random Forest in screening: significantly worse; **bagged NB-SVM** below | low: NB-SVM's fold-to-fold spread is already small |
# | Sequential (boosting) | LightGBM, XGBoost in screening and above | tied with NB-SVM |
# | Hybrid (**soft voting, stacking**) | below | only helps if the members make **different** errors |
#
# **Method, with no leakage and no extra slow refits.** On the fresh seed-100/101 folds, each member is trained once per fold on the same TF-IDF matrix (built on that fold's training part), and its **out-of-fold probabilities** are saved.
# * **Soft voting** averages them. Nothing is learned from the held-out fold.
# * **Stacking:** a logistic-regression meta-learner is trained on the out-of-fold probabilities of the **other** 4 folds and applied to the held-out fold. It never sees its own fold.
#
# First we measure whether the members' errors differ at all.

# %%
from sklearn.ensemble import BaggingClassifier
from lightgbm import LGBMClassifier

MEMBERS = {"nbsvm":    lambda: NBSVM(alpha=0.5, C=0.1, binarize=True),
           "logreg":   lambda: LogisticRegression(C=11.0, max_iter=5000),
           "lightgbm": lambda: make("lightgbm").steps[-1][1],
           "bagged_nbsvm": lambda: BaggingClassifier(NBSVM(alpha=0.5, C=0.1, binarize=True), n_estimators=25, max_samples=0.8,
                                                     random_state=42, n_jobs=1)}
f_oof = CACHE / "05_oof_seed100.csv"
if f_oof.exists():
    oof = pd.read_csv(f_oof)
else:
    rows = []
    for r in range(2):
        for k, (tr, va) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=100 + r).split(dev.clean, y, groups)):
            v = tfidf(dtype=np.float32); Xtr, Xva = v.fit_transform(dev.clean.iloc[tr]), v.transform(dev.clean.iloc[va])
            part = pd.DataFrame({"repeat": r, "fold": k, "idx": va, "y": y[va], "domain": domains[va]})
            for m, b in MEMBERS.items():
                t0 = time.time(); part[m] = b().fit(Xtr, y[tr]).predict_proba(Xva)[:, 1]; part[f"sec_{m}"] = time.time() - t0
            rows.append(part); print(f"repeat {r} fold {k} done")
    oof = pd.concat(rows, ignore_index=True); oof.to_csv(f_oof, index=False)

# sanity check: the shared-matrix members reproduce the confirmation accuracies
oof.assign(**{m: (oof[m] >= 0.5) == oof.y for m in MEMBERS}).groupby(["repeat", "fold"])[list(MEMBERS)].mean().mean().round(4)

# %%
wrong = pd.DataFrame({m: (oof[m] >= 0.5) != oof.y for m in ["nbsvm", "logreg", "lightgbm"]})
pairs = [("nbsvm", "logreg"), ("nbsvm", "lightgbm"), ("logreg", "lightgbm")]
div = pd.DataFrame([{"pair": f"{a} + {b}",
                     "both wrong": (wrong[a] & wrong[b]).mean(), "only one wrong (disagree)": (wrong[a] ^ wrong[b]).mean(),
                     "error correlation": np.corrcoef(wrong[a], wrong[b])[0, 1],
                     "prob. correlation": np.corrcoef(oof[a], oof[b])[0, 1]} for a, b in pairs]).set_index("pair")
div.round(4)

# %% [markdown]
# **Observation (members and diversity).**
# * The shared-matrix members reproduce the confirmation accuracies (NB-SVM 86.77% exactly, LightGBM 86.9% vs 86.8%), so the out-of-fold predictions are trustworthy.
# * **Bagged NB-SVM: 86.6%, slightly below a single NB-SVM (86.8%).** As expected, averaging resampled copies of a low-variance linear model adds nothing. **Bagging is rejected.**
# * The errors overlap only partly. NB-SVM and LightGBM are both wrong on 8.2% of texts and disagree on 10.0% (error correlation 0.56). A perfect combiner that always picked the right member would reach 1 − 8.2% = **91.8%**, so in principle there is room for a hybrid ensemble.
# * NB-SVM and logistic regression are the most alike (probability correlation 0.93), as expected for two linear models on the same features.

# %%
def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

ENS = {"vote nbsvm+lightgbm": ["nbsvm", "lightgbm"], "vote nbsvm+logreg": ["nbsvm", "logreg"],
       "vote all three": ["nbsvm", "logreg", "lightgbm"]}
STACK = {"stack nbsvm+lightgbm": ["nbsvm", "lightgbm"], "stack all three": ["nbsvm", "logreg", "lightgbm"]}
for name, cols in ENS.items(): oof[name] = oof[cols].mean(1)
meta_w = {}
for name, cols in STACK.items():
    oof[name] = np.nan
    for (r, k), part in oof.groupby(["repeat", "fold"]):
        train = oof[(oof.repeat == r) & (oof.fold != k)]       # out-of-fold predictions of the other 4 folds only
        meta = LogisticRegression().fit(logit(train[cols]), train.y)
        oof.loc[part.index, name] = meta.predict_proba(logit(part[cols]))[:, 1]
        meta_w.setdefault(name, []).append(meta.coef_[0])
    print(f"{name}: mean meta-learner weights", dict(zip(cols, np.mean(meta_w[name], 0).round(2))))

from sklearn.metrics import roc_auc_score
CANDS = ["nbsvm", "lightgbm", "logreg", "bagged_nbsvm", *ENS, *STACK]
per_fold = {c: pd.DataFrame([{"accuracy": ((p[c] >= 0.5) == p.y).mean(), "macro_F1": np.nan, "ROC_AUC": roc_auc_score(p.y, p[c]),
                              **{f"acc_{d}": ((q[c] >= 0.5) == q.y).mean() for d, q in p.groupby("domain")},
                              "n_train": len(oof) / 2 - len(p), "n_test": len(p)} for _, p in oof.groupby(["repeat", "fold"])])
            for c in CANDS}
ens = compare(per_fold, reference="nbsvm").drop(columns="macro_F1")
ens["p_holm"] = np.r_[np.nan, holm(ens.p_corrected.iloc[1:])]
ens.sort_values("accuracy", ascending=False).round(4)

# %%
o = ens.sort_values("accuracy").index
fig, ax = plt.subplots(1, 2, figsize=(16, 5))
lo = pd.concat([d.assign(model=k) for k, d in per_fold.items()])
sns.boxplot(data=lo, y="model", x="accuracy", order=o[::-1], ax=ax[0], color="tab:cyan")
ax[0].axvline(per_fold["nbsvm"].accuracy.mean(), color="red", ls="--", label="NB-SVM mean"); ax[0].legend(); ax[0].set_title("Ensembles vs NB-SVM (fresh 5 x 2 folds)")
gain = pd.DataFrame({c: per_fold[c].accuracy.values - per_fold["nbsvm"].accuracy.values for c in o if c != "nbsvm"})
sns.stripplot(data=gain, orient="h", order=[c for c in o[::-1] if c != "nbsvm"], ax=ax[1]); ax[1].axvline(0, color="red", ls="--")
ax[1].set_title("Per-fold accuracy gain over NB-SVM"); ax[1].set_yticklabels([])
savefig("ensembles")

# %% [markdown]
# The corrected t-test works on only 10 fold scores and is deliberately conservative. As a second line of evidence, **McNemar's test** compares NB-SVM and each ensemble **text by text** within each repeat (every text is predicted exactly once per repeat). We also count how many of the 10 folds show a gain.

# %%
from statsmodels.stats.contingency_tables import mcnemar
rows = []
for c in ["vote nbsvm+lightgbm", "vote all three", "stack all three"]:
    g = [((p[c] >= .5) == p.y).mean() - ((p.nbsvm >= .5) == p.y).mean() for _, p in oof.groupby(["repeat", "fold"])]
    row = {"model": c, "folds with gain": f"{sum(x > 0 for x in g)}/10"}
    for r in (0, 1):
        p = oof[oof.repeat == r]; a, b = (p.nbsvm >= .5) == p.y, (p[c] >= .5) == p.y
        row[f"repeat {r}: only ensemble right"] = int((~a & b).sum()); row[f"repeat {r}: only NB-SVM right"] = int((a & ~b).sum())
        row[f"repeat {r}: McNemar p"] = mcnemar(pd.crosstab(a, b).values, exact=False, correction=True).pvalue
    rows.append(row)
pd.DataFrame(rows).set_index("model").round(4)

# %% [markdown]
# **Observation (ensembles).**
# * **Every hybrid ensemble beats NB-SVM on average.** Stacking all three gets 87.8% (+1.0 pt), voting all three 87.7%, NB-SVM + LightGBM 87.6% (+0.8). ROC-AUC rises 0.947 → 0.954, and the gain shows in all three domains (social media +1.3 to +1.6 pts).
# * **The gain is small but consistent:** it appears in 9 of 10 folds, and McNemar is significant for all three in repeat 0 (p < 0.001) and for two of three in repeat 1 (stack all three p = 0.011, vote all three p = 0.017; vote NB-SVM + LightGBM p = 0.056).
# * **The strict test is not passed:** the Nadeau–Bengio corrected t-test, Holm-adjusted, gives p ≈ 0.41–0.46. McNemar ignores that the training sets overlap between folds, so it is too optimistic for this design. The corrected test is the one fixed in advance.
# * The stacking meta-learner gives roughly **equal weight** to each member (0.41/0.44; 0.31/0.35/0.35). It learns nothing beyond a plain average, so **stacking ≈ soft voting**, and voting is simpler.
# * NB-SVM + logistic regression gains only +0.4 (p = 1.0), as expected for two very similar linear models. Bagging loses 0.2.
#
# **Decision.**
# * **Rejected: bagging** (no gain); **stacking** (adds nothing over voting); **voting with logistic regression** (members too similar).
# * **Main model stays NB-SVM**, by the rule set before the test: an ensemble replaces it only if the gain passes the corrected, Holm-adjusted test. A gain of +0.8 to +1.0 points does not justify what the ensemble would cost:
#   * **11× the training time** (LightGBM inside);
#   * **losing exact explanations:** NB-SVM's score is a sum of per-n-gram contributions, which the app shows to the user; a vote with a 600-tree model is not.
# * **Kept as a secondary comparison: soft vote NB-SVM + LightGBM.** It is the simplest ensemble with the full gain. It is fixed now, before the test set is opened, and reported next to NB-SVM in NB06. This shows whether the small gain also appears on unseen data, without choosing the model on the test set.

# %% [markdown]
# ## Step 5 · Giving the ensemble a fair chance
# The ensemble gain (+0.8 to +1.0 pt, 9/10 folds) was consistent but not significant with 10 fold scores. Before any final verdict, two things in the comparison were **unfair to the ensemble** and are fixed here:
# 1. **LightGBM was never tuned** (screening defaults), while NB-SVM was. A weak member limits the ensemble.
# 2. **The members are similar**: all use the same character n-grams. Ensembles gain most from members that make *different* errors.
#
# Then, with the ensemble design **fixed in advance**, a more powerful test is run: **10 repeats of 5-fold grouped CV with the corrected t-test** (Bouckaert & Frank, 2004, recommend 10 repeats for this test). It uses new seeds, and it is reported as an extension, made because the 5 × 2 test was inconclusive.
#
# ### 5a · Tuning LightGBM
# Same seed-0 fold matrices as for the other models, but only the **first 3 of the 5 folds**: each LightGBM fit takes minutes, and LightGBM is only an ensemble member here, so a smaller budget (15 trials) is enough. Optuna's **median pruner** stops a trial early when its first folds are already below the median of earlier trials. Trials are saved to a small SQLite file after each one, so the study can resume after an interruption.

# %%
def lgbm(**p):
    return LGBMClassifier(subsample=0.8, subsample_freq=1, n_jobs=-1, random_state=42, verbose=-1, **p)

def lgbm_objective(t):
    p = dict(n_estimators=t.suggest_int("n_estimators", 300, 1500, step=100), learning_rate=t.suggest_float("learning_rate", 0.02, 0.2, log=True),
             num_leaves=t.suggest_int("num_leaves", 7, 127, log=True), colsample_bytree=t.suggest_float("colsample_bytree", 0.05, 0.5, log=True),
             min_child_samples=t.suggest_int("min_child_samples", 5, 60, log=True), reg_lambda=t.suggest_float("reg_lambda", 1e-3, 10, log=True))
    accs = []
    for k, (Xtr, Xva, tr, va) in enumerate(FOLDS[:3]):
        accs.append(((lgbm(**p).fit(Xtr, y[tr]).predict_proba(Xva)[:, 1] >= 0.5) == y[va]).mean())
        t.report(float(np.mean(accs)), k)
        if t.should_prune(): raise optuna.TrialPruned()
    return float(np.mean(accs))

f = CACHE / "05_optuna_lightgbm.csv"
if f.exists():
    lgb_trials = pd.read_csv(f)
else:
    st = optuna.create_study(study_name="lightgbm", storage=f"sqlite:///{CACHE / '05_optuna_lightgbm.db'}", load_if_exists=True,
                             direction="maximize", sampler=optuna.samplers.TPESampler(seed=42),
                             pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=1))
    if len(st.trials) == 0:   # first trial = screening defaults, as the reference
        st.enqueue_trial(dict(n_estimators=600, learning_rate=0.05, num_leaves=31, colsample_bytree=0.3, min_child_samples=20, reg_lambda=1e-3))
    for t in st.trials:   # a trial cut off by an interruption is marked failed, then the study resumes
        if t.state == optuna.trial.TrialState.RUNNING: st.tell(t.number, state=optuna.trial.TrialState.FAIL)
    t0 = time.time(); st.optimize(lgbm_objective, n_trials=15 - len([t for t in st.trials if t.state.is_finished()]))
    print(f"tuning took {(time.time() - t0) / 60:.0f} min")
    lgb_trials = st.trials_dataframe(); lgb_trials.to_csv(f, index=False)
done = lgb_trials[lgb_trials.state == "COMPLETE"].sort_values("value", ascending=False)
print(f"{len(done)} complete, {(lgb_trials.state == 'PRUNED').sum()} pruned; screening defaults (trial 0) = {lgb_trials.value.iloc[0]:.4f} on 3 folds")
done[["number", "value"] + [c for c in done if c.startswith("params_")]].head(8).round(4)

# %% [markdown]
# **Observation (LightGBM tuning, 15 trials, 207 min).** Tuning gains only **+0.2 to +0.3 points** on the 3 tuning folds: best 87.45% vs 87.14% for the screening defaults. The good settings agree with each other: **very low column sampling (7–11% of n-grams per tree)**, learning rate ≈ 0.04–0.05, ~10 texts per leaf and 800–1200 trees. Five weak trials were pruned early.
#
# **Decision.** Use **trial 12** (87.38%, 1.6 min per fit), not trial 4 (87.45%, 7.3 min per fit). The 0.07-point difference is far below the fold-to-fold spread (sd ≈ 0.7), and trial 12 is 4.5× faster. That matters for the 50-fit test that follows and for retraining the app's model. Tuned LightGBM: n_estimators 1200, learning_rate 0.045, num_leaves 23, colsample_bytree 0.10, min_child_samples 11, reg_lambda 0.026.

# %% [markdown]
# ### 5b · A more diverse member: a word-level model
# NB04 (after fixing the Sinhala word tokeniser) found word 1–2-grams at ~82–83%, about 4 points below characters, but helping where characters are weakest (social media). As a **separate** ensemble member it can add different errors without diluting the character model. It uses NB-SVM on binarised word 1–2-gram presence, tuned like the character NB-SVM (same seed-0 folds, 30 Optuna trials).

# %%
from sklearn.feature_extraction.text import TfidfVectorizer
from src.text import WORD_TOKEN
def word_vec():
    return TfidfVectorizer(analyzer="word", token_pattern=WORD_TOKEN, ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)
WFOLDS = []
for _, _, tr, va in FOLDS:
    v = word_vec(); WFOLDS.append((v.fit_transform(dev.clean.iloc[tr]), v.transform(dev.clean.iloc[va]), tr, va))
print(f"word vocabulary per fold ≈ {WFOLDS[0][0].shape[1]:,} word 1–2-grams")

def cv_acc_on(folds, build):
    return float(np.mean([((build().fit(Xtr, y[tr]).predict_proba(Xva)[:, 1] >= 0.5) == y[va]).mean() for Xtr, Xva, tr, va in folds]))
f = CACHE / "05_optuna_word_nbsvm.csv"
if f.exists():
    wtr = pd.read_csv(f)
else:
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    st.optimize(lambda t: cv_acc_on(WFOLDS, lambda: NBSVM(alpha=t.suggest_float("alpha", 0.01, 2, log=True),
                                                          C=t.suggest_float("C", 0.005, 10, log=True), binarize=True)), n_trials=30)
    wtr = st.trials_dataframe(); wtr.to_csv(f, index=False)
wtr.sort_values("value", ascending=False)[["value", "params_C", "params_alpha"]].head(6).round(4)

# %% [markdown]
# **Observation.** The word-level NB-SVM reaches **82.4%** (C ≈ 0.5, α ≈ 1; flat for α between 0.5 and 2), in line with NB04's word models and about 4–5 points below the character NB-SVM. **Settings:** C = 0.5, α = 1.0, binarised.
#
# ### 5c · The decisive test: 10 × 5-fold grouped CV, designs fixed in advance
# **Fixed before the test runs:**
# | Name | What it is |
# |---|---|
# | `nbsvm` (reference) | char NB-SVM (binarised, α 0.5, C 0.1) |
# | `lightgbm_tuned` | tuned LightGBM on char n-grams (trial 12) |
# | **E1** `vote nbsvm+lgbm` | average of the two probabilities |
# | **E2** `vote nbsvm+lgbm+word` | + word NB-SVM (word 1–2-grams, α 1.0, C 0.5) |
# | **E3** `stack all four` | logistic-regression meta-learner over char NB-SVM, LightGBM, word NB-SVM and the style-feature model, trained on the out-of-fold predictions of the other 4 folds in the same repeat |
#
# **Protocol:** 10 new repeats (seeds 200–209) × 5 source-grouped folds = **50 fold scores** per model. The Nadeau–Bengio corrected t-test with 10 repeats is the setting recommended by Bouckaert & Frank (2004). All 4 comparisons against `nbsvm` are Holm-adjusted. Each fold's predictions are saved as soon as they are made, so the run can resume.

# %%
from src.style import StyleFeatures
STYLE_ALL = StyleFeatures().transform(dev.clean)   # per-text values, no fitting involved
LGB_TUNED = dict(n_estimators=1200, learning_rate=0.045, num_leaves=23, colsample_bytree=0.10, min_child_samples=11, reg_lambda=0.026)
REP_DIR = CACHE / "05_rep10"; REP_DIR.mkdir(exist_ok=True)

def run_fold(r, k, tr, va):
    f = REP_DIR / f"r{r}_k{k}.csv"
    if f.exists(): return pd.read_csv(f)
    t0 = time.time(); part = pd.DataFrame({"repeat": r, "fold": k, "idx": va, "y": y[va], "domain": domains[va]})
    v = tfidf(dtype=np.float32); Xtr, Xva = v.fit_transform(dev.clean.iloc[tr]), v.transform(dev.clean.iloc[va])
    part["nbsvm"] = NBSVM(alpha=0.5, C=0.1, binarize=True).fit(Xtr, y[tr]).predict_proba(Xva)[:, 1]
    part["lightgbm_tuned"] = lgbm(**LGB_TUNED).fit(Xtr, y[tr]).predict_proba(Xva)[:, 1]
    w = word_vec(); Wtr, Wva = w.fit_transform(dev.clean.iloc[tr]), w.transform(dev.clean.iloc[va])
    part["word_nbsvm"] = NBSVM(alpha=1.0, C=0.5, binarize=True).fit(Wtr, y[tr]).predict_proba(Wva)[:, 1]
    part["style"] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(STYLE_ALL[tr], y[tr]).predict_proba(STYLE_ALL[va])[:, 1]
    part["sec"] = time.time() - t0; part.to_csv(f, index=False); return part

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
t0 = time.time(); parts = []
for r in range(10):
    for k, (tr, va) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=200 + r).split(dev.clean, y, groups)):
        parts.append(run_fold(r, k, tr, va))
rep = pd.concat(parts, ignore_index=True)
print(f"50 folds ready ({(time.time() - t0) / 60:.0f} min this run; mean {rep.groupby(['repeat', 'fold']).sec.first().mean():.0f} s per fold)")

# %%
rep["E1 vote nbsvm+lgbm"] = rep[["nbsvm", "lightgbm_tuned"]].mean(1)
rep["E2 vote nbsvm+lgbm+word"] = rep[["nbsvm", "lightgbm_tuned", "word_nbsvm"]].mean(1)
MEM4 = ["nbsvm", "lightgbm_tuned", "word_nbsvm", "style"]; rep["E3 stack all four"] = np.nan; w3 = []
for (r, k), part in rep.groupby(["repeat", "fold"]):
    train = rep[(rep.repeat == r) & (rep.fold != k)]
    meta = LogisticRegression().fit(logit(train[MEM4]), train.y); w3.append(meta.coef_[0])
    rep.loc[part.index, "E3 stack all four"] = meta.predict_proba(logit(part[MEM4]))[:, 1]
print("E3 mean meta-learner weights:", dict(zip(MEM4, np.mean(w3, 0).round(2))))

C10 = ["nbsvm", "lightgbm_tuned", "word_nbsvm", "style", "E1 vote nbsvm+lgbm", "E2 vote nbsvm+lgbm+word", "E3 stack all four"]
pf10 = {c: pd.DataFrame([{"accuracy": ((p[c] >= 0.5) == p.y).mean(), "macro_F1": np.nan, "ROC_AUC": roc_auc_score(p.y, p[c]),
                          **{f"acc_{d}": ((q[c] >= 0.5) == q.y).mean() for d, q in p.groupby("domain")},
                          "n_train": len(dev) - len(p), "n_test": len(p)} for _, p in rep.groupby(["repeat", "fold"])]) for c in C10}
res10 = compare(pf10, reference="nbsvm").drop(columns="macro_F1")
tested = ["lightgbm_tuned", "E1 vote nbsvm+lgbm", "E2 vote nbsvm+lgbm+word", "E3 stack all four"]
res10["p_holm"] = np.nan; res10.loc[tested, "p_holm"] = holm(res10.loc[tested, "p_corrected"])
res10["folds with gain"] = [np.nan if c == "nbsvm" else int((pf10[c].accuracy.values > pf10["nbsvm"].accuracy.values).sum()) for c in res10.index]
res10.sort_values("accuracy", ascending=False).round(4)

# %%
# head-to-head: does the word member matter (E2 vs E1), and does stacking beat plain voting (E3 vs E2)?
h2h = []
for a, b in [("E2 vote nbsvm+lgbm+word", "E1 vote nbsvm+lgbm"), ("E3 stack all four", "E2 vote nbsvm+lgbm+word")]:
    t, p = corrected_ttest(pf10[a].accuracy, pf10[b].accuracy, len(dev) * 0.8, len(dev) * 0.2)
    h2h.append({"comparison": f"{a}  vs  {b}", "diff": pf10[a].accuracy.mean() - pf10[b].accuracy.mean(),
                "folds a > b": int((pf10[a].accuracy.values > pf10[b].accuracy.values).sum()), "p_corrected": p})
pd.DataFrame(h2h).set_index("comparison").round(4)

# %%
fig, ax = plt.subplots(1, 2, figsize=(17, 5.5))
o10 = res10.sort_values("accuracy", ascending=False).index
sns.boxplot(data=pd.concat([d.assign(model=k) for k, d in pf10.items()]), y="model", x="accuracy", order=o10, ax=ax[0], color="tab:cyan")
ax[0].axvline(pf10["nbsvm"].accuracy.mean(), color="red", ls="--", label="NB-SVM mean"); ax[0].legend(); ax[0].set_title("10 x 5-fold grouped CV (50 folds), fresh seeds")
g10 = pd.DataFrame({c: pf10[c].accuracy.values - pf10["nbsvm"].accuracy.values for c in tested})
sns.stripplot(data=g10, orient="h", ax=ax[1], alpha=0.6); sns.pointplot(data=g10, orient="h", ax=ax[1], color="black", linestyle="none", errorbar=("ci", 95))
ax[1].axvline(0, color="red", ls="--"); ax[1].set_title("Per-fold accuracy gain over NB-SVM (dots) with mean and 95% CI")
savefig("ensembles_10x5")

# %% [markdown]
# **Observation (10 × 5-fold test, 50 fold scores, fresh seeds).**
# * **The three-member vote is significantly better than NB-SVM alone:** **87.95% vs 86.91% (+1.04 points)**, better in **47 of 50 folds**, Holm-adjusted corrected p = **0.012**. ROC-AUC 0.948 → 0.954. The gain shows in every domain: news +0.7, social media **+2.0**, Wikipedia +0.4.
# * The four-member stack is equally good (87.93%, p_holm = 0.008, best ROC-AUC 0.956). Head to head it ties the vote (−0.02 points, p = 0.90). The meta-learner spreads its weight over all four members (0.29 / 0.39 / 0.20 / 0.21) but gains nothing over a plain average.
# * The two-member vote E1 (+0.71, 43/50 folds) just misses significance (p_holm = 0.065). Adding the word member gives a further +0.33 (39/50 folds, p = 0.10). It is **diversity**: the word model is 4.7 points weaker on its own, yet it helps most on social media, the hardest domain.
# * Tuned LightGBM alone **ties** NB-SVM (86.89% vs 86.91%, 23/50 folds, p = 0.94), so the gain comes from **combining** models, not from boosting itself.
#
# **Why this result can be trusted.** The 10-repeat protocol was chosen because the 5 × 2 test was inconclusive. The ensembles were then **fixed before the test ran** and scored on **new seeds** (200–209). The corrected t-test accounts for overlapping training sets. All four comparisons are Holm-adjusted. The development data is shared with the earlier steps, so the locked test set in NB06 is the final, independent check.
#
# ## ✅ Final model decision
# **Main model: E2, a soft-voting hybrid ensemble.** It averages the probabilities of:
# 1. **character NB-SVM**: binarised char 2–5-grams, α 0.5, C 0.1 (*not in the lectures*);
# 2. **word NB-SVM**: binarised Sinhala-aware word 1–2-grams, α 1.0, C 0.5 (*not in the lectures*);
# 3. **tuned LightGBM** on char 2–5-grams (sequential boosting).
#
# | Why E2 | Evidence |
# |---|---|
# | significantly more accurate than the best single model | +1.04 points, 47/50 folds, p_holm = 0.012 |
# | simplest ensemble that passes the test | stacking ties it (p = 0.90) but adds a learned layer; E1 does not pass |
# | each member contributes something different | char patterns, word choice, non-linear n-gram combinations |
# | stays explainable | both NB-SVM members are linear: exact per-n-gram and per-word contributions. LightGBM is explained with SHAP (NB07) |
#
# **Compared with the gate:** the single style rule reaches 63.3%, so the chosen model is **+24.6 points** better.
#
# **Carried to NB06 (locked test set):** E2 as the main model; NB-SVM alone, tuned LightGBM, logistic regression and the single rule as references.
#
# ### NB05 summary
# | Step | Finding | Decision |
# |---|---|---|
# | 1 screening (13 models) | LightGBM 86.7 ≈ logreg 86.3 > XGBoost > SVM > NB-SVM (defaults) > RF ≫ NB, tree, k-NN; gate 63.2 | shortlist logreg, SVM, NB-SVM, LightGBM |
# | 2 tuning | NB-SVM +3.9 points with binarised features (87.1) | NB-SVM α 0.5, C 0.1 |
# | 3 fresh 5 × 2 | NB-SVM 86.8 = LightGBM 86.8 > logreg 86.2 | NB-SVM is the single model to beat |
# | 4 first ensembles | bagging −0.2; voting/stacking +0.8 to +1.0, not significant | inconclusive |
# | 5 fairer ensembles, 10 × 5 test | tuned LightGBM + Sinhala word member: vote +1.04, p_holm = 0.012 | **E2 soft vote = final model** |
