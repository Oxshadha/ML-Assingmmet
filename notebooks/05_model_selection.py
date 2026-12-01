# %% [markdown]
# # 05 · Model Selection: Which Architecture Detects ACs Best?
#
# Inputs: the 22 solar-robust features from NB04, one row per home, **training homes only** (1,135 homes, 198 with an AC).
#
# ### Candidate architectures
# | Family | How it works (simple words) | Candidates | In lectures? |
# |---|---|---|---|
# | Baseline | always predicts the AC rate (17.5%) | prior | – |
# | "Obvious" baseline | logistic regression on **average power only** | LogReg(mean kW) | yes |
# | Single model | one formula, one tree, or a distance rule | Logistic regression, Decision tree, RBF-SVM, k-NN | partly |
# | Parallel ensemble (bagging / voting) | many models trained independently, then averaged | Random Forest, soft voting | RF yes |
# | Sequential ensemble (boosting) | trees trained one after another, each correcting the last | XGBoost | yes |
# | **Glass-box boosting (GA²M)** | boosting run feature by feature, so the model is a **sum of one curve per feature** (+ a few pairs) that can be plotted and read | **EBM** | **no (new)** |
# | Stacking | a second model learns how to combine the others | Stack(EBM, XGB, RF) | no |
#
# **Why EBM is the main candidate:**
# * A utility must be able to explain *why* a home is flagged as an AC user.
# * NB02–04 showed that the signal is **physical and mostly additive** (night load, compressor runs, season), which is exactly what EBM's per-feature curves capture.
# * EBM's explanations are **exact**, not approximations.
#
# ### Protocol
# 1. **Screening:** default settings, stratified 5-fold × 3. Scores are reported on all homes and on **non-solar homes** (the honest measure from NB04).
# 2. **Class imbalance:** weighted vs unweighted training.
# 3. **Tuning:** Optuna on the strongest models, with an inner 3-fold CV.
# 4. **Re-tests flagged in NB03:** cleaner labels (drop homes whose AC status changed) and home-month rows.
# 5. **Final comparison:** tuned models + voting + stacking on the same folds; Friedman test, then Holm-corrected Nadeau–Bengio tests against EBM.
# 6. **Diagnostics:** learning curves, probability calibration.

# %%
import sys, json, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import optuna
from scipy import stats
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.multitest import multipletests

from src.config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, GROUP
from src.build_dataset import DATASET_FILE
from src.features import MODEL_FEATURES
from src.evaluation import repeated_cv, compare, corrected_ttest
from src import models as M

optuna.logging.set_verbosity(optuna.logging.WARNING)
sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 180, "display.max_columns", 30)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"05_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

D = pd.read_csv(DATASET_FILE)
TR = D[D.split == "train"].set_index(GROUP)
X, y = TR[MODEL_FEATURES], TR.has_ac.astype(int).values
nonsolar = (TR.exports_solar == 0).values
print(f"training homes {len(TR)} | AC {y.sum()} ({y.mean():.1%}) | non-solar homes {nonsolar.sum()} ({y[nonsolar].mean():.1%} AC)")

def cv(builder, **kw):
    t0 = time.time(); r = repeated_cv(builder, X, y, subgroup=nonsolar, **kw); r["sec_per_fit"] = (time.time() - t0) / len(r); return r

def table(results):
    rows = {k: {"ROC_AUC": v.ROC_AUC.mean(), "sd": v.ROC_AUC.std(), "ROC_AUC non-solar": v.ROC_AUC_sub.mean(),
                "PR_AUC": v.PR_AUC.mean(), "PR_AUC non-solar": v.PR_AUC_sub.mean(), "F1": v.F1.mean(), "MCC": v.MCC.mean(),
                "Brier": v.Brier.mean(), "sec/fit": v.sec_per_fit.iloc[0]} for k, v in results.items()}
    return pd.DataFrame(rows).T.sort_values("ROC_AUC", ascending=False)

def plot(results, title, name):
    long = pd.concat([r.assign(model=k) for k, r in results.items()])
    order = long.groupby("model").ROC_AUC.mean().sort_values(ascending=False).index
    fig, ax = plt.subplots(1, 2, figsize=(18, 0.5 * len(results) + 2), sharey=True)
    sns.boxplot(data=long, y="model", x="ROC_AUC", order=order, ax=ax[0], color="tab:cyan"); ax[0].set_title(f"{title}: ROC-AUC, all homes")
    sns.boxplot(data=long, y="model", x="ROC_AUC_sub", order=order, ax=ax[1], color="tab:orange"); ax[1].set_title("ROC-AUC, non-solar homes (honest)")
    savefig(name)

# %% [markdown]
# ## 1 · Screening with default settings

# %%
screen = {
    "Prior (no skill)": cv(M.make_prior),
    "LogReg on mean kW only": repeated_cv(M.make_logreg, X[["mean_kw"]], y, subgroup=nonsolar).assign(sec_per_fit=0),
    "Logistic regression": cv(M.make_logreg),
    "Decision tree (depth 4)": cv(M.make_tree),
    "k-NN (k = 25)": cv(M.make_knn),
    "RBF-SVM": cv(M.make_svm),
    "Random Forest": cv(M.make_rf),
    "XGBoost": cv(M.make_xgb),
    "EBM": cv(M.make_ebm),
}
screen_tab = table(screen); screen_tab.round(4)

# %%
plot(screen, "Screening", "screening")

# %% [markdown]
# **Observation (default settings).**
# * Every real model beats the prior (AUC 0.50) and the **"average power only" baseline** (0.79 overall, 0.73 on non-solar homes) by a wide margin.
# * **EBM is the strongest out of the box**: ROC-AUC **0.906**, non-solar **0.873**, PR-AUC 0.77 and the best Brier score (0.076). It is ahead of Random Forest (0.896) and XGBoost (0.893).
# * The **single decision tree** is the weakest real model (0.865), and its PR-AUC is far lower (0.64). One tree is too coarse, which is why ensembles exist.
# * **Logistic regression** is competitive overall (0.881) but drops more on non-solar homes (0.827). It needs the non-linear interplay of features that the tree-based models capture.
#
# **Decision:** tune EBM (main) and XGBoost (strongest lecture model) before drawing conclusions.


# %% [markdown]
# ## 2 · Class imbalance: weighting the rare AC homes
# Only 17.5% of homes have an AC. **Class weighting** makes each AC home count about 4.8× in training, so the model does not simply ignore the minority. It can help the decision boundary, but it distorts the predicted probabilities (they become too high), so we check both **ranking** (AUC) and **calibration** (Brier score).

# %%
imb = {"EBM unweighted": screen["EBM"], "EBM weighted": cv(lambda: M.make_ebm(weighted=True)),
       "XGBoost weighted": screen["XGBoost"], "XGBoost unweighted": cv(lambda: M.make_xgb(weighted=False))}
pd.concat([compare({k: imb[k] for k in ["EBM unweighted", "EBM weighted"]}, "EBM unweighted"),
           compare({k: imb[k] for k in ["XGBoost unweighted", "XGBoost weighted"]}, "XGBoost unweighted")]).round(4)

# %% [markdown]
# **Observation.** Class weighting changes ranking accuracy by **≤ 0.003 AUC (p > 0.5)** for both models, but it **worsens calibration**: EBM's Brier score goes from 0.076 to 0.101, because weighted models systematically over-predict the minority class.
#
# **Decision: no class weighting for EBM.** The model ranks AC homes just as well without it and gives honest probabilities. The imbalance is handled where it matters: in the **choice of decision threshold** (NB06) and in using **PR-AUC, F1 and MCC** rather than accuracy.


# %% [markdown]
# ## 3 · Hyperparameter tuning with Optuna
# **Objective: PR-AUC (average precision)**, measured with an inner stratified 3-fold CV on the training homes. With 17.5% positives, PR-AUC focuses on how well the *AC homes* are found, while ROC-AUC can look good even when the minority class is handled poorly.
#
# **Search spaces:**
# * **EBM:** learning rate and max rounds (how much it fits), **max_bins** (how finely each curve can bend), **interactions** (how many pairwise terms), leaves and min samples per leaf (smoothness).
# * **XGBoost:** number of trees, learning rate, depth (interaction complexity), min child weight, row/column subsampling, L2 penalty.

# %%
def inner(builder, params):
    s = []
    for tr, va in StratifiedKFold(3, shuffle=True, random_state=11).split(X, y):
        m = builder(**params).fit(X.iloc[tr], y[tr]); s.append(average_precision_score(y[va], m.predict_proba(X.iloc[va])[:, 1]))
    return float(np.mean(s))

def ebm_obj(t):
    return inner(M.make_ebm, dict(learning_rate=t.suggest_float("learning_rate", 0.005, 0.1, log=True),
                                  max_rounds=t.suggest_int("max_rounds", 100, 3000, log=True),
                                  max_bins=t.suggest_categorical("max_bins", [32, 64, 128, 256]),
                                  interactions=t.suggest_int("interactions", 0, 15),
                                  max_leaves=t.suggest_int("max_leaves", 2, 4),
                                  min_samples_leaf=t.suggest_int("min_samples_leaf", 2, 40, log=True), outer_bags=4))
def xgb_obj(t):
    return inner(M.make_xgb, dict(n_estimators=t.suggest_int("n_estimators", 100, 1000, step=50),
                                  learning_rate=t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                                  max_depth=t.suggest_int("max_depth", 2, 8),
                                  min_child_weight=t.suggest_float("min_child_weight", 1, 30, log=True),
                                  subsample=t.suggest_float("subsample", 0.5, 1.0),
                                  colsample_bytree=t.suggest_float("colsample_bytree", 0.3, 1.0),
                                  reg_lambda=t.suggest_float("reg_lambda", 1e-3, 30, log=True)))
studies = {}
for name, obj, n in [("EBM", ebm_obj, 40), ("XGBoost", xgb_obj, 60)]:
    t0 = time.time(); st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42)); st.optimize(obj, n_trials=n)
    studies[name] = st; print(f"{name}: {n} trials in {(time.time() - t0) / 60:.1f} min | best inner PR-AUC {st.best_value:.4f} | {st.best_params}")
best = {"ebm": {**studies["EBM"].best_params, "outer_bags": 8}, "xgboost": studies["XGBoost"].best_params}

# %%
for name, st in studies.items():
    fig, ax = plt.subplots(1, 2, figsize=(16, 4.2))
    v = [t.value for t in st.trials]; ax[0].plot(v, "o", alpha=.5, label="trial"); ax[0].plot(np.maximum.accumulate(v), "r-", label="best so far")
    ax[0].set_xlabel("trial"); ax[0].set_ylabel("inner-CV PR-AUC"); ax[0].set_title(f"{name}: optimisation history"); ax[0].legend()
    pd.Series(optuna.importance.get_param_importances(st)).sort_values().plot.barh(ax=ax[1], color="tab:purple"); ax[1].set_title(f"{name}: which settings mattered (fANOVA)")
    savefig(f"optuna_{name.lower()}")
MODELS_DIR.mkdir(exist_ok=True); (MODELS_DIR / "best_params.json").write_text(json.dumps(best, indent=2)); best

# %% [markdown]
# **Observation (tuning).**
# * Both models settle on **strongly regularised, simple** settings:
#   * **EBM:** a very small learning rate (0.0066), coarse curves (32 bins, 2 leaves) and only **2 interactions**.
#   * **XGBoost:** only 100 shallow trees (depth 3), with a large minimum child weight (22).
# * With ~1,100 homes, smooth and simple decision rules generalise best. This also confirms that the AC signal is **mostly additive**, one feature at a time, with very few interactions. That is good news for an explainable model.
# * Tuning is fast (under 1 minute each) because there is one row per home.


# %% [markdown]
# ## 4 · Re-tests flagged in Notebook 03 (with the tuned EBM)
# * **Cleaner labels:** train without the homes whose AC status changed between survey waves (they stay in the validation folds).
# * **Home-month rows:** train on one row per home-month, predict by averaging a home's monthly probabilities. This needs monthly features, which are built from the readings.

# %%
ebm_t = lambda: M.make_ebm(**best["ebm"])
changed = set(TR.index[TR.ac_status_changed_w1_w2])
retest = {"tuned EBM": cv(ebm_t), "tuned EBM, label-changed homes dropped from training": cv(ebm_t, train_filter=lambda idx: ~idx.isin(changed))}

from src.data import load_readings
from src.features import FeatureConfig, household_features
Rr = load_readings(("household_ID", "ts", "kw", "pf", "kw_export"), households=TR.index)
key = (Rr[GROUP].astype(str) + "|" + Rr.ts.dt.to_period("M").astype(str)).astype("category")
FM = household_features(Rr.assign(**{GROUP: key}), FeatureConfig())
FM = FM.reindex(columns=MODEL_FEATURES).dropna(axis=1, how="all"); FM["home"] = FM.index.str.split("|").str[0]
del Rr
yh = pd.Series(y, index=TR.index); rows = []
for rep in range(3):
    for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=rep).split(X, y)):
        trh, vah = TR.index[tr], TR.index[va]
        a, b = FM[FM.home.isin(trh)], FM[FM.home.isin(vah)]
        m = ebm_t().fit(a.drop(columns="home"), yh.loc[a.home].values)
        p = pd.Series(m.predict_proba(b.drop(columns="home"))[:, 1], index=b.home.values).groupby(level=0).mean().reindex(vah).fillna(y.mean()).values
        sg = nonsolar[va]
        rows.append({"n_train": len(tr), "n_test": len(va), "ROC_AUC": roc_auc_score(y[va], p), "PR_AUC": average_precision_score(y[va], p),
                     "ROC_AUC_sub": roc_auc_score(y[va][sg], p[sg]), "PR_AUC_sub": average_precision_score(y[va][sg], p[sg]),
                     "F1": np.nan, "MCC": np.nan, "Brier": brier_score_loss(y[va], p)})
retest["tuned EBM, home-month rows"] = pd.DataFrame(rows).assign(sec_per_fit=np.nan)
compare(retest, "tuned EBM").round(4)

# %% [markdown]
# **Observation (re-tests flagged in NB03).**
# * **Dropping label-changed homes:** −0.002 AUC (p = 0.52).
# * **Home-month rows:** −0.007 AUC (p = 0.41).
#
# The small gains seen in NB03 with an untuned model disappear once the model is tuned.
#
# **Decision:** keep **all labelled homes** and **one row per home**. Both open questions from NB03 are now closed with evidence.


# %% [markdown]
# ## 5 · Final comparison on identical folds
# Single models vs **parallel** (RF, soft voting), **sequential** (XGBoost) and **stacked** ensembles, all evaluated on the same 15 folds.

# %%
xgb_t = lambda: M.make_xgb(**best["xgboost"])
final = {"Logistic regression": screen["Logistic regression"], "Decision tree (depth 4)": screen["Decision tree (depth 4)"],
         "RBF-SVM": screen["RBF-SVM"], "Random Forest": screen["Random Forest"], "LogReg on mean kW only": screen["LogReg on mean kW only"],
         "EBM (tuned)": retest["tuned EBM"], "XGBoost (tuned)": cv(xgb_t),
         "Soft voting (EBM+XGB+RF)": cv(lambda: M.make_voting([ebm_t(), xgb_t(), M.make_rf()])),
         "Stacking (EBM+XGB+RF → LogReg)": cv(lambda: M.make_stacking([ebm_t(), xgb_t(), M.make_rf()]))}
final_tab = table(final); final_tab.round(4)

# %%
plot(final, "Final comparison", "final_comparison")

# %% [markdown]
# **Observation.**
# * After tuning, the top four, **EBM, soft voting, XGBoost and stacking**, are within **0.003 AUC** of each other (0.905–0.908 overall; 0.869–0.875 non-solar). Combining models into a voting or stacked ensemble adds nothing: the members already make very similar decisions.
# * Random Forest (0.896), logistic regression (0.881), SVM (0.880) and the decision tree (0.865) form a clearly lower tier.


# %%
names = list(final); mat = np.column_stack([final[n].ROC_AUC.values for n in names])
fr = stats.friedmanchisquare(*mat.T); print(f"Friedman (ROC-AUC across {len(names)} models, 15 folds): chi2 = {fr.statistic:.1f}, p = {fr.pvalue:.2e}")
ranks = pd.DataFrame(mat, columns=names).rank(axis=1, ascending=False).mean()
ref = final["EBM (tuned)"]; rows = []
for n in names:
    if n == "EBM (tuned)": continue
    for metric, col in [("ROC_AUC", "ROC_AUC"), ("ROC_AUC non-solar", "ROC_AUC_sub")]:
        t, p = corrected_ttest(final[n][col], ref[col], ref.n_train.mean(), ref.n_test.mean())
        rows.append({"model": n, "metric": metric, "diff vs EBM": final[n][col].mean() - ref[col].mean(), "p": p})
pt = pd.DataFrame(rows); pt["p (Holm)"] = pt.groupby("metric").p.transform(lambda s: multipletests(s, method="holm")[1])
pt["significant"] = pt["p (Holm)"] < 0.05
pt = pt.pivot(index="model", columns="metric", values=["diff vs EBM", "p (Holm)"])
pt.columns = [f"{a} · {b}" for a, b in pt.columns]
pt = pt.join(ranks.rename("mean rank (1 = best)")).sort_values("mean rank (1 = best)"); pt.round(4)

# %% [markdown]
# **Observation (statistics).**
# * **Friedman p ≈ 10⁻¹⁶:** the models clearly differ overall.
# * **EBM vs the ensembles and XGBoost:** differences ≤ 0.004, **Holm p = 1.0**, so they are statistically indistinguishable.
# * **EBM is significantly better than** the mean-kW baseline (p = 0.002 overall, p = 0.0001 non-solar), the decision tree (p = 0.009) and the SVM (p = 0.03). It is better than logistic regression with borderline significance (p = 0.058).
#
# ## ✅ Architecture decision
# | Option | ROC-AUC (all / non-solar) | Explanations | Verdict |
# |---|---|---|---|
# | Single decision tree | 0.865 / 0.821 | readable but crude | ✗ significantly worse |
# | Logistic regression | 0.881 / 0.827 | coefficients on log-scaled features | strong baseline, weaker on non-solar |
# | Parallel: Random Forest | 0.896 / 0.852 | black box (needs SHAP) | lower tier |
# | Parallel: soft voting | 0.907 / 0.872 | black box of black boxes | **no gain**, 1.7× slower |
# | Sequential: XGBoost (tuned) | 0.907 / 0.875 | black box (needs SHAP) | tied, but poorly calibrated (Brier 0.105) |
# | Stacking | 0.905 / 0.869 | black box | no gain, 10× slower |
# | **EBM (tuned, glass-box)** | **0.908 / 0.873** | **exact per-feature curves + 2 interactions** | ✅ **main model** |
#
# **Why EBM:** it has the best mean accuracy (tied with the best ensembles), the **best-calibrated probabilities** (Brier 0.075, vs 0.105 for XGBoost), and every prediction can be **explained exactly**. A utility needs that to justify flagging a customer's home. XGBoost is kept as the comparison model, and SHAP on it is used in NB07 to check that both models rely on the same signals.


# %% [markdown]
# ## 6 · Diagnostics
# ### 6a. Learning curve: would more labelled homes help?

# %%
rows = []
for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)):
    for frac in [0.1, 0.2, 0.35, 0.5, 0.75, 1.0]:
        sub = np.random.default_rng(k).permutation(tr)[: int(len(tr) * frac)]
        if y[sub].sum() < 5: continue
        m = ebm_t().fit(X.iloc[sub], y[sub])
        rows.append({"frac": frac, "train AUC": roc_auc_score(y[sub], m.predict_proba(X.iloc[sub])[:, 1]), "validation AUC": roc_auc_score(y[va], m.predict_proba(X.iloc[va])[:, 1])})
lc = pd.DataFrame(rows).groupby("frac").agg(["mean", "std"])
fig, ax = plt.subplots(figsize=(8, 4.5))
for c, col in [("tab:blue", "train AUC"), ("tab:red", "validation AUC")]:
    ax.errorbar(lc.index * len(X) * .8, lc[col]["mean"], yerr=lc[col]["std"], marker="o", capsize=3, color=c, label=col)
ax.set_xlabel("labelled training homes"); ax.set_ylabel("ROC-AUC"); ax.set_title("EBM learning curve"); ax.legend()
savefig("learning_curve"); lc.round(3)

# %% [markdown]
# **Observation.**
# * With only **10% of the training homes (~90 homes, ~16 ACs)** the validation AUC is already **0.87**.
# * It rises to **~0.90 at 35%** and then flattens (0.905 at 100%).
# * The gap between training (0.945) and validation (0.905) AUC is modest, so the model is **not overfitting badly**.
#
# **Meaning:** the method is **label-efficient**. A utility could get a working detector from a small survey of a few hundred homes. Beyond ~400 labelled homes, more labels add little; better *signals* (e.g. temperature data) would be the next step.


# %% [markdown]
# ### 6b. Are EBM's probabilities trustworthy? (calibration)
# If the model says "70% chance of an AC", about 70% of such homes should really have one. We compare raw EBM probabilities with **Platt (sigmoid)** and **isotonic** recalibration, using out-of-fold predictions.

# %%
oof = {k: np.zeros(len(y)) for k in ["raw EBM", "EBM + Platt", "EBM + isotonic"]}
for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
    oof["raw EBM"][va] = ebm_t().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
    for k, meth in [("EBM + Platt", "sigmoid"), ("EBM + isotonic", "isotonic")]:
        oof[k][va] = CalibratedClassifierCV(ebm_t(), method=meth, cv=3).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
fig, ax = plt.subplots(figsize=(6.5, 5.5)); ax.plot([0, 1], [0, 1], "k--", label="perfect")
cal_rows = []
for k, p in oof.items():
    fr_, mp = calibration_curve(y, p, n_bins=8, strategy="quantile"); ax.plot(mp, fr_, "o-", label=k)
    cal_rows.append({"version": k, "Brier": brier_score_loss(y, p), "ROC_AUC": roc_auc_score(y, p), "mean predicted": p.mean(), "actual AC rate": y.mean()})
ax.set_xlabel("predicted probability"); ax.set_ylabel("observed AC share"); ax.legend(); ax.set_title("Calibration (out-of-fold)")
savefig("calibration"); pd.DataFrame(cal_rows).set_index("version").round(4)

# %%
final_tab.round(4).to_csv(REPORTS_DIR / "model_selection_cv.csv"); pt.round(4).to_csv(REPORTS_DIR / "model_selection_tests.csv")
screen_tab.round(4).to_csv(REPORTS_DIR / "model_screening_cv.csv")

# **Observation.**
# * Raw EBM probabilities are **already well calibrated**: an average prediction of 17.4% against a true AC rate of 17.4%, and the curve close to the diagonal (Brier 0.0745).
# * Platt scaling changes almost nothing (Brier 0.0742), and isotonic regression is slightly worse (0.0767; it overfits with few positives).
#
# **Decision: no recalibration.** EBM's raw probabilities can be shown to users directly ("82% likely to run an AC").
#
# ## Summary of Notebook 05
# | Question | Answer |
# |---|---|
# | Best model | **EBM**, tuned: ROC-AUC **0.908** (non-solar 0.873), PR-AUC 0.770 |
# | Better than the obvious baseline? | yes: +0.116 AUC (p = 0.002) |
# | Ensembles (voting, stacking) worth it? | no: tied with EBM, slower, not explainable |
# | Class weighting? | no: same AUC, worse calibration |
# | Cleaner labels / home-month rows? | no gain once tuned (NB03 flags closed) |
# | Probabilities trustworthy? | yes: well calibrated without correction |
# | Labels needed? | ~400 labelled homes reach the plateau (AUC ~0.90) |
#
# **Next → Notebook 06:** the one honest test on the **282 locked test homes**, with every classification metric, threshold choice, error analysis and fairness checks.
