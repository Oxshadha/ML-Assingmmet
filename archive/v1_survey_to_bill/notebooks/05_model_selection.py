# %% [markdown]
# # 05 · Model Selection: Which Architecture, Which Model?
#
# The data is now cleaned (NB03) and represented (NB04). This notebook decides the **model architecture** with evidence.
#
# ### The architecture families
# | Family | How it works (simple words) | Candidates | Lecture? |
# |---|---|---|---|
# | **Baseline** | predicts the average for everyone; any real model must beat this | Mean predictor | – |
# | **Single model** | one formula or one tree | Linear Regression, Ridge, Decision Tree | yes (baselines only) |
# | **Parallel ensemble (bagging / voting)** | many models trained *independently*, then their predictions are averaged | Random Forest, Voting (EBM + XGB + RF) | RF yes |
# | **Sequential ensemble (boosting)** | models trained *one after another*, each fixing the previous one's mistakes | XGBoost, **NGBoost** | XGB yes, NGBoost **new** |
# | **Glass-box boosting (GA²M)** | boosting run *one feature at a time* in rounds, so the final model is a **sum of one curve per feature** (+ a few pair heatmaps) that we can plot and read | **EBM** | **new** |
# | **Stacking** | a second-level model learns how to *combine* the base models' predictions | Stack(EBM, XGB, RF) → non-negative linear | new |
#
# **Why EBM is the main candidate:**
# * The brief requires explainable AI, and EBM is **explainable by design**: its explanations are *exact*, not approximations like SHAP or LIME on a black box.
# * NB02 found non-linear shapes and an AC × class interaction, and EBM models both.
# * Published benchmarks show EBM is often as accurate as gradient boosting on tabular data. We **verify this on our own data** below rather than assume it.
#
# **Why NGBoost:** a bill estimate is more useful with a range ("Rs 6,800–9,400, 80% likely"). NGBoost predicts a whole probability distribution instead of a single number.
#
# ### Protocol
# 1. **Screening:** every model with sensible default settings, 5-fold GroupKFold × 2 repeats.
# 2. **Tuning:** Optuna (Bayesian optimisation) for the strongest models, using an inner 3-fold grouped CV on the training households.
# 3. **Final comparison:** tuned models + ensembles on the **same folds**. Friedman test across all models, then pairwise corrected t-tests vs EBM with Holm correction.
# 4. **Diagnostics:** learning curves (over- or under-fitting?) and NGBoost interval calibration.
#
# *Note on honesty:* the scores in step 3 come from the same training households that were used for tuning, so they are slightly optimistic. The truly unbiased number comes once, from the locked test set in Notebook 06.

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
from sklearn.model_selection import GroupKFold
from statsmodels.stats.multitest import multipletests

from src.config import FIGURES_DIR, MODELS_DIR, TARGET, GROUP, FEATURES, TARGET_TRANSFORM
from src.modeling import load_dataset, split, regression_metrics
from src.evaluation import repeated_group_cv, corrected_ttest
from src import models as M

optuna.logging.set_verbosity(optuna.logging.WARNING)
sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 170, "display.max_columns", 30)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"05_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

N_SPLITS, N_REPEATS = 5, 2
N_TRIALS_XGB, N_TRIALS_EBM = 30, 20
train, _test_locked = split(load_dataset())
X, y, groups = train[FEATURES], train[TARGET].to_numpy(), train[GROUP].to_numpy()
print(f"training rows {len(train):,} | households {train[GROUP].nunique():,} | target transform: {TARGET_TRANSFORM}")

# %% [markdown]
# ## 1 · Screening with default settings

# %%
def evaluate(builders: dict) -> dict:
    out = {}
    for name, b in builders.items():
        t0 = time.time()
        out[name] = repeated_group_cv(b, X, y, groups, N_SPLITS, N_REPEATS)
        out[name]["seconds_per_fit"] = (time.time() - t0) / (N_SPLITS * N_REPEATS)
        print(f"{name:<26} MAE {out[name].MAE.mean():6.2f} ± {out[name].MAE.std():.2f}   R² {out[name].R2.mean():.3f}   ({out[name].seconds_per_fit.iloc[0]:.1f}s/fit)")
    return out

screen = evaluate({
    "Mean baseline": M.make_mean,
    "Linear Regression": M.make_linear,
    "Ridge": M.make_ridge,
    "Decision Tree": M.make_tree,
    "Random Forest": M.make_rf,
    "XGBoost": M.make_xgb,
    "EBM": M.make_ebm,
    "NGBoost": M.make_ngboost,
})

# %%
def summary(results: dict) -> pd.DataFrame:
    rows = {k: {"MAE": v.MAE.mean(), "MAE_sd": v.MAE.std(), "RMSE": v.RMSE.mean(), "R2": v.R2.mean(),
                "MedAE": v.MedAE.mean(), "WAPE_%": v["WAPE_%"].mean(), "TariffBandAcc_%": v["TariffBandAcc_%"].mean(),
                "sec_per_fit": v.seconds_per_fit.iloc[0]} for k, v in results.items()}
    return pd.DataFrame(rows).T.sort_values("MAE")

def plot_results(results, title, name):
    long = pd.concat([r.assign(model=k) for k, r in results.items()])
    order = long.groupby("model").MAE.mean().sort_values().index
    fig, ax = plt.subplots(1, 2, figsize=(17, 0.55 * len(results) + 2))
    sns.boxplot(data=long, y="model", x="MAE", order=order, ax=ax[0], color="tab:cyan"); sns.stripplot(data=long, y="model", x="MAE", order=order, ax=ax[0], color="k", size=3)
    sns.boxplot(data=long, y="model", x="R2", order=order, ax=ax[1], color="tab:olive"); ax[1].set_yticklabels([])
    ax[0].set_title(f"{title}: MAE (kWh, lower is better)"); ax[1].set_title("R² (higher is better)"); savefig(name)

screen_tab = summary(screen); screen_tab.round(3)

# %%
plot_results(screen, "Screening (default settings)", "screening")

# %% [markdown]
# **Observation (default settings).**
# * Every real model beats the **mean baseline** (77.7 kWh MAE) by a wide margin, so the survey features carry real signal.
# * The **single Decision Tree is clearly worst** (63.9 kWh, R² 0.08). One tree is too coarse and unstable for noisy bills. This shows why ensembles of trees exist.
# * **Ridge with log-scaled features (from NB04) is surprisingly strong** (53.7 kWh, R² 0.36). That good preprocessing captured most of the signal.
# * **EBM with default-ish settings is weaker** (57.0 kWh). This is expected: EBM is sensitive to its number of rounds and interactions (see the pilot run). It needs tuning before a fair comparison.
#
# **Decision:** tune the two strongest flexible models (XGBoost, EBM) before drawing conclusions.


# %% [markdown]
# ## 2 · Hyperparameter tuning with Optuna
# **Why Optuna (TPE, a Bayesian optimiser) and not grid search?** A grid tries every combination, which is wasteful when only a few settings matter. TPE learns from earlier trials which areas of the search space look promising and samples more there. That gives better settings with fewer trials.
#
# Each trial is scored by **3-fold GroupKFold MAE on the training households** (households never split across folds).
#
# **Search spaces and the reason for each setting:**
# * **XGBoost:** number of trees and learning rate (trade-off: more small steps vs fewer big ones), tree depth (how complex the interactions can be), min_child_weight / subsample / colsample (regularisation against overfitting), L2 penalty.
# * **EBM:** learning rate, **max_rounds**, **max_bins** (how finely each feature's curve can bend), **interactions** (how many pairwise heatmaps to add; NB02 found at least one real interaction), max_leaves and min_samples_leaf (smoothness of each curve). `outer_bags` (bagging inside EBM) is fixed at 4 during the search for speed and raised to 8 in the final model.
#
# **Why `max_rounds` is tuned (evidence from a pilot run).** EBM's default allows up to 25,000 boosting rounds, with early stopping meant to end training sooner. On our noisy monthly bills the early stopping rarely triggers. A pilot on one holdout split showed that **more rounds made EBM worse**:
#
# | max_rounds | fit time | holdout MAE (kWh) |
# |---|---|---|
# | 300 | 15 s | **56.6** |
# | 1,000 | 14 s | 58.9 |
# | 3,000 | 34 s | 60.3 |
# | 25,000 (default) | ≈ 300 s | (not run to the end) |
#
# This is classic **overfitting**: after a few hundred rounds the model starts learning noise in individual bills. The number of rounds therefore works as a **regularisation** setting, and Optuna searches 100–3,000.

# %%
def inner_cv_mae(builder, params, folds=3):
    maes = []
    for tr, va in GroupKFold(folds).split(X, y, groups):
        m = builder(**params).fit(X.iloc[tr], y[tr]); maes.append(np.mean(np.abs(y[va] - m.predict(X.iloc[va]))))
    return float(np.mean(maes))

def xgb_objective(t):
    return inner_cv_mae(M.make_xgb, dict(
        n_estimators=t.suggest_int("n_estimators", 200, 1200, step=100),
        learning_rate=t.suggest_float("learning_rate", 0.01, 0.2, log=True),
        max_depth=t.suggest_int("max_depth", 3, 10),
        min_child_weight=t.suggest_float("min_child_weight", 1, 50, log=True),
        subsample=t.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=t.suggest_float("colsample_bytree", 0.3, 1.0),
        reg_lambda=t.suggest_float("reg_lambda", 1e-3, 30, log=True)))

def ebm_objective(t):
    return inner_cv_mae(M.make_ebm, dict(
        learning_rate=t.suggest_float("learning_rate", 0.005, 0.2, log=True),
        max_rounds=t.suggest_int("max_rounds", 100, 3000, log=True),
        max_bins=t.suggest_categorical("max_bins", [64, 128, 256, 512]),
        interactions=t.suggest_int("interactions", 0, 20),
        max_leaves=t.suggest_int("max_leaves", 2, 4),
        min_samples_leaf=t.suggest_int("min_samples_leaf", 2, 50, log=True),
        outer_bags=4))

studies = {}
for name, obj, n in [("XGBoost", xgb_objective, N_TRIALS_XGB), ("EBM", ebm_objective, N_TRIALS_EBM)]:
    t0 = time.time()
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    st.optimize(obj, n_trials=n)
    studies[name] = st
    print(f"{name}: {n} trials in {(time.time()-t0)/60:.1f} min | best inner-CV MAE {st.best_value:.2f} | {st.best_params

# %% [markdown]
# **Observation (tuning).**
# * Tuning improves both models: **EBM 57.0 → 53.8** inner-CV MAE, and XGBoost 55.7 → 53.5.
# * Optuna picked **strongly regularised** settings for both:
#   * **EBM:** only 107 rounds, 64 bins, 2 leaves per step and 3 interactions, so smooth curves.
#   * **XGBoost:** shallow trees (depth 4), a large minimum leaf weight (48), a slow learning rate and heavy subsampling.
# * The importance charts show what mattered most (e.g. EBM's learning rate × rounds, XGBoost's leaf weight).
#
# **Why simple wins here:** households that answer the survey alike can still have very different bills, because of habits and appliance details the survey does not record (NB06 shows this is the main source of error). Complex models start memorising these unexplained differences between training households, which do not carry over to new homes, so the tuner rewards **smoothness**. EBM picked **3 interactions**, which confirms that NB02's AC × class interaction is real but that only a few pairs are worth modelling.
}")

# %%
from optuna.visualization.matplotlib import plot_optimization_history, plot_param_importances
for name, st in studies.items():
    fig, ax = plt.subplots(1, 2, figsize=(16, 4.5))
    vals = [t.value for t in st.trials]
    ax[0].plot(vals, "o", alpha=.5, label="trial MAE"); ax[0].plot(np.minimum.accumulate(vals), "r-", label="best so far")
    ax[0].set_xlabel("trial"); ax[0].set_ylabel("inner-CV MAE (kWh)"); ax[0].set_title(f"{name}: optimisation history"); ax[0].legend()
    imp = optuna.importance.get_param_importances(st)
    pd.Series(imp).sort_values().plot.barh(ax=ax[1], color="tab:purple"); ax[1].set_title(f"{name}: which settings mattered most (fANOVA)")
    savefig(f"optuna_{name.lower()}")

best_params = {"xgboost": studies["XGBoost"].best_params, "ebm": {**studies["EBM"].best_params, "outer_bags": 8}}
MODELS_DIR.mkdir(exist_ok=True)
(MODELS_DIR / "best_params.json").write_text(json.dumps(best_params, indent=2))
pd.concat([st.trials_dataframe().assign(model=n) for n, st in studies.items()]).to_csv(FIGURES_DIR.parent / "optuna_trials.csv", index=False)
best_params

# %% [markdown]
# ## 3 · Final comparison: tuned models and ensembles on the same folds
# Now the question is: **one model, a parallel ensemble (voting) or a stacked ensemble?**
# Ensembles combine EBM, XGBoost and Random Forest. If the members make *different* mistakes, combining them should reduce error. We measure that directly.

# %%
ebm_b = lambda: M.make_ebm(**best_params["ebm"])
xgb_b = lambda: M.make_xgb(**best_params["xgboost"])
final = {
    "Ridge (baseline)": screen["Ridge"],
    "Decision Tree (baseline)": screen["Decision Tree"],
    "Random Forest": screen["Random Forest"],
    "NGBoost": screen["NGBoost"],
    **evaluate({
        "XGBoost (tuned)": xgb_b,
        "EBM (tuned)": ebm_b,
        "Voting (EBM+XGB+RF)": lambda: M.AveragingEnsemble([ebm_b(), xgb_b(), M.make_rf()]),
        "Stacking (EBM+XGB+RF)": lambda: M.StackingEnsemble([ebm_b(), xgb_b(), M.make_rf()]),
    }),
}
final_tab = summary(final); final_tab.round(3)

# %%
plot_results(final, "Tuned models and ensembles", "final_comparison")

# %% [markdown]
# **Observation.**
# * After tuning, the top six models are **within 1.5 kWh of each other** (53.3–54.7 kWh MAE, R² 0.32–0.37), while fold-to-fold variation is about ±2.3 kWh.
# * **Parallel ensemble (voting)** is nominally best (53.3), and **stacking** has the highest R² (0.371). Stacking's meta-model minimises *squared* error, so it trades a better RMSE/R² for a worse MAE.


# %% [markdown]
# ### Are the differences real? Statistical tests
# * **Friedman test** (non-parametric, repeated measures): do the models differ at all, judged by their *ranks* on each fold? H0: all models perform the same.
# * Then each model vs **EBM** with the **Nadeau–Bengio corrected t-test**, **Holm-adjusted** for multiple comparisons.

# %%
names = list(final)
mae_matrix = np.column_stack([final[n].MAE.values for n in names])
fr = stats.friedmanchisquare(*mae_matrix.T)
print(f"Friedman chi2 = {fr.statistic:.1f}, p = {fr.pvalue:.2e}")
ranks = pd.DataFrame(mae_matrix, columns=names).rank(axis=1).mean().sort_values()
ref = final["EBM (tuned)"]
rows = []
for n in names:
    if n == "EBM (tuned)": continue
    t, p = corrected_ttest(final[n].MAE, ref.MAE, ref.n_train.mean(), ref.n_test.mean())
    rows.append({"model": n, "MAE": final[n].MAE.mean(), "diff_vs_EBM": final[n].MAE.mean() - ref.MAE.mean(), "t": t, "p": p})
pair = pd.DataFrame(rows)
pair["p_holm"] = multipletests(pair.p, method="holm")[1]
pair["significant"] = pair.p_holm < 0.05
pair = pair.set_index("model").join(ranks.rename("mean_rank")).sort_values("MAE")
pair.round(4)

# %% [markdown]
# **Observation (statistics).**
# * **Friedman: p = 1e-9.** The models do differ overall, but that is driven by the Decision Tree, which ranks last in every fold.
# * **Pairwise vs EBM (Holm-corrected):** no model is significantly better than EBM. The largest gap (voting, −1.25 kWh) has an uncorrected p = 0.028 but **p_holm = 0.17**. The **Decision Tree is significantly worse** (p_holm = 0.0002).
#
# ## ✅ Architecture decision
# | Option | MAE | Explanations | Speed | Verdict |
# |---|---|---|---|---|
# | Single Decision Tree | 63.9 | readable but crude | fast | ✗ significantly worse |
# | Ridge (linear) | 53.7 | coefficients (log-scale, hard to read) | fastest | strong baseline |
# | Parallel: RF / Voting | 54.4 / 53.3 | black box → needs SHAP/LIME approximations | 5× slower | not significantly better |
# | Sequential: XGBoost | 53.4 | black box → needs SHAP | fast | not significantly better |
# | Stacking | 54.7 | black box of black boxes | 20× slower | not better |
# | **EBM (glass-box GA²M)** | **54.6** | **exact, built in: one curve per feature + 3 pairs** | fast (2.6 s) | ✅ **main model** |
# | **NGBoost** | 55.3 | full distribution | slowest | ✅ **for the likely range** |
#
# **Why EBM:** its accuracy is **statistically indistinguishable** from the best black-box models (a cost of at most ~1 kWh, within noise). In exchange, every prediction comes with an **exact** explanation, not an approximation. The brief requires explainable AI, and users need to trust a bill estimate, so that is worth far more than a 1 kWh gain that cannot be shown to be real. XGBoost is kept as the comparison model, and SHAP on XGBoost in NB07 will check that the two models tell the same story.


# %%
fig, ax = plt.subplots(figsize=(10, 4))
ranks.plot.barh(ax=ax, color=["tab:red" if n == "EBM (tuned)" else "tab:gray" for n in ranks.index])
ax.invert_yaxis(); ax.set_xlabel("average rank across CV folds (1 = best)"); ax.set_title("Model ranking (Friedman)")
savefig("ranks")

# %% [markdown]
# ## 4 · Learning curves: is the model under- or over-fitting?
# We train on 10% … 100% of the training households and plot the **training error** and the **validation error**:
# * a large gap between them = **overfitting** (the model memorises)
# * both errors high and flat = **underfitting** (the model is too simple, or the features cannot say more)
# * validation error still falling at 100% = **more data would help**

# %%
def learning_curve(builder, fracs=(0.1, 0.25, 0.5, 0.75, 1.0)):
    rows, rng = [], np.random.default_rng(0)
    for k, (tr, va) in enumerate(GroupKFold(5).split(X, y, groups)):
        hh = np.unique(groups[tr]); rng.shuffle(hh)
        for f in fracs:
            keep = np.isin(groups[tr], hh[: int(len(hh) * f)]); idx = tr[keep]
            m = builder().fit(X.iloc[idx], y[idx])
            rows.append({"frac": f, "fold": k, "train_MAE": np.mean(np.abs(y[idx] - m.predict(X.iloc[idx]))),
                         "val_MAE": np.mean(np.abs(y[va] - m.predict(X.iloc[va])))})
    return pd.DataFrame(rows)

lc = {"EBM (tuned)": learning_curve(ebm_b), "XGBoost (tuned)": learning_curve(xgb_b), "Ridge": learning_curve(M.make_ridge)}
fig, axes = plt.subplots(1, 3, figsize=(18, 4.5), sharey=True)
for ax, (n, d) in zip(axes, lc.items()):
    g = d.groupby("frac").agg(["mean", "std"])
    for col, c in [("train_MAE", "tab:blue"), ("val_MAE", "tab:red")]:
        ax.plot(g.index * 100, g[col]["mean"], marker="o", color=c, label=col.replace("_", " "))
        ax.fill_between(g.index * 100, g[col]["mean"] - g[col]["std"], g[col]["mean"] + g[col]["std"], color=c, alpha=.15)
    ax.set_title(n); ax.set_xlabel("% of training households used"); ax.legend()
axes[0].set_ylabel("MAE (kWh)"); savefig("learning_curves")
pd.concat({n: d.groupby("frac")[["train_MAE", "val_MAE"]].mean() for n, d in lc.items()}, axis=1).round(2)

# %% [markdown]
# **Observation.**
# * **EBM:** train 50.9 vs validation 53.8 kWh. A **small gap (3 kWh) means no real overfitting**.
# * **XGBoost:** train 45.9 vs validation 53.3. A **larger gap (7.4 kWh)**: it memorises more of the training households.
# * **Ridge:** almost no gap, so it is near its capacity.
# * For all three, the validation error **flattens** from 50% to 100% of the data (EBM 55.6 → 53.8). More households would help only a little.
#
# **Meaning:** the remaining error is mostly **irreducible with these features**. The bill depends on behaviour the survey cannot capture. Future improvements should come from **new information** (e.g. smart-meter history, the previous month's bill) rather than more complex models.


# %% [markdown]
# ## 5 · Are NGBoost's prediction intervals trustworthy?
# An "80% interval" is only useful if the true bill falls inside it **about 80% of the time**. We check this for nominal levels from 10% to 95%. This is a **reliability diagram**: perfect calibration lies on the diagonal.

# %%
levels = np.array([.1, .2, .3, .4, .5, .6, .7, .8, .9, .95])
cover, width = [], []
for tr, va in GroupKFold(5).split(X, y, groups):
    ng = M.make_ngboost().fit(X.iloc[tr], y[tr])
    dist = ng[-1].pred_dist(ng[:-1].transform(X.iloc[va]))
    c, w = [], []
    for L in levels:
        lo, hi = dist.dist.ppf((1 - L) / 2), dist.dist.ppf(1 - (1 - L) / 2)
        c.append(np.mean((y[va] >= lo) & (y[va] <= hi))); w.append(np.mean(hi - lo))
    cover.append(c); width.append(w)
cal = pd.DataFrame({"nominal": levels, "empirical_coverage": np.mean(cover, 0), "coverage_sd": np.std(cover, 0), "mean_width_kWh": np.mean(width, 0)})
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].errorbar(cal.nominal, cal.empirical_coverage, yerr=cal.coverage_sd, marker="o"); ax[0].plot([0, 1], [0, 1], "k--", label="perfect")
ax[0].set_xlabel("nominal interval level"); ax[0].set_ylabel("share of real bills inside"); ax[0].set_title("NGBoost reliability diagram"); ax[0].legend()
ax[1].plot(cal.nominal, cal.mean_width_kWh, marker="o", color="tab:green"); ax[1].set_xlabel("nominal level"); ax[1].set_ylabel("mean interval width (kWh)"); ax[1].set_title("Sharpness: interval width")
savefig("ngboost_calibration")
cal.round(3)

# %%
final_tab.round(4).to_csv(FIGURES_DIR.parent / "model_selection_cv.csv")
pair.round(4).to_csv(FIGURES_DIR.parent / "model_selection_tests.csv")
cal.round(4).to_csv(FIGURES_DIR.parent / "ngboost_calibration_cv.csv")

# ## ⚠️ Observation: NGBoost's intervals are over-confident
# | nominal | real coverage |
# |---|---|
# | 50% | 39.8% |
# | 80% | **64.8%** |
# | 95% | **80.8%** |
#
# The curve lies **below the diagonal** at every level. The predicted distributions are **too narrow**: the model is more sure of itself than it should be. Showing users an "80% range" that is right only 65% of the time would be misleading.
#
# **Decision:** fix the intervals with **conformal calibration** in Notebook 05b, a distribution-free method that gives a statistical *guarantee* of the stated coverage.
#
# **Next → Notebook 05b** (interval calibration), then **Notebook 06** (final test on the locked test set + residual analysis).
