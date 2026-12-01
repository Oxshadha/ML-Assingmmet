# %% [markdown]
# # 06 · Final Evaluation on the Locked Test Set & Residual Analysis
#
# The **805 test households** (7,928 household-months) were set aside in Notebook 02 and never used for any decision. This is the **one honest measurement** of how the models perform on new homes.
#
# 1. Test metrics with **95% confidence intervals** (household-level bootstrap)
# 2. Is EBM really as good as the others on the test set? (paired bootstrap of the difference)
# 3. **Residual analysis**: patterns, unequal spread (heteroscedasticity), normality, bias for small vs large users
# 4. **Errors by group**: does the model work equally well for every kind of household? (fairness)
# 5. Tariff-band confusion: does it put people in the right price band?
# 6. Do the calibrated 80% ranges hold on the test set, for every group?
# 7. One month vs a typical month: how much of the error is month-to-month noise?

# %%
import sys, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from sklearn.metrics import confusion_matrix

from src.config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, TARGET, GROUP, FEATURES
from src.modeling import load_dataset, split, regression_metrics, TARIFF_EDGES
from src import models as M

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 170, "display.max_columns", 30)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"06_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

train, test = split(load_dataset())
Xte, yte = test[FEATURES], test[TARGET].to_numpy()
models = {n: joblib.load(MODELS_DIR / f"{n}.joblib") for n in ["ebm", "xgboost", "ridge", "ngboost"]}
q80 = json.loads((MODELS_DIR / "interval_calibration.json").read_text())["q"]["0.80"]
pred = {n: np.clip(m.predict(Xte), 0, None) for n, m in models.items()}
test["pred"] = pred["ebm"]; test["resid"] = test[TARGET] - test.pred
lo, hi, _ = M.ngb_interval(models["ngboost"], Xte, 0.8, q=q80)
test["lo80"], test["hi80"] = lo, hi
print(f"test: {len(test):,} rows from {test[GROUP].nunique()} households never seen in training")

# %% [markdown]
# ## 1. Test metrics with 95% confidence intervals
# One test score is a single number from one sample of households. A different sample would give a slightly different number. A **household-level (cluster) bootstrap** resamples whole households 1,000 times to show how much the score could vary. We resample *households*, not rows, because the months of one house are not independent.

# %%
hh_ids = test[GROUP].unique()
rows_of = test.groupby(GROUP).indices
rng = np.random.default_rng(0)
boot_idx = [np.concatenate([rows_of[h] for h in rng.choice(hh_ids, len(hh_ids))]) for _ in range(1000)]

def boot_ci(metric_fn):
    vals = np.array([metric_fn(i) for i in boot_idx]); return np.percentile(vals, [2.5, 97.5])

rows = []
for n, p in {"EBM (main)": pred["ebm"], "XGBoost": pred["xgboost"], "Ridge (baseline)": pred["ridge"], "NGBoost (median)": pred["ngboost"]}.items():
    m = regression_metrics(yte, p)
    mae_ci = boot_ci(lambda i: np.mean(np.abs(yte[i] - p[i])))
    r2_ci = boot_ci(lambda i: 1 - np.sum((yte[i] - p[i]) ** 2) / np.sum((yte[i] - yte[i].mean()) ** 2))
    rows.append({"model": n, **{k: round(v, 3) for k, v in m.items()},
                 "MAE 95% CI": f"{mae_ci[0]:.1f} – {mae_ci[1]:.1f}", "R² 95% CI": f"{r2_ci[0]:.3f} – {r2_ci[1]:.3f}"})
test_table = pd.DataFrame(rows).set_index("model"); test_table

# %% [markdown]
# **Observation.**
# * **EBM on new households: MAE 50.2 kWh (95% CI 45.1–56.5), R² 0.378 (0.26–0.48).**
# * The test MAE (50.2) is close to, and even slightly better than, the cross-validation estimate (54.2). **The model did not overfit** to our tuning choices.
# * The *median* error is only **28 kWh**: half of all predictions are within 28 kWh of the real bill. The mean is pulled up by a minority of large misses.
# * The four models' confidence intervals overlap almost completely.


# %% [markdown]
# ## 2. Is EBM worse than XGBoost or Ridge on the test set?
# **Paired bootstrap:** within each bootstrap sample we compute *MAE(other) − MAE(EBM)* on the same households. If the 95% interval of this difference contains 0, the test set shows **no real difference**.

# %%
rows = []
for n in ["xgboost", "ridge", "ngboost"]:
    diffs = np.array([np.mean(np.abs(yte[i] - pred[n][i])) - np.mean(np.abs(yte[i] - pred["ebm"][i])) for i in boot_idx])
    rows.append({"comparison": f"{n} − EBM", "MAE difference": diffs.mean(), "95% CI low": np.percentile(diffs, 2.5),
                 "95% CI high": np.percentile(diffs, 97.5), "share of resamples EBM better": (diffs > 0).mean()})
pd.DataFrame(rows).round(3)

# %% [markdown]
# **Observation.** Every difference interval contains 0:
# * XGBoost − EBM = −0.10 kWh (CI −1.0 to +0.8)
# * Ridge − EBM = −0.59 (−1.8 to +0.6)
#
# On unseen households **EBM is statistically as accurate as the alternatives**, which confirms the Notebook 05 decision with fresh data.


# %% [markdown]
# ## 3. Residual analysis (EBM)
# A residual is *actual − predicted*. Good residuals have **no pattern**. A pattern means there is something systematic the model misses.

# %%
fig, ax = plt.subplots(2, 2, figsize=(15, 11))
a = ax[0, 0]; a.hexbin(np.log1p(test.pred), np.log1p(test[TARGET]), gridsize=50, cmap="viridis", mincnt=1, bins="log")
a.plot([1, 7.5], [1, 7.5], "r--"); a.set_xlabel("log(1 + predicted kWh)"); a.set_ylabel("log(1 + actual kWh)"); a.set_title("Predicted vs actual")
a = ax[0, 1]; a.hexbin(test.pred, test.resid, gridsize=50, cmap="magma", mincnt=1, bins="log", extent=(0, 600, -400, 800))
a.axhline(0, color="c", ls="--"); a.set_xlabel("predicted kWh"); a.set_ylabel("residual (actual − predicted)"); a.set_title("Residuals vs fitted")
a = ax[1, 0]; sns.histplot(test.resid.clip(-300, 600), bins=100, ax=a); a.set_title(f"Residual distribution (median {test.resid.median():.1f} kWh)")
a = ax[1, 1]; s = np.sqrt(test[TARGET]) - np.sqrt(test.pred)
stats.probplot(s.sample(4000, random_state=0), plot=a); a.set_title("Q-Q plot of residuals on the √ scale (the training scale)")
savefig("residuals")

# %% [markdown]
# ### Hypothesis test: is the error spread equal for small and large predictions?
# **Breusch–Pagan test.** H0: the residual variance is constant (homoscedastic). We test on both the kWh scale and the √ scale the model was trained on.

# %%
Xbp = sm.add_constant(test.pred.values)
for name, r in {"kWh scale": test.resid.values, "√ scale": s.values}.items():
    lm, lm_p, f, f_p = het_breuschpagan(r, Xbp)
    print(f"{name:<10} Breusch–Pagan LM = {lm:9.1f}, p = {lm_p:.2e}")
bins = pd.qcut(test.pred, 10)
spread = test.groupby(bins, observed=True).agg(pred_mean=("pred", "mean"), resid_sd=("resid", "std"), mean_resid=("resid", "mean"),
                                               rel_MAE=("resid", lambda r: np.mean(np.abs(r)) / test.loc[r.index, TARGET].mean()))
spread.round(2)

# %% [markdown]
# **Observation (residuals).**
# * **No curved pattern** in residuals vs fitted: the model is not systematically wrong in one range.
# * **Unequal spread (heteroscedasticity):** Breusch–Pagan rejects H0 strongly. The residual SD grows from ~43 kWh for small predicted bills to ~262 kWh for the largest.
# * The *relative* error stays roughly constant (rel. MAE 0.34–0.49 across deciles). **The error scales with the size of the bill**, which is natural for consumption data. This is also why the NGBoost/conformal ranges are proportional (wider for bigger homes) rather than a fixed ± kWh.
# * On the √ scale the residuals are closer to normal in the middle, but they keep heavy tails (the Q-Q plot bends at both ends), which matches what NB05b found.


# %% [markdown]
# ### Does the model over- or under-predict for small and large users?

# %%
by_actual = test.groupby(pd.qcut(test[TARGET], 10), observed=True).agg(actual_mean=(TARGET, "mean"), pred_mean=("pred", "mean"), mean_resid=("resid", "mean"))
fig, ax = plt.subplots(figsize=(9, 4.5))
x = np.arange(len(by_actual)); ax.bar(x - .2, by_actual.actual_mean, .4, label="actual"); ax.bar(x + .2, by_actual.pred_mean, .4, label="predicted")
ax.set_xticks(x); ax.set_xticklabels([f"D{i+1}" for i in x]); ax.set_xlabel("decile of ACTUAL consumption"); ax.set_ylabel("mean kWh"); ax.legend()
ax.set_title("Prediction vs reality by consumption decile"); savefig("bias_by_decile")
by_actual.round(1)

# %% [markdown]
# **Observation: regression towards the mean.**
# * The smallest real users (≈ 20 kWh) are predicted at ≈ 84 kWh. The largest (≈ 392 kWh) are predicted at ≈ 246 kWh.
# * When the survey cannot tell an extreme household apart from a typical one with similar answers, the model's safest guess is closer to the average.
#
# **What it means for users:** very frugal homes will see over-estimates, and very heavy users under-estimates. The app's calibrated range is there to show this uncertainty.


# %% [markdown]
# ## 4. Does the model work equally well for every group? (fairness)
# We compare the error per group. Large homes naturally have larger kWh errors, so we also show **WAPE** (error as a % of consumption). The **Kruskal–Wallis test** checks whether the absolute errors differ between groups.

# %%
test["abs_err"] = test.resid.abs()
test["has_ac"] = np.where(test.n_acs > 0, "has AC", "no AC")
fair = []
for col in ["socio_economic_class", "house_type", "has_ac", "has_solar", "tenure", "csc_area"]:
    g = test.groupby(col).agg(households=(GROUP, "nunique"), mean_kWh=(TARGET, "mean"), MAE=("abs_err", "mean"))
    g["WAPE_%"] = 100 * test.groupby(col).abs_err.sum() / test.groupby(col)[TARGET].sum()
    H, p = stats.kruskal(*[x.abs_err for _, x in test.groupby(col)])
    g.insert(0, "feature", col); g["KW p (abs err)"] = p
    fair.append(g.reset_index().rename(columns={col: "group"}))
fair = pd.concat(fair); fair.round(3)

# %% [markdown]
# **Observation (fairness across groups).**
# * The kWh error naturally grows with consumption (class A: 94 kWh vs class D: 31 kWh), so **WAPE** (error as a % of use) is the fairer comparison.
# * **WAPE is lowest for typical homes** (class C/D ≈ 33–34%, 1-floor houses 36%, no AC 37%).
# * It is **highest for high-consumption, unusual homes**: AC owners 47%, solar homes 48%, class A 47%, 3+ floor houses 54%. These groups are smaller in the data and more varied.
# * Class E (the poorest) also has higher relative error (41%) because its bills are small, so even a modest kWh error is a large percentage.
# * Kruskal–Wallis rejects equal errors for every feature, partly because larger homes have larger kWh errors.
#
# **Limitation to report:** the model is **less reliable for large, AC/solar, wealthy households**. More such homes in the data, or features like AC capacity and thermostat settings, would be needed to close this gap.


# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
for a, col in zip(axes, ["socio_economic_class", "house_type", "has_ac"]):
    d = fair[fair.feature == col]; a.bar(d.group.astype(str), d["WAPE_%"], color="tab:purple"); a.set_title(f"WAPE % by {col}"); a.tick_params(axis="x", rotation=45)
savefig("fairness")

# %% [markdown]
# ## 5. Tariff band: is the household put in the right price band?
# The bill depends on which tariff block the consumption falls in. A confusion matrix shows how often the predicted band matches the real one.

# %%
labels = ["0-30", "31-60", "61-90", "91-120", "121-180", "180+"]
band = lambda v: np.digitize(v, TARIFF_EDGES[1:-1], right=True)
cm = confusion_matrix(band(yte), band(test.pred), labels=range(6))
fig, ax = plt.subplots(figsize=(7.5, 6))
sns.heatmap(pd.DataFrame(cm / cm.sum(1, keepdims=True), index=labels, columns=labels), annot=True, fmt=".2f", cmap="Blues", ax=ax)
ax.set_xlabel("predicted band (kWh)"); ax.set_ylabel("actual band (kWh)"); ax.set_title("Tariff band confusion (row-normalised)")
savefig("tariff_confusion")
exact = np.mean(band(yte) == band(test.pred)); within1 = np.mean(np.abs(band(yte) - band(test.pred)) <= 1)
print(f"exact band: {exact:.1%} | within one neighbouring band: {within1:.1%}")

# %% [markdown]
# **Observation.**
# * The exact tariff block is right **38%** of the time; the blocks are narrow (30 kWh), so this is hard.
# * **81%** of predictions land in the right block or the one next to it.
# * Mistakes are mostly between *neighbouring* blocks (the bright band along the diagonal), not wild jumps.


# %% [markdown]
# ## 6. Do the calibrated 80% ranges hold on the test set?

# %%
test["inside"] = (test[TARGET] >= test.lo80) & (test[TARGET] <= test.hi80)
cov = [{"group": "ALL", "coverage_%": 100 * test.inside.mean(), "median_width_kWh": (test.hi80 - test.lo80).median()}]
for col in ["socio_economic_class", "has_ac", "has_solar"]:
    for g, d in test.groupby(col):
        cov.append({"group": f"{col} = {g}", "coverage_%": 100 * d.inside.mean(), "median_width_kWh": (d.hi80 - d.lo80).median()})
pd.DataFrame(cov).round(1)

# %% [markdown]
# **Observation.**
# * **Overall coverage 84.4%** for a promised 80%. The conformal calibration holds on brand-new households (slightly conservative).
# * **Coverage is uneven by group:** class C/D 87–90%, but AC homes 76% and solar homes 72%. Calibration guarantees the *average* coverage, not coverage for every subgroup.
#
# **Future improvement:** *Mondrian (group-wise) conformal prediction*, which calibrates separately per group, would fix this.


# %% [markdown]
# ## 7. One month vs a typical month
# Part of the error is **month-to-month noise in the same home**. If we average each household's 10 months, does the model predict a home's *typical* bill better?

# %%
hh = test.groupby(GROUP).agg(actual=(TARGET, "mean"), pred=("pred", "mean"))
m_month = regression_metrics(yte, test.pred); m_hh = regression_metrics(hh.actual, hh.pred)
within_sd = test.groupby(GROUP)[TARGET].std().median()
print(f"single month   : MAE {m_month['MAE']:.1f} kWh, R² {m_month['R2']:.3f}")
print(f"household avg. : MAE {m_hh['MAE']:.1f} kWh, R² {m_hh['R2']:.3f}")
print(f"median month-to-month SD of the SAME household's bill: {within_sd:.1f} kWh")
icc_resid = test.groupby(GROUP).resid.mean().var() / test.resid.var()
print(f"share of residual variance that is a stable household effect: {icc_resid:.2f}")

# %%
test_table.to_csv(REPORTS_DIR / "test_metrics.csv"); fair.round(3).to_csv(REPORTS_DIR / "test_fairness.csv", index=False)

# **Observation: the error is mostly *who the household is*, not month-to-month noise.**
# * Averaging each household over 10 months barely helps (MAE 50.2 → 46.8, R² 0.38 → 0.40).
# * A home's own bill moves by only about **14 kWh** (median SD) from month to month.
# * **90% of the leftover error is a stable household effect.** The model is consistently too high or too low *for a given home*, because of things the survey does not record: real appliance efficiency, actual usage habits, thermostat settings, appliance age.
#
# **This is the most useful finding for future work:** adding the household's **previous bill(s)** as an input would capture this stable household effect directly and should improve accuracy a lot. A deployed tool could ask *"what was your last bill?"*
#
# ## Summary of the final evaluation
# | Question | Answer |
# |---|---|
# | Accuracy on new homes | EBM MAE **50.2 kWh** [45.1, 56.5], median error 28 kWh, R² 0.38 |
# | EBM vs XGBoost / Ridge | no significant difference (paired bootstrap CIs include 0) |
# | Overfitting? | no: test ≈ CV |
# | Residual pattern | heteroscedastic (error grows with bill size), regression to the mean |
# | Fairness | best for typical homes (WAPE ≈ 33–37%), weaker for AC/solar/large homes (47–54%) |
# | Tariff band | exact 38%, ±1 band 81% |
# | 80% range | 84% coverage overall; lower for AC (76%) and solar (72%) homes |
# | Main limitation | 90% of the error is a stable household effect → future work: use past bills |
#
# **Next → Notebook 07:** explainable AI (EBM global and local, SHAP, LIME, permutation importance), checking whether the explanations agree with each other and with real-world knowledge.
