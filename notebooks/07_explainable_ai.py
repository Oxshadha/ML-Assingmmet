# %% [markdown]
# # 07 · Explainable AI: What Has the Model Learned, and Can We Trust It?
#
# We explain the model in **four independent ways** and check whether they tell the same story:
#
# | Method | Type | What it tells us |
# |---|---|---|
# | **EBM shape functions & term importance** | *glass-box*, exact | the actual curve the model uses for each feature, plus the 3 learned interactions |
# | **EBM local explanation** | exact, per household | why *this* house got *this* prediction (adds up exactly, in kWh) |
# | **SHAP (TreeExplainer) on XGBoost** | post-hoc, black-box model | does an independent black-box model rely on the same features? |
# | **LIME on EBM** | post-hoc, local surrogate | does an approximate method recover EBM's own exact explanation? |
# | **Permutation importance** | model-agnostic, on the test set | how much test error rises when a feature is scrambled |
#
# Then we do **sanity checks against real-world knowledge**:
# * Does the learned AC effect match physics?
# * Does seasonality match the April peak?
# * What does the model say about **solar** once wealth is held fixed? This is the confounding puzzle from NB02 (H3).

# %%
import sys, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib, shap
from scipy import stats
from sklearn.inspection import permutation_importance
from lime.lime_tabular import LimeTabularExplainer

from src.config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, TARGET, GROUP, FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.modeling import load_dataset, split
from src.predict import explain

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 170, "display.max_columns", 30)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"07_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

train, test = split(load_dataset())
Xte, yte = test[FEATURES], test[TARGET].to_numpy()
ebm_model = joblib.load(MODELS_DIR / "ebm.joblib"); xgb_model = joblib.load(MODELS_DIR / "xgboost.joblib")
prep, ebm = ebm_model.regressor_[:-1], ebm_model.regressor_[-1]
b = float(ebm.intercept_)
print(f"EBM terms: {len(ebm.term_names_)} ({sum('&' in t for t in ebm.term_names_)} interactions) | intercept on √ scale {b:.2f} → typical home {b*b:.0f} kWh")

# %% [markdown]
# ## 1. Global: which terms matter most? (EBM, exact)
# Importance = the average absolute contribution of each term across the training data (on the √kWh scale the model works in).

# %%
imp = pd.DataFrame({"term": ebm.term_names_, "importance": ebm.term_importances()}).sort_values("importance", ascending=False)
fig, ax = plt.subplots(figsize=(9, 9))
top = imp.head(20).iloc[::-1]
ax.barh(top.term, top.importance, color=["tab:orange" if "&" in t else "tab:blue" for t in top.term])
ax.set_xlabel("mean |contribution| (√kWh)"); ax.set_title("EBM term importance (orange = interaction)")
savefig("ebm_importance")
imp.head(15).round(3)

# %% [markdown]
# **Observation.** The model's top drivers are **AC hours**, **household size**, **fan hours**, **refrigerators**, **washing machine**, **number of ACs** and **water heating**. These are exactly the big electrical loads in a Sri Lankan home (cooling, refrigeration, hot water) plus the number of people using them.
#
# Wealth (spending) and location matter, but less than the appliances themselves. The 3 interactions are small compared to the main effects.


# %% [markdown]
# ## 2. Global: the learned shape of each important feature
# Each curve is what EBM adds for that feature value. To make it readable, the effect is converted to **kWh for a typical household**: (b + c)² − b². Shaded bands are ±2 standard deviations across EBM's 8 internal bagged models, so a wide band means the effect is uncertain.

# %%
def main_effect(name):
    i = ebm.term_names_.index(name); f = ebm.term_features_[i][0]
    sc, sd = ebm.term_scores_[i][1:-1], ebm.standard_deviations_[i][1:-1]
    bins = ebm.bins_[f][0]
    to_kwh = lambda c: (b + c) ** 2 - b ** 2
    if isinstance(bins, dict):
        labels = sorted(bins, key=bins.get)
        return "cat", labels, to_kwh(sc[:len(labels)]), to_kwh(sc[:len(labels)] - 2 * sd[:len(labels)]), to_kwh(sc[:len(labels)] + 2 * sd[:len(labels)])
    edges = np.asarray(bins, float)
    return "num", edges, to_kwh(sc), to_kwh(sc - 2 * sd), to_kwh(sc + 2 * sd)

mains = [t for t in imp.term if "&" not in t][:12]
fig, axes = plt.subplots(3, 4, figsize=(20, 13)); axes = axes.ravel()
for ax, name in zip(axes, mains):
    kind, x, y, lo, hi = main_effect(name)
    if kind == "cat":
        ax.bar(range(len(x)), y, yerr=[y - lo, hi - y], color="tab:purple", capsize=2)
        ax.set_xticks(range(len(x))); ax.set_xticklabels([str(v)[:14] for v in x], rotation=70, fontsize=7)
    else:
        xs = np.concatenate([[x[0] - (x[1] - x[0] if len(x) > 1 else 1)], x])
        ax.step(xs, y, where="post"); ax.fill_between(xs, lo, hi, step="post", alpha=.2)
        lim = np.percentile(train[name].dropna(), 99); ax.set_xlim(xs[0], max(lim, xs[1]))
    ax.axhline(0, color="k", lw=.7); ax.set_title(name, fontsize=10); ax.set_ylabel("kWh effect")
savefig("ebm_shapes")

# %% [markdown]
# **Reading the curves (all effects in kWh for a typical household):**
# * **AC hours:** rises steeply for the first ~10 hours per week, then keeps climbing more slowly, up to **+115 kWh** for heavy users. AC is the single largest controllable load.
# * **Household size:** a steady staircase from −17 kWh (1 person) to +40 kWh (9 people). Each extra person adds only ~6–8 kWh, which is the "shared appliances" economy of scale from NB02 (H5).
# * **Fan hours:** rises up to ~250 h/week, then **flattens**. Diminishing returns: fans are small loads.
# * **Refrigerators:** no fridge = −24 kWh, one = +4, two or more = +15. A fridge is a constant 24/7 base load.
# * **Spending:** rises up to about Rs 110,000/month, then **plateaus**. Beyond a point, richer homes do not use proportionally more electricity.
# * **Water heating:** electric geyser **+11 kWh**. "Solar heater" shows **+18 kWh**: most likely these homes are larger and wealthier in ways the other features do not fully capture, or the heater uses grid backup on cloudy days. This shape should *not* be read as "solar heaters raise bills".
# * The bands are narrow for common values and wide where data is sparse (e.g. 4+ ACs, 300+ fan-hours). EBM shows honestly where it is unsure.


# %% [markdown]
# ## 3. The interactions EBM chose
# Optuna allowed 3 pairwise interactions. Each one is a heatmap: the *extra* effect on top of the two main effects.

# %%
pairs = [i for i, t in enumerate(ebm.term_names_) if "&" in t]
fig, axes = plt.subplots(1, len(pairs), figsize=(7 * len(pairs), 5))
for ax, i in zip(np.atleast_1d(axes), pairs):
    f1, f2 = ebm.term_features_[i]; sc = ebm.term_scores_[i][1:-1, 1:-1]
    def lab(f, n):
        bb = ebm.bins_[f][-1] if len(ebm.bins_[f]) > 1 else ebm.bins_[f][0]
        return sorted(bb, key=bb.get)[:n] if isinstance(bb, dict) else [f"≤{v:.0f}" for v in bb][:n] + [">"] * max(0, n - len(bb))
    sns.heatmap(pd.DataFrame(sc, index=lab(f1, sc.shape[0]), columns=lab(f2, sc.shape[1])), cmap="RdBu_r", center=0, ax=ax)
    ax.set_title(ebm.term_names_[i]); ax.set_ylabel(FEATURES and ebm.feature_names_in_[f1]); ax.set_xlabel(ebm.feature_names_in_[f2])
savefig("ebm_interactions")

# %% [markdown]
# **Observation.** The interaction heatmaps adjust the main effects by only a few units in specific corners (e.g. particular combinations of AC use with other features). This confirms NB02: interactions exist, but they are **second-order**. Most of the behaviour is explained by the one-feature curves, which keeps the model easy to read.


# %% [markdown]
# ## 4. Sanity checks against real-world knowledge
# ### 4a. Does the AC effect match physics?
# Physics (NB04): a split AC draws about **1 kW**, so each weekly hour of AC adds about **1 kWh × 30/7 ≈ 4.3 kWh per month**. We take every test home, change only `ac_hours_week` from 0 to 35 h (5 h/day), and measure the kWh change the model predicts.

# %%
base = Xte.copy(); base["n_acs"] = np.maximum(base.n_acs, 1)
p0 = ebm_model.predict(base.assign(ac_hours_week=0)); p35 = ebm_model.predict(base.assign(ac_hours_week=35))
per_hour = (p35 - p0) / 35
print(f"model: +{np.median(p35 - p0):.0f} kWh/month for 5 h/day of AC (median over homes) = {np.median(per_hour):.2f} kWh per weekly AC hour")
print(f"physics estimate: {1.0 * 30 / 7:.2f} kWh per weekly AC hour")

# %% [markdown]
# **Observation.**
# * The model learned **+69 kWh/month for 5 h/day of AC**, i.e. ≈ **2.0 kWh per weekly AC hour**. A simple physics estimate gives 4.3.
# * The model is the **same order of magnitude** as physics, and lower for plausible reasons:
#   1. **Inverter ACs** (common in newer homes) draw well under 1 kW on average once the room is cool.
#   2. **Self-reported hours** tend to be over-estimated.
#   3. Part of the AC effect is carried by the separate `n_acs` term.
# * A model that disagreed with physics by 10× would be a red flag. This one passes the sanity check.


# %% [markdown]
# ### 4b. Seasonality and 4c. the solar puzzle

# %%
months = pd.DataFrame({m: ebm_model.predict(Xte.assign(month=m)) for m in range(1, 11)})
season = (months.mean() / months.mean().mean() - 1) * 100
solar_on = ebm_model.predict(Xte.assign(has_solar=1)); solar_off = ebm_model.predict(Xte.assign(has_solar=0))
fig, ax = plt.subplots(1, 2, figsize=(15, 4))
ax[0].bar(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"], season, color="tab:orange")
ax[0].set_ylabel("% vs average month"); ax[0].set_title("Learned seasonal effect (same homes, only month changed)")
sns.histplot(solar_on - solar_off, bins=50, ax=ax[1]); ax[1].axvline(0, color="k")
ax[1].set_title("Effect of switching solar ON for each test home, all else equal"); ax[1].set_xlabel("kWh change")
savefig("sanity_season_solar")
print(f"solar, all else equal: median {np.median(solar_on - solar_off):+.1f} kWh/month "
      f"(raw comparison in NB02 was +127 kWh: solar homes used 222 vs 95 kWh)")

# %% [markdown]
# **Observation (seasonality).**
# * January and February are the **lowest** months (−7% and −4%). There is a rise into **April–May** (+2%), matching the hot-season peak seen in NB01.
# * October is also high (+2.5%). This is partly not weather: Sri Lanka's tariff **cuts in March and July 2024** made electricity cheaper, and use drifted upward through the year (NB01 chart). A calendar month in one year cannot separate *season* from *tariff period*. This is a known limitation of using a single year.
# * Overall the month effect is **small (±7%)**, matching NB01's small Friedman effect size (W = 0.09).
#
# **Observation (the solar puzzle, NB02 H3 resolved).**
# * Raw comparison: solar homes use **+127 kWh** more.
# * The model, holding everything else fixed: **+9 kWh**. So **~93% of the raw gap was confounding**: solar owners are bigger, richer, AC-owning homes.
# * The small remaining +9 kWh is consistent with LECO billing **grid imports** (gross use) for many solar homes, so panels do not reduce the *billed* units much in this data.
# * This is a good example of why we needed a multivariable, explainable model.


# %% [markdown]
# ## 5. Local explanations: why did *this* household get *this* prediction?
# Three real test households: a low user, a typical one and a high user. The bars add up **exactly** to the prediction, starting from the typical-home baseline.

# %%
order = np.argsort(ebm_model.predict(Xte))
examples = {"low prediction": order[len(order) // 20], "typical": order[len(order) // 2], "high prediction": order[-len(order) // 20]}
fig, axes = plt.subplots(1, 3, figsize=(21, 6))
for ax, (title, i) in zip(axes, examples.items()):
    e = explain(Xte.iloc[[i]]); t = pd.DataFrame(e["terms"]).head(8).iloc[::-1]
    ax.barh(t.term, t.kwh_effect, color=np.where(t.kwh_effect > 0, "tab:red", "tab:blue"))
    ax.axvline(0, color="k", lw=.7)
    ax.set_title(f"{title}: predicted {e['predicted_kwh']:.0f} kWh (actual {yte[i]:.0f})\nbaseline {e['baseline_kwh']:.0f} kWh + effects")
    ax.tick_params(axis="y", labelsize=8)
savefig("local_examples")
chk = [abs(explain(Xte.iloc[[i]])["baseline_kwh"] + sum(t["kwh_effect"] for t in explain(Xte.iloc[[i]])["terms"]) - ebm_model.predict(Xte.iloc[[i]])[0]) for i in range(200)]
print(f"additivity check on 200 homes: max |baseline + Σ effects − prediction| = {max(chk):.2e} kWh")

# %% [markdown]
# **Observation.**
# * For each household, the explanation names the concrete reasons: e.g. the high user's many AC hours and large family push the bill up, while the low user's lack of fridge and washing machine and small household push it down.
# * The **additivity check** is exact to 10⁻¹³ kWh (floating-point precision). The explanation shown in the app is **exactly** what the model computes, not an approximation.


# %% [markdown]
# ## 6. SHAP on the black-box XGBoost: does it rely on the same things?
# **SHAP** (SHapley Additive exPlanations) splits a prediction fairly among the features, using game theory. `TreeExplainer` computes it exactly for tree models. One-hot columns are summed back to their original feature so the results are comparable with EBM.

# %%
xprep, xgb = xgb_model.regressor_[:-1], xgb_model.regressor_[-1]
sample = Xte.sample(2000, random_state=0)
Z = xprep.transform(sample); names = xprep.get_feature_names_out()
sv = shap.TreeExplainer(xgb).shap_values(Z)
orig = [next((c for c in CATEGORICAL_FEATURES if n.startswith(c + "_")), n) for n in names]
sv_feat = pd.DataFrame(sv, columns=orig).T.groupby(level=0).sum().T
shap_imp = sv_feat.abs().mean().sort_values(ascending=False)
fig, ax = plt.subplots(1, 2, figsize=(18, 7))
shap_imp.head(15).iloc[::-1].plot.barh(ax=ax[0], color="tab:green"); ax[0].set_title("XGBoost: mean |SHAP| (√kWh)")
plt.sca(ax[1]); shap.summary_plot(sv, pd.DataFrame(Z, columns=names), max_display=12, show=False, plot_size=None)
ax[1].set_title("SHAP beeswarm: XGBoost (red = high feature value)")
savefig("shap_xgboost")

# %% [markdown]
# **Observation.** SHAP on the independent black-box XGBoost ranks the **same features at the top**: AC hours, household size, fridges, fan hours, washing machine, number of ACs. The beeswarm shows the same *directions* as EBM's curves: high AC hours, more people and more fridges all push predictions up.


# %% [markdown]
# ## 7. Permutation importance on the test set (model-agnostic)
# Shuffle one feature's values across test homes and measure **how much MAE gets worse**. If the error does not rise, the model does not really need that feature. Repeated 5 times.

# %%
pi = permutation_importance(ebm_model, Xte, yte, scoring="neg_mean_absolute_error", n_repeats=5, random_state=0, n_jobs=-1)
perm = pd.DataFrame({"feature": FEATURES, "MAE_increase": pi.importances_mean, "sd": pi.importances_std}).sort_values("MAE_increase", ascending=False)
fig, ax = plt.subplots(figsize=(9, 7))
p = perm.head(15).iloc[::-1]; ax.barh(p.feature, p.MAE_increase, xerr=p.sd, color="tab:red")
ax.set_xlabel("increase in test MAE when shuffled (kWh)"); ax.set_title("Permutation importance: EBM on the test set")
savefig("permutation")
perm.head(12).round(2)

# %% [markdown]
# **Observation.**
# * Shuffling **AC hours** raises test MAE by **3.4 kWh**, by far the most. Next come household size, fridges, fan hours, number of ACs and fans (1.2–1.9 kWh each).
# * Location (`csc_area`) matters more here (0.6 kWh) than in EBM's own importance. It is a *group* of 23 levels, and scrambling it removes regional information that no other feature carries.


# %% [markdown]
# ## 8. LIME: can an approximate method recover EBM's exact explanation?
# **LIME** fits a small linear model around one household, using made-up neighbours, and reads off its weights. Because EBM's *true* explanation is known exactly, we can test how faithful LIME is. On a black box we could never check this.

# %%
cat_idx = [FEATURES.index(c) for c in CATEGORICAL_FEATURES]
cat_names = {i: sorted(train[c].astype(str).unique()) for i, c in zip(cat_idx, CATEGORICAL_FEATURES)}
def encode(df):
    a = df[FEATURES].copy()
    for i, c in zip(cat_idx, CATEGORICAL_FEATURES): a[c] = a[c].map({v: k for k, v in enumerate(cat_names[i])})
    return a.astype(float).fillna(a.median(numeric_only=True)).to_numpy()
def decode(arr):
    d = pd.DataFrame(arr, columns=FEATURES)
    for i, c in zip(cat_idx, CATEGORICAL_FEATURES): d[c] = [cat_names[i][int(round(v)) % len(cat_names[i])] for v in d[c]]
    return d
lime_exp = LimeTabularExplainer(encode(train.sample(5000, random_state=0)), feature_names=FEATURES, categorical_features=cat_idx,
                                categorical_names=cat_names, mode="regression", random_state=0, discretize_continuous=True)
agree = []
for i in np.random.default_rng(1).choice(len(Xte), 30, replace=False):
    ex = lime_exp.explain_instance(encode(Xte.iloc[[i]])[0], lambda a: ebm_model.predict(decode(a)), num_features=8, num_samples=2000)
    lime_top = {FEATURES[k] for k, _ in ex.as_map()[1]}
    ebm_terms = pd.DataFrame(explain(Xte.iloc[[i]])["terms"])
    ebm_main = ebm_terms[~ebm_terms.term.str.contains("&")].head(8).term
    agree.append(len(lime_top & set(ebm_main)) / 8)
    if len(agree) == 1:
        ex.as_pyplot_figure(); plt.title(f"LIME explanation for one test home (predicted {ebm_model.predict(Xte.iloc[[i]])[0]:.0f} kWh)"); savefig("lime_example")
print(f"LIME vs EBM exact: average overlap of the top-8 features = {np.mean(agree):.0%} (over 30 homes)")

# %% [markdown]
# **Observation.**
# * LIME recovers only **about 65%** of EBM's true top-8 features for a given home.
# * LIME's answer depends on random neighbours and on how it discretises the features, so it is an **approximation**, sometimes a rough one.
# * This is a strong practical argument for the glass-box choice. With a black box we would have to *trust* LIME or SHAP. With EBM we can show the **exact** reasons and use LIME only as a comparison.


# %% [markdown]
# ## 9. Do the methods agree overall?
# Spearman rank correlation between the feature rankings of the three global methods.

# %%
ebm_feat = imp[~imp.term.str.contains("&")].set_index("term").importance
comp = pd.DataFrame({"EBM importance": ebm_feat, "SHAP (XGBoost)": shap_imp, "Permutation (EBM, test)": perm.set_index("feature").MAE_increase}).dropna()
rank_corr = comp.corr(method="spearman")
fig, ax = plt.subplots(1, 2, figsize=(16, 6))
sns.heatmap(rank_corr, annot=True, fmt=".2f", cmap="Greens", vmin=0, vmax=1, ax=ax[0]); ax[0].set_title("Rank agreement between explanation methods")
(comp.rank(ascending=False).head(31).sort_values("EBM importance").head(10)).plot.barh(ax=ax[1]); ax[1].invert_yaxis()
ax[1].set_xlabel("rank (1 = most important)"); ax[1].set_title("Top-10 features (by EBM) and their rank in each method")
savefig("method_agreement")
rank_corr.round(3)

# %%
comp.round(4).to_csv(REPORTS_DIR / "xai_importance_comparison.csv")

# **Observation.**
# * **EBM's importance and SHAP on XGBoost agree very strongly (Spearman ρ = 0.93)**: two different model types learned the same drivers.
# * Permutation importance agrees well with both (ρ ≈ 0.78). It differs mainly for the location group and for small binary features.
#
# ## Summary of the explainability analysis
# | Question | Finding |
# |---|---|
# | What drives a Sri Lankan household's bill? | **AC use**, household size, fan use, fridges, washing machine, number of ACs, water heating |
# | Are the learned shapes sensible? | Yes: monotonic, with diminishing returns (fans, spending) and a clear fridge base load |
# | Does the AC effect match physics? | Same order (2.0 vs 4.3 kWh per weekly hour), lower for explainable reasons |
# | Seasonality? | Small (±7%): low Jan–Feb, higher Apr–May; partly mixed with 2024 tariff cuts |
# | Solar puzzle (NB02 H3) | ~93% of the raw gap was confounding; the solar effect, all else equal, is only +9 kWh |
# | Are the explanations exact? | Yes: additive to 10⁻¹³ kWh |
# | Do other methods agree? | SHAP-XGB vs EBM ρ = 0.93; permutation ρ ≈ 0.78; LIME recovers ~65% (approximate) |
#
# **Conclusion:** the model relies on the physically meaningful drivers of electricity use, agrees with an independent black-box model, and gives exact, checkable explanations. That is the evidence that makes it trustworthy enough to deploy.
