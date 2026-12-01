# %% [markdown]
# # 04 · Preprocessing Part 2: Feature Engineering, Categorical Encoding & Scaling
#
# Notebook 03 fixed the target transform, outlier rule and imputation. This notebook answers three more questions, again **by experiment**:
#
# | Part | Question | Options |
# |---|---|---|
# | A | Do domain-based ("engineering estimate") features help? | raw survey features · raw + engineered |
# | B1 | Ordered categories (class A–E, building age): how to encode? | one-hot · ordinal codes |
# | B2 | Location (23 LECO areas): how to encode? | one-hot · target encoding · drop location |
# | B3 | Rare categories (few households): merge them? | keep all levels · merge levels < 1% into "infrequent" |
# | C | Do we need to standardise numbers? Which scaler? | none · StandardScaler · RobustScaler · log + StandardScaler |
#
# Same protocol as Notebook 03: training households only, 5-fold GroupKFold × 2, errors in real kWh, Nadeau–Bengio corrected t-test, and the rule **"change only if significantly better, otherwise keep the simpler option"**.
#
# Every transformer (encoder, scaler, imputer) sits **inside the pipeline**, so it is fitted on the training folds only. Fitting it on all the data first would leak validation information.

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
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder, RobustScaler,
                                   StandardScaler, TargetEncoder)

from src.config import (FIGURES_DIR, TARGET, GROUP, CATEGORICAL_FEATURES, NUMERIC_FEATURES,
                        FEATURES, TARGET_TRANSFORM, IMPUTE_ADD_FLAG)
from src.features import add_engineered_features, ENGINEERED_FEATURES, ORDINAL_LEVELS, ordinal_codes
from src.modeling import load_dataset, split
from src.evaluation import repeated_group_cv, compare_to_reference

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 160, "display.max_columns", 30)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"04_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

train, _test_locked = split(load_dataset())          # dataset already follows NB01 + NB03 cleaning decisions
X, y, groups = train[FEATURES], train[TARGET].to_numpy(), train[GROUP].to_numpy()
print(f"target transform from NB03: {TARGET_TRANSFORM} | missing-flag: {IMPUTE_ADD_FLAG} | rows {len(train):,}")

# %% [markdown]
# ### A flexible pipeline builder
# One function builds every variant, so the variants differ **only** in the option being tested.

# %%
_T = {"raw": (None, None), "sqrt": (np.sqrt, np.square), "log1p": (np.log1p, np.expm1)}[TARGET_TRANSFORM]

def build(model="ridge", engineered=False, ordinal=(), location="onehot", min_freq=None, scaler="standard"):
    nums = NUMERIC_FEATURES + (ENGINEERED_FEATURES if engineered else [])
    onehot_cats = [c for c in CATEGORICAL_FEATURES if c not in ordinal and not (c == "csc_area" and location != "onehot")]
    num_steps = [("imp", SimpleImputer(strategy="median", add_indicator=IMPUTE_ADD_FLAG))]
    if scaler == "log+standard":
        num_steps += [("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")), ("sc", StandardScaler())]
    elif scaler == "standard":
        num_steps += [("sc", StandardScaler())]
    elif scaler == "robust":
        num_steps += [("sc", RobustScaler())]
    blocks = [("cat", OneHotEncoder(handle_unknown="infrequent_if_exist" if min_freq else "ignore",
                                    min_frequency=min_freq, sparse_output=False), onehot_cats),
              ("num", Pipeline(num_steps), nums)]
    for c in ordinal:
        blocks.append((f"ord_{c}", Pipeline([
            ("code", FunctionTransformer(lambda s, c=c: ordinal_codes(s.iloc[:, 0], ORDINAL_LEVELS[c]).to_frame(), feature_names_out="one-to-one")),
            ("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), [c]))
    if location == "target":
        blocks.append(("loc_te", TargetEncoder(target_type="continuous", random_state=0), ["csc_area"]))
    steps = [("fe", FunctionTransformer(add_engineered_features))] if engineered else []
    steps.append(("prep", ColumnTransformer(blocks)))
    steps.append(("m", Ridge(alpha=1.0) if model == "ridge"
                  else HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=0)))
    pipe = Pipeline(steps)
    return (lambda: TransformedTargetRegressor(regressor=pipe, func=_T[0], inverse_func=_T[1])) if _T[0] else (lambda: pipe)

def run(options: dict, reference: str):
    res = {f"{m} · {name}": repeated_group_cv(build(model=m.lower(), **kw), X, y, groups)
           for name, kw in options.items() for m in ["Ridge", "HGB"]}
    table = pd.concat([compare_to_reference({k: v for k, v in res.items() if k.startswith(m)}, f"{m} · {reference}")
                       for m in ["Ridge", "HGB"]])
    return res, table

def boxplot_results(results, title, name):
    long = pd.concat([r.assign(option=k) for k, r in results.items()])
    fig, ax = plt.subplots(figsize=(11, 0.6 * len(results) + 1.5))
    sns.boxplot(data=long, y="option", x="MAE", ax=ax, color="tab:cyan"); sns.stripplot(data=long, y="option", x="MAE", ax=ax, color="k", size=3)
    ax.set_title(title); ax.set_xlabel("MAE (kWh) over 10 CV folds - lower is better"); savefig(name)

# %% [markdown]
# ## A · Domain-driven feature engineering
# **Real-world intuition.** An energy auditor estimates a bill bottom-up: *monthly kWh ≈ Σ power × hours* for each appliance. The survey gives hours for ACs, fans and lights, and counts for fridges, so we can build:
#
# | feature | formula | intuition |
# |---|---|---|
# | `est_ac_kwh_month` | AC hours/week × 1.0 kW × 30/7 | an AC is the single biggest load in a Sri Lankan home |
# | `est_fan_kwh_month` | fan hours/week × 0.07 kW × 30/7 | fans run for many hours, but each one is small |
# | `est_lighting_kwh_month` | Σ bulb W × hours × 30/7 | LED vs incandescent matters |
# | `est_fridge_kwh_month` | fridges × 30 kWh | runs 24/7: a constant base load |
# | `est_appliance_kwh_month` | sum of the four above | rough engineering estimate of the bill |
# | `expenditure_per_person` | spending ÷ members | **wealth** is better measured per person than in total |
# | `floor_area_per_person`, `rooms_per_person` | size ÷ members | crowding: a large house for a few people means more space to light and cool |
#
# The power values are typical nameplate approximations. The model can re-weight them, so they need to be *directionally* right, not exact.

# %%
fe = add_engineered_features(train)
hh = fe.groupby(GROUP).agg({**{f: "first" for f in ENGINEERED_FEATURES + ["n_fans", "n_acs"]}, TARGET: "mean"})
rows = [{"feature": f, "spearman_rho": stats.spearmanr(hh[f], hh[TARGET], nan_policy="omit")[0]} for f in ENGINEERED_FEATURES + ["n_fans", "n_acs"]]
pd.DataFrame(rows).sort_values("spearman_rho", ascending=False).round(3)

# %%
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].hexbin(np.log1p(hh.est_appliance_kwh_month), np.log1p(hh[TARGET]), gridsize=40, cmap="viridis", mincnt=1)
lim = [0, 7.5]; ax[0].plot(lim, lim, "r--", label="estimate = actual"); ax[0].legend()
ax[0].set_xlabel("log(1 + engineering estimate kWh)"); ax[0].set_ylabel("log(1 + actual kWh)"); ax[0].set_title("Bottom-up estimate vs actual bill (per household)")
ratio = (hh[TARGET] / hh.est_appliance_kwh_month.replace(0, np.nan)).dropna()
sns.histplot(np.log10(ratio), bins=60, ax=ax[1]); ax[1].axvline(0, color="r", ls="--")
ax[1].set_xlabel("log10(actual / estimate)"); ax[1].set_title(f"Actual is a median of {ratio.median():.1f}× the estimate")
savefig("engineering_estimate")

# %% [markdown]
# **Observation.**
# * The bottom-up estimate is the **single strongest predictor** so far (ρ = 0.535, vs 0.507 for the best raw feature, number of fans). Adding up end-uses with simple physics works.
# * The chart shows the real bill is usually **larger than the estimate**, because the estimate leaves out TVs, irons, rice cookers, pumps and so on. The two still move together.
# * The per-person ratios have weak correlations on their own (ρ = 0.08–0.19).


# %%
resA, tabA = run({"raw features": {}, "raw + engineered": {"engineered": True}}, "raw features")
tabA.round(4)

# %%
boxplot_results(resA, "A: engineered features", "A_engineered")

# %% [markdown]
# **Observation.** Adding the engineered features does **not** improve cross-validated error for either model (Ridge +0.07, HGB −0.16 kWh; p > 0.5).
#
# **Why?** Most of them are **rescaled copies of existing columns**: `est_ac_kwh_month` = AC hours × a constant. A model can already learn "more AC hours → more kWh" from `ac_hours_week`, so multiplying by 1 kW adds no new information. The sum and the ratios are combinations the boosting model can already build from its splits.
#
# **Decision: do not add the engineered features to the model.** The evidence shows no gain, and fewer inputs keep the app and its explanations simpler. The *idea* is still valuable: it confirms that the survey's physical quantities really do drive the bill, and we use it to sanity-check the model's explanations in Notebook 07.


# %% [markdown]
# ## B1 · Encoding ordered categories
# `socio_economic_class` (E < D < C < B < A) and `built_period` (older → newer) have a **natural order**.
# * **One-hot** makes one 0/1 column per level. It is flexible, but it ignores the order and uses more parameters.
# * **Ordinal codes** (E = 0 … A = 4) use a single column that keeps the order. That is efficient for a linear model *if* the effect rises roughly evenly from level to level. "Unknown" building age becomes missing and is imputed.

# %%
resB1, tabB1 = run({"one-hot": {}, "ordinal (class, built)": {"ordinal": ("socio_economic_class", "built_period")}}, "one-hot")
tabB1.round(4)

# %% [markdown]
# **Observation.** Ordinal codes are slightly better, but **not significantly** (Ridge p = 0.20, HGB p = 0.86).
#
# **Decision: keep one-hot.** There is no evidence for a change, and one-hot needs no special handling of the "Unknown" building age. EBM, the main candidate, handles categories natively and plots one bar per class, so the A–E order is still visible in its explanation.


# %% [markdown]
# ## B2 · Encoding location (23 LECO areas)
# * **One-hot:** 23 sparse columns. Small areas get noisy estimates.
# * **Target encoding:** replace each area by its (smoothed) average log-kWh. sklearn's `TargetEncoder` uses **internal cross-fitting**: a row's own target is never used to encode that row, which prevents leakage. Smoothing pulls small areas towards the overall mean.
# * **Drop location:** tests whether location adds anything beyond the house and appliance features.

# %%
resB2, tabB2 = run({"one-hot": {}, "target encoding": {"location": "target"}, "no location": {"location": "drop"}}, "one-hot")
tabB2.round(4)

# %% [markdown]
# **Observation.**
# * **Removing location makes the linear model significantly worse** (+0.55 kWh, p = 0.043). Where you live matters: urban Colombo suburbs use more than southern coastal towns (NB02), even after accounting for the house and its appliances.
# * Target encoding is not better than one-hot (Ridge +0.25, HGB −0.21; both p > 0.19).
#
# **Decision: keep location, one-hot encoded.** With 23 areas of 40–500 homes each, one-hot has enough data per level, so the extra complexity of target encoding is not needed.


# %% [markdown]
# ## B3 · Rare categories
# Some levels are tiny. For example, *"Gas / firewood / other"* water heating covers only ~1% of homes, and some house types have fewer than 30 homes. A one-hot column for a tiny group is learned from very few rows and can overfit. `min_frequency = 1%` merges such levels into one "infrequent" column.

# %%
for c in CATEGORICAL_FEATURES:
    share = train.drop_duplicates(GROUP)[c].value_counts(normalize=True)
    print(f"{c:<22} levels={len(share):2d}  levels < 1% of households: {list(share[share < .01].index)}")
resB3, tabB3 = run({"all levels": {}, "merge < 1%": {"min_freq": 0.01}}, "all levels")
tabB3.round(4)

# %% [markdown]
# **Observation.** Only **one** level is rare (`Gas / firewood / other` water heating). Merging a single level into "infrequent" just renames it, so the results are **identical** (difference exactly 0).
#
# **Decision: no merging.** The design already grouped rare house types into "Other" during data preparation.


# %%
boxplot_results({**resB1, **resB2, **resB3}, "B: categorical encoding experiments", "B_encoding")

# %% [markdown]
# ## C · Scaling / standardisation
# **Which models need scaling?**
# * **Ridge (linear + L2 penalty):** yes. The penalty punishes large coefficients, so a feature measured in rupees (≈ 70,000) and one measured in counts (≈ 3) would be penalised very differently. Scaling puts them on equal footing.
# * **Tree models (HGB, XGBoost, Random Forest) and EBM:** no. They only ask "is x above a threshold?", and rescaling x does not change which rows fall on which side.
#
# Options for Ridge: no scaling · **StandardScaler** (mean 0, sd 1) · **RobustScaler** (median / IQR, less affected by extreme values such as 28 ACs) · **log1p then StandardScaler** (compresses long-tailed counts and hours first).

# %%
resC = {f"Ridge · {s}": repeated_group_cv(build("ridge", scaler=s), X, y, groups) for s in ["none", "standard", "robust", "log+standard"]}
tabC = compare_to_reference(resC, "Ridge · standard")
tabC.round(4)

# %%
boxplot_results(resC, "C: scaling for the linear model", "C_scaling")

# %% [markdown]
# **Observation.**
# * **No scaling, StandardScaler and RobustScaler give practically identical results** (difference ≈ 0.0002 kWh). With about 25,000 rows, Ridge's small penalty (α = 1) barely constrains the coefficients, so their scale hardly matters.
# * **log1p + StandardScaler is significantly better: −2.9 kWh MAE, p = 0.012, and R² rises from 0.25 to 0.36.** The log compresses long-tailed counts and hours (e.g. 1 → 2 ACs is a big change; 20 → 21 is not). That lets a straight-line model capture the *diminishing returns* we saw in NB02's binned plots.
#
# **Decision:** the **linear baseline uses log1p + StandardScaler** on numeric features. This gives a stronger, fairer baseline, so any win by the advanced models in NB05 is a real win.


# %% [markdown]
# **Proof that tree models do not need scaling.** We fit the same gradient-boosting model with and without StandardScaler and compare the predictions directly.

# %%
from sklearn.model_selection import GroupKFold
tr, va = next(GroupKFold(5).split(X, y, groups))
p_none = build("hgb", scaler="none")().fit(X.iloc[tr], y[tr]).predict(X.iloc[va])
p_std = build("hgb", scaler="standard")().fit(X.iloc[tr], y[tr]).predict(X.iloc[va])
print(f"max |difference| between predictions: {np.max(np.abs(p_none - p_std)):.6f} kWh")
print(f"MAE without scaling {np.mean(np.abs(y[va]-p_none)):.4f} | with scaling {np.mean(np.abs(y[va]-p_std)):.4f}")

# %%
pd.concat({"A": tabA, "B1": tabB1, "B2": tabB2, "B3": tabB3, "C": tabC}, names=["experiment"]).round(4) \
  .to_csv(FIGURES_DIR.parent / "feature_encoding_experiments.csv")

# **Observation.** The predictions are **exactly identical** (max difference 0.000000 kWh). Tree splits depend only on the *order* of values, and scaling does not change the order.
#
# **Decision:** **no scaling for tree models or EBM**. It would add a step with zero effect.

# %% [markdown]
# ## Summary of Notebook 04 decisions
# | Part | Evidence | Decision |
# |---|---|---|
# | A engineered features | strongest single correlation (0.535), but no CV gain (p > 0.5) | not added; used later to sanity-check explanations |
# | B1 ordered categories | ordinal ≈ one-hot (p ≥ 0.2) | one-hot |
# | B2 location | dropping it hurts (p = 0.043); target encoding not better | keep, one-hot |
# | B3 rare levels | identical results | no merging |
# | C scaling (linear) | log1p + standard: −2.9 kWh, p = 0.012 | linear baseline uses log1p + StandardScaler |
# | C scaling (trees) | predictions identical | no scaling for trees / EBM |
#
# **Final preprocessing pipeline** (fitted inside each training fold):
# `median imputation → one-hot categories → (linear models only: log1p + StandardScaler)` → model trained on **√kWh**.
#
# **Next → Notebook 05:** which model architecture?
