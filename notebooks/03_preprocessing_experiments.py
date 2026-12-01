# %% [markdown]
# # 03 · Preprocessing Part 1: Data Cleaning Experiments
#
# Notebooks 01–02 left four open questions. Here **each one is decided by an experiment, not by opinion**:
#
# | Exp | Question | Options compared |
# |---|---|---|
# | E1 | Should we transform the skewed target? | raw kWh · √kWh · log(1+kWh) |
# | E2 | What should we do with extreme bills? | keep · drop > 1,500 kWh · drop > 99.5th pct · Tukey fences on log · winsorise 1–99% · drop near-vacant (< 5 kWh) |
# | E3 | How should we fill missing floor area / expenditure? | median · median + "missing" flag · KNN · iterative (MICE) · model-native |
# | E4 | Do the weak features help or hurt? | all features · without the 4 weakest · without 6 weak |
#
# ### How every experiment is run (same rules for all)
# * **Training households only.** The test set from NB02 is still locked.
# * **5-fold GroupKFold × 2 repeats** = 10 scores per option. Whole households are held out in each fold.
# * An option may change **only the training folds**. Validation folds always contain *all* the real rows, including extreme bills, so an option cannot "win" by making the exam easier.
# * Errors are always measured in **real kWh**, even when the model trains on a transformed target.
# * **Two probe models:** Ridge regression (a linear model, sensitive to preprocessing) and a histogram gradient-boosting model (a fast non-linear model). A choice is only trusted if it does not hurt either.
# * **Statistics:** the Nadeau–Bengio *corrected* paired t-test against the reference option. CV folds share training data, so a normal t-test would be over-confident.
# * **Decision rule (fixed before looking at results):** take an option only if it lowers MAE **and** p < 0.05. Otherwise keep the **simplest** option (Occam's razor).

# %%
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import INTERIM_FILE, FIGURES_DIR, TARGET, GROUP, CATEGORICAL_FEATURES, NUMERIC_FEATURES, FEATURES
from src.data_prep import clean_dataset
from src.modeling import split
from src.evaluation import repeated_group_cv, compare_to_reference

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 160, "display.max_columns", 30)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"03_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

# Data: NB01 decisions (2024 window, no zero / missing targets) but NO upper outlier cut yet (that is E2)
full = pd.read_csv(INTERIM_FILE)
data, info = clean_dataset(full, max_kwh=None)
for c in CATEGORICAL_FEATURES: data[c] = data[c].astype(str)
train, _test_locked = split(data)
X, y, groups = train[FEATURES], train[TARGET].to_numpy(), train[GROUP].to_numpy()
print(info); print(f"training rows: {len(train):,}  households: {train[GROUP].nunique():,}")

# %% [markdown]
# ### Probe models
# Both models use exactly the same features. Only the preprocessing step under test changes.

# %%
def num_imputer(kind):
    return {"median": SimpleImputer(strategy="median"),
            "median+flag": SimpleImputer(strategy="median", add_indicator=True),
            "knn": Pipeline([("s", StandardScaler()), ("i", KNNImputer(n_neighbors=10))]),
            "iterative": IterativeImputer(max_iter=10, random_state=0),
            "native": "passthrough"}[kind]

def prep(imputer="median", scale=False, features=FEATURES):
    cats = [c for c in CATEGORICAL_FEATURES if c in features]
    nums = [c for c in NUMERIC_FEATURES if c in features]
    num_steps = [("imp", num_imputer(imputer))] + ([("sc", StandardScaler())] if scale else [])
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
                              ("num", Pipeline(num_steps), nums)])

TRANSFORMS = {"raw": (None, None), "sqrt": (np.sqrt, np.square), "log1p": (np.log1p, np.expm1)}

def ridge(transform="log1p", imputer="median", features=FEATURES):
    f, inv = TRANSFORMS[transform]
    pipe = Pipeline([("prep", prep(imputer, scale=True, features=features)), ("m", Ridge(alpha=1.0))])
    return (lambda: TransformedTargetRegressor(regressor=pipe, func=f, inverse_func=inv)) if f else (lambda: pipe)

def hgb(transform="log1p", imputer="median", features=FEATURES):
    f, inv = TRANSFORMS[transform]
    pipe = Pipeline([("prep", prep(imputer, features=features)),
                     ("m", HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=0))])
    return (lambda: TransformedTargetRegressor(regressor=pipe, func=f, inverse_func=inv)) if f else (lambda: pipe)

def cols(features):  # restrict X to a feature subset
    return X[features]

def boxplot_results(results, title, name, metric="MAE"):
    long = pd.concat([r.assign(option=k) for k, r in results.items()])
    fig, ax = plt.subplots(figsize=(11, 0.6 * len(results) + 1.5))
    sns.boxplot(data=long, y="option", x=metric, ax=ax, color="tab:cyan"); sns.stripplot(data=long, y="option", x=metric, ax=ax, color="k", size=3)
    ax.set_title(title); ax.set_xlabel(f"{metric} (kWh) over 10 CV folds - lower is better"); savefig(name)

# %% [markdown]
# ## E1 · Target transform
# **Why test this?** NB01 showed the target is very skewed (skewness 5.6). A model that minimises *squared* error on raw kWh may bend itself to fit a few 1,000+ kWh houses. The log transform compresses large values, and √ is a milder version. We test all three on **both** probe models.

# %%
E1 = {}
for t in TRANSFORMS:
    E1[f"Ridge · {t}"] = repeated_group_cv(ridge(t), X, y, groups)
    E1[f"HGB · {t}"] = repeated_group_cv(hgb(t), X, y, groups)
e1_ridge = compare_to_reference({k: v for k, v in E1.items() if k.startswith("Ridge")}, "Ridge · raw")
e1_hgb = compare_to_reference({k: v for k, v in E1.items() if k.startswith("HGB")}, "HGB · raw")
pd.concat([e1_ridge, e1_hgb]).round(4)

# %%
boxplot_results(E1, "E1: target transform", "E1_target_transform")

# %% [markdown]
# **Observation.**
# * **√kWh is the clear winner.** It lowers MAE by about 3 kWh for *both* models, and the corrected t-test says this is not luck (Ridge p = 0.0003, HGB p = 0.002).
# * **log(1+kWh) surprised us.** It is fine for boosting, but it **breaks the linear model** (R² = −0.41, RMSE 144). Ridge predicts on the log scale, and converting back with exp() turns a small mistake on an unusual house (e.g. 28 ACs) into a huge kWh prediction.
# * √ is a *milder* compression: it reduces the pull of huge bills without exploding when converted back.
#
# **Decision:** train on **√kWh** and square the predictions back to kWh. This is the transform the decision rule picked in the cell below.


# %% [markdown]
# ## E2 · Extreme values (outliers)
# NB01 showed a long tail: the 99.9th percentile is ~1,400 kWh and the maximum is 3,000 kWh. These could be data errors, or real big users (large houses, home businesses). Each rule below is applied to the **training folds only**. Validation folds keep every row.
#
# | rule | what it does |
# |---|---|
# | keep all | no change |
# | drop > 1,500 kWh | removes the most extreme bills (likely meter or billing errors) |
# | drop > p99.5 | removes the top 0.5% of the training fold |
# | Tukey on log | removes points outside Q1 − 1.5·IQR … Q3 + 1.5·IQR of log(kWh); also removes *tiny* bills |
# | winsorise 1–99% | keeps the rows but clips kWh to the 1st/99th percentile |
# | drop < 5 kWh | removes near-vacant months (almost no use) |

# %%
def drop_above(v):
    return lambda Xt, yt: (Xt[yt <= v], yt[yt <= v])
def drop_above_q(q):
    def f(Xt, yt):
        cut = np.quantile(yt, q); return Xt[yt <= cut], yt[yt <= cut]
    return f
def tukey_log(Xt, yt):
    ly = np.log1p(yt); q1, q3 = np.quantile(ly, [.25, .75]); iqr = q3 - q1
    keep = (ly >= q1 - 1.5 * iqr) & (ly <= q3 + 1.5 * iqr); return Xt[keep], yt[keep]
def winsor(Xt, yt):
    lo, hi = np.quantile(yt, [.01, .99]); return Xt, np.clip(yt, lo, hi)
def drop_below(v):
    return lambda Xt, yt: (Xt[yt >= v], yt[yt >= v])

RULES = {"keep all": None, "drop > 1500 kWh": drop_above(1500), "drop > p99.5": drop_above_q(.995),
         "Tukey on log": tukey_log, "winsorise 1-99%": winsor, "drop < 5 kWh": drop_below(5)}
lo_q, hi_q = np.quantile(np.log1p(y), [.25, .75])
print("rows each rule removes from the full training set:")
for k, f in RULES.items():
    if f is None: continue
    Xt, yt = f(X, y); print(f"  {k:<18} {len(y) - len(yt):5d} rows removed" + (f"  ({(yt != y).sum()} values clipped)" if len(yt) == len(y) else ""))

# %%
# Decision rule applied in code: among transforms significantly better than raw (p < 0.05) for BOTH
# probe models, take the one with the lowest average MAE; otherwise keep raw.
e1_all = pd.concat([e1_ridge, e1_hgb])
cands = [t for t in TRANSFORMS if t != "raw"
         and all(e1_all.loc[f"{m} · {t}", "p_corrected"] < 0.05 and e1_all.loc[f"{m} · {t}", "diff_vs_ref"] < 0 for m in ["Ridge", "HGB"])]
BEST_T = min(cands, key=lambda t: np.mean([e1_all.loc[f"{m} · {t}", "MAE_mean"] for m in ["Ridge", "HGB"]])) if cands else "raw"
print("Transform chosen by the decision rule:", BEST_T)
E2 = {}
for name, rule in RULES.items():
    E2[f"Ridge · {name}"] = repeated_group_cv(ridge(BEST_T), X, y, groups, train_filter=rule)
    E2[f"HGB · {name}"] = repeated_group_cv(hgb(BEST_T), X, y, groups, train_filter=rule)
e2 = pd.concat([compare_to_reference({k: v for k, v in E2.items() if k.startswith(m)}, f"{m} · keep all") for m in ["Ridge", "HGB"]])
e2.round(4)

# %%
boxplot_results(E2, "E2: outlier handling (applied to training folds only)", "E2_outliers")

# %% [markdown]
# **Observation.**
# * **No outlier rule gives a statistically significant improvement** for either model (all p > 0.15). The differences (≤ 0.9 kWh) are smaller than the fold-to-fold noise (sd ≈ 2.3 kWh).
# * Aggressive rules (Tukey removes 1,797 rows, about 6%) throw away real households for no gain.
# * The √ transform already reduces the influence of extreme bills, which explains why removing them does not help any further.
#
# **Decision: keep every bill** (`MAX_KWH = None`). The big users are real households (large houses, businesses), and the app must handle them too. This **reverses** the tentative "> 1,500 kWh" cut we started with, because the experiment gave no evidence for it.


# %% [markdown]
# ## E3 · Imputation of missing values
# Only `floor_area_sqft` (0.6%) and `monthly_expenditure_lkr` (3.3%) have gaps. NB01 showed floor-area gaps are **not random**: those homes use less. So a "was missing" flag might carry useful information.
# * **median:** simple and robust to outliers
# * **median + flag:** also tells the model the value was missing
# * **KNN (k = 10):** fills the value from the 10 most similar households
# * **iterative (MICE):** predicts each missing value from the other features in a regression loop
# * **native:** the gradient-boosting model learns its own route for missing values (no imputation; HGB only)

# %%
E3 = {}
for imp in ["median", "median+flag", "knn", "iterative"]:
    E3[f"Ridge · {imp}"] = repeated_group_cv(ridge(BEST_T, imp), X, y, groups)
for imp in ["median", "median+flag", "knn", "iterative", "native"]:
    E3[f"HGB · {imp}"] = repeated_group_cv(hgb(BEST_T, imp), X, y, groups)
e3 = pd.concat([compare_to_reference({k: v for k, v in E3.items() if k.startswith(m)}, f"{m} · median") for m in ["Ridge", "HGB"]])
e3.round(4)

# %%
boxplot_results(E3, "E3: imputation method", "E3_imputation")

# %% [markdown]
# **Observation.**
# * All imputation methods land within **±0.4 kWh** of each other, and none is significantly different (all p > 0.2).
# * With only 0.6% / 3.3% missing values, the method hardly matters.
# * The "missing" flag did not help either, so the "floor area missing" signal from NB01 is too rare to learn from.
#
# **Decision: median imputation**, the simplest, fastest and most robust option. KNN and MICE cost far more compute (they were the slowest part of this notebook) for no measurable benefit.


# %% [markdown]
# ## E4 · Feature ablation
# NB02 flagged some features as very weak. Here we **remove them and check whether CV error changes**. A simpler model with the same accuracy is easier to explain and to use: fewer questions in the app.

# %%
WEAK4 = ["avg_hours_at_home_week", "elders_60_plus", "home_business", "has_water_pump"]
WEAK6 = WEAK4 + ["tenure", "built_period"]
SUBSETS = {"all features": FEATURES,
           "without 4 weakest": [f for f in FEATURES if f not in WEAK4],
           "without 6 weak": [f for f in FEATURES if f not in WEAK6]}
E4 = {}
for name, feats in SUBSETS.items():
    E4[f"Ridge · {name}"] = repeated_group_cv(ridge(BEST_T, features=feats), X[feats], y, groups)
    E4[f"HGB · {name}"] = repeated_group_cv(hgb(BEST_T, features=feats), X[feats], y, groups)
e4 = pd.concat([compare_to_reference({k: v for k, v in E4.items() if k.startswith(m)}, f"{m} · all features") for m in ["Ridge", "HGB"]])
e4.round(4)

# %%
boxplot_results(E4, "E4: feature ablation", "E4_feature_ablation")

# %%
import json
summary = {"E1": pd.concat([e1_ridge, e1_hgb]), "E2": e2, "E3": e3, "E4": e4}
pd.concat(summary, names=["experiment"]).round(4).to_csv(FIGURES_DIR.parent / "preprocessing_experiments.csv")

# **Observation.**
# * Removing the weak features makes error **slightly worse in all four comparisons** (+0.27 to +0.83 kWh). It is not significant, but the direction is consistent.
# * Each weak feature carries a little information, and together they help.
#
# **Decision: keep all features.** Removal is only worth it when it does not hurt accuracy, and here it consistently does.

# %% [markdown]
# ## Summary of Notebook 03 decisions
# | Exp | Winner | Evidence | Decision now in `src/config.py` |
# |---|---|---|---|
# | E1 target | √kWh | −3 kWh MAE, p ≤ 0.002 for both models | `TARGET_TRANSFORM = "sqrt"` |
# | E2 outliers | none better | all p > 0.15 | `MAX_KWH = None` (keep all) |
# | E3 imputation | none better | all p > 0.2 | median, `IMPUTE_ADD_FLAG = False` |
# | E4 features | all features | removal always worse | keep all 31 features |
#
# **A note on accuracy:** the probe models reach R² ≈ 0.25–0.34. A household's monthly bill depends on things no survey records (when people are home, AC thermostat settings, guests, appliance age), so a moderate R² is expected for **survey-based** prediction. The next notebooks try to raise it with domain features (NB04) and stronger models (NB05).
#
# **Next → Notebook 04:** feature engineering, categorical encoding and scaling.
