# %% [markdown]
# # 03 · Preprocessing Experiments: Each Cleaning Choice Decided by Evidence
#
# Notebooks 01–02 raised open questions about how to prepare the readings. Each is answered here by a **controlled experiment**:
#
# | Exp | Question | Options |
# |---|---|---|
# | E1 | Which days are complete enough to use? | all days · ≥ 48 readings · ≥ 90 · exactly 96 |
# | E2 | What to do with implausible spikes? | keep · drop > 15 kW · cap at each home's 99.9th percentile |
# | E3 | Should homes whose AC status changed between survey waves be used for training? | keep all · drop the 64 "changed" homes (training folds only) |
# | E4 | **How much history does a meter need?** | first 14 · 30 · 60 · 120 days · all |
# | E5 | One row per **home**, or one row per **home-month** (more rows, averaged at prediction)? | home · home-month |
#
# ### Protocol (identical for every experiment)
# * **Training homes only** (the 286 test homes from NB02 stay locked).
# * **Stratified 5-fold CV × 3 repeats** = 15 scores per option. One row = one home, so folds never split a home.
# * Options change **only the training folds** where relevant. Validation folds keep the same homes, so the comparisons are paired.
# * Main metric: **ROC-AUC** (threshold-free, and fair with 17.5% positives). We also show PR-AUC, F1, MCC and Brier.
# * **Two probe models:** logistic regression (linear, sensitive to preprocessing) and histogram gradient boosting (non-linear).
# * **Nadeau–Bengio corrected t-test** against the reference option.
# * **Decision rule (fixed in advance):** change from the reference only if ROC-AUC improves **and** p < 0.05 for at least one probe model without hurting the other. Otherwise keep the simpler or more data-preserving option.

# %%
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import FIGURES_DIR, REPORTS_DIR, GROUP
from src.data import load_readings, load_labels
from src.split import test_households
from src.features import FeatureConfig, household_features
from src.evaluation import repeated_cv, compare, classification_metrics, corrected_ttest

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 170, "display.max_columns", 30)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"03_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

lab = load_labels().set_index(GROUP)
meter_ids = set(load_readings(("household_ID",)).household_ID.unique())
lab = lab[lab.index.isin(meter_ids)].copy(); lab["has_ac"] = lab.n_acs_w1 > 0
test_ids = test_households(lab.has_ac)
train_lab = lab[~lab.index.isin(test_ids)]
R = load_readings(("household_ID", "ts", "kw", "pf", "kw_export"), households=train_lab.index)
HOMES = train_lab.index[train_lab.index.isin(R[GROUP].unique())]
y = train_lab.loc[HOMES, "has_ac"].astype(int).values
print(f"{len(R):,} readings, {len(HOMES)} training homes, {y.sum()} with AC")

# %% [markdown]
# ### Probe models
# Both use exactly the same features. Missing features (e.g. no hot-season data) are median-imputed with a "missing" flag for the linear model; gradient boosting handles them natively. The linear model gets a log transform plus standardisation, because these power features are very skewed.

# %%
def lr():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), FunctionTransformer(np.log1p),
                         StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))
def hgb():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, class_weight="balanced", random_state=0)

def features(cfg):
    f = household_features(R, cfg).reindex(HOMES)
    # a feature that is missing for every home (e.g. hot-vs-cool contrast with only 14 days) carries no information
    return f.drop(columns=["n_days"]).clip(lower=0).dropna(axis=1, how="all")

def run(options: dict, reference: str, train_filter=None):
    res = {}
    for name, cfg in options.items():
        X = features(cfg)
        res[f"LogReg · {name}"] = repeated_cv(lr, X, y, train_filter=train_filter if name != reference else None) if train_filter else repeated_cv(lr, X, y)
        res[f"HGB · {name}"] = repeated_cv(hgb, X, y, train_filter=train_filter if name != reference else None) if train_filter else repeated_cv(hgb, X, y)
    tab = pd.concat([compare({k: v for k, v in res.items() if k.startswith(m)}, f"{m} · {reference}") for m in ["LogReg", "HGB"]])
    return res, tab

def plot(res, title, name):
    long = pd.concat([r.assign(option=k) for k, r in res.items()])
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(res) + 1.5))
    sns.boxplot(data=long, y="option", x="ROC_AUC", ax=ax, color="tab:cyan"); sns.stripplot(data=long, y="option", x="ROC_AUC", ax=ax, color="k", size=3)
    ax.set_title(title); ax.set_xlabel("ROC-AUC over 15 CV folds (higher is better)"); savefig(name)

# %% [markdown]
# ## E1 · Which days are complete enough?
# A day with only a few readings gives a distorted average (e.g. if only the night hours were recorded). But a strict rule throws data away.

# %%
E1 = {"all days": FeatureConfig(min_readings_per_day=1), "≥ 48 readings": FeatureConfig(min_readings_per_day=48),
      "≥ 90 readings": FeatureConfig(min_readings_per_day=90), "exactly 96": FeatureConfig(min_readings_per_day=96)}
res1, tab1 = run(E1, "≥ 90 readings"); tab1.round(4)

# %%
plot(res1, "E1: day-completeness threshold", "E1_completeness")

# %% [markdown]
# **Observation.** All four thresholds give practically the **same** accuracy: ROC-AUC 0.854–0.863 for logistic regression and 0.872–0.877 for gradient boosting, all differences ≤ 0.008 with every p > 0.47. Averaging over many days washes out the few incomplete ones.
#
# **Decision: keep days with ≥ 90 of 96 readings.** It is not measurably better, but it is the safer choice: it guards against a day where, for example, only the night was recorded, while still keeping 90.7% of all days (NB01).


# %% [markdown]
# ## E2 · Implausible spikes
# Notebook 01 found 0.07% of readings above 15 kW, which is impossible for a normal single-phase home. They can inflate peak features (p95, p99).

# %%
E2 = {"keep all": FeatureConfig(spike_rule="none"), "drop > 15 kW": FeatureConfig(spike_rule="drop>15"),
      "cap at home's p99.9": FeatureConfig(spike_rule="cap_p999")}
res2, tab2 = run(E2, "drop > 15 kW"); tab2.round(4)

# %%
plot(res2, "E2: spike handling", "E2_spikes")

# %% [markdown]
# **Observation.** Keeping, dropping or capping the spikes makes **no measurable difference** (|ΔAUC| ≤ 0.005, all p > 0.4). There are only 0.07% of such readings.
#
# **Decision: drop readings above 15 kW.** No standard single-phase home can draw this, so they are meter errors, and removing them protects the peak features (p95, p99) in the app, where a single new home's spike could otherwise distort its prediction.


# %% [markdown]
# ## E3 · Label noise: homes whose AC status changed between survey waves
# 64 homes gained or lost an AC between wave 1 and wave 2 (NB01). For part of the meter period their label may be wrong. Dropping them from **training** might give the model cleaner examples. Validation folds still contain them, so the test stays realistic.

# %%
changed = set(lab.index[lab.in_w2 & ((lab.n_acs_w1 > 0) != (lab.n_acs_w2 > 0))])
print(f"changed homes among training homes: {len(changed & set(HOMES))}")
X0 = features(FeatureConfig())
res3 = {}
for m_name, m in [("LogReg", lr), ("HGB", hgb)]:
    res3[f"{m_name} · keep all"] = repeated_cv(m, X0, y)
    res3[f"{m_name} · drop changed homes"] = repeated_cv(m, X0, y, train_filter=lambda idx: ~idx.isin(changed))
tab3 = pd.concat([compare({k: v for k, v in res3.items() if k.startswith(m)}, f"{m} · keep all") for m in ["LogReg", "HGB"]]); tab3.round(4)

# %% [markdown]
# **Observation.**
# * Training without the 54 "changed" homes raises gradient boosting's ROC-AUC by **+0.017** (0.875 → 0.892) and PR-AUC by +0.02. The logistic model barely changes (+0.001).
# * The direction makes sense, since noisy labels confuse flexible models more, but the gain is **not statistically significant** (p = 0.15).
#
# **Decision (by the pre-set rule): keep all homes for now.** The idea is promising enough to **re-test with the tuned final model** in Notebook 05, where it is cheap to check again.


# %% [markdown]
# ## E4 · How much history does a meter need?
# This matters in practice: a utility wants to classify a **newly installed** meter as soon as possible. We build features from only each meter's first N days of usable data.

# %%
E4 = {f"first {d} days": FeatureConfig(max_days=d) for d in [14, 30, 60, 120]} | {"all days": FeatureConfig()}
res4, tab4 = run(E4, "all days"); tab4.round(4)

# %%
curve = pd.DataFrame([{"days": 14 if "14" in k else 30 if " 30" in k else 60 if "60" in k else 120 if "120" in k else 300,
                       "model": k.split(" · ")[0], "ROC_AUC": v.ROC_AUC.mean(), "sd": v.ROC_AUC.std()} for k, v in res4.items()])
fig, ax = plt.subplots(figsize=(8, 4.5))
for mname, d in curve.groupby("model"):
    d = d.sort_values("days"); ax.errorbar(d.days, d.ROC_AUC, yerr=d.sd, marker="o", capsize=3, label=mname)
ax.set_xscale("log"); ax.set_xticks([14, 30, 60, 120, 300]); ax.set_xticklabels(["14", "30", "60", "120", "all (~160)"])
ax.set_xlabel("days of meter data used"); ax.set_ylabel("ROC-AUC"); ax.set_title("How much history is needed?"); ax.legend()
savefig("E4_history_curve")

# %% [markdown]
# **Observation (a practically important result).**
# * **Even 14 days of data already detect ACs well** (ROC-AUC 0.80–0.84).
# * Accuracy **keeps improving with more history**, reaching 0.86–0.88 with all data (≈ 160 usable days per home). For the logistic model every reduction is significantly worse (p ≤ 0.024). For boosting the trend is the same but within noise.
# * The reason is that one or two weeks may miss the hot season, or catch a week when the family was away. A longer history includes more nights and more seasons.
#
# **Decisions:**
# * Train and evaluate with **all available days**.
# * For deployment, a newly installed meter can be classified after **2 weeks** with a weaker but useful result. The app reports **how many days** a prediction is based on, and recommends at least 30–60 days for a reliable answer.


# %% [markdown]
# ## E5 · Sample unit: one row per home vs one row per home-month
# Home-month rows give ~5× more training rows, but they are strongly correlated (the same home repeated). At prediction time the monthly probabilities of a home are **averaged**, and everything is still **evaluated per home** on the same folds.

# %%
months = R.ts.dt.to_period("M").astype(str)
key = R[GROUP].astype(str) + "|" + months
RM = R.assign(**{GROUP: key.astype("category")})
FM = household_features(RM, FeatureConfig()).drop(columns=["n_days"]).clip(lower=0).dropna(axis=1, how="all")  # within one month a home never has both hot and cool data
FM["home"] = FM.index.str.split("|").str[0]
FM = FM[FM.home.isin(HOMES)]
yh = pd.Series(y, index=HOMES)
print(f"home-month rows: {len(FM):,} (≈ {len(FM) / len(HOMES):.1f} per home)")
res5 = {f"{m} · {u}": [] for m in ["LogReg", "HGB"] for u in ["home", "home-month"]}
for rep in range(3):
    for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=rep).split(X0, y)):
        tr_h, va_h = HOMES[tr], HOMES[va]
        for mname, mk in [("LogReg", lr), ("HGB", hgb)]:
            p = mk().fit(X0.loc[tr_h], y[tr]).predict_proba(X0.loc[va_h])[:, 1]
            res5[f"{mname} · home"].append({"n_train": len(tr), "n_test": len(va), **classification_metrics(y[va], p)})
            trm, vam = FM[FM.home.isin(tr_h)], FM[FM.home.isin(va_h)]
            pm = mk().fit(trm.drop(columns="home"), yh.loc[trm.home].values).predict_proba(vam.drop(columns="home"))[:, 1]
            ph = pd.Series(pm, index=vam.home.values).groupby(level=0).mean().reindex(va_h).fillna(pm.mean())
            res5[f"{mname} · home-month"].append({"n_train": len(tr), "n_test": len(va), **classification_metrics(y[va], ph.values)})
res5 = {k: pd.DataFrame(v) for k, v in res5.items()}
tab5 = pd.concat([compare({k: v for k, v in res5.items() if k.startswith(m)}, f"{m} · home") for m in ["LogReg", "HGB"]]); tab5.round(4)

# %% [markdown]
# **Observation.**
# * Training on **home-months** (≈ 9.5 rows per home) and averaging the monthly predictions improves gradient boosting by **+0.020** ROC-AUC (0.875 → 0.895) and PR-AUC from 0.717 to 0.751. The linear model is unchanged.
# * Again the direction is positive but **not significant** (p = 0.14).
# * A plausible reason: monthly rows let the model see each home under several conditions (hot and cool months), which acts like data augmentation for a flexible model.


# %%
plot({**res3, **res5}, "E3 label cleaning & E5 sample unit", "E3_E5")
pd.concat({"E1": tab1, "E2": tab2, "E3": tab3, "E4": tab4, "E5": tab5}, names=["experiment"]).round(4).to_csv(REPORTS_DIR / "preprocessing_experiments.csv")

# **Decision (pre-set rule):** keep **one row per home** (simpler, and the result is not significant).
#
# ## Summary of Notebook 03
# | Exp | Result | Decision |
# |---|---|---|
# | E1 day completeness | all thresholds equal (p > 0.47) | ≥ 90 readings per day |
# | E2 spikes | no effect (p > 0.4) | drop > 15 kW |
# | E3 drop label-changed homes | HGB +0.017, p = 0.15 | keep all; **re-test in NB05** |
# | E4 history | 14 days → AUC 0.80–0.84; all days → 0.86–0.88 | use all days; the app shows days used, recommends ≥ 30–60 |
# | E5 home-month rows | HGB +0.020, p = 0.14 | one row per home; **re-test in NB05** |
#
# **Interesting pattern:** the two "near-misses" (E3, E5) both help only the **flexible** model. That suggests the non-linear models have room to benefit from cleaner and richer training data. NB05 re-tests both with the tuned final model.
#
# **Next → Notebook 04:** feature engineering. Which physical signatures (night load, seasonal contrast, power factor, solar handling) give the most robust detection?
