# %% [markdown]
# # 04 · Feature Engineering: Which Load Signatures Detect an AC, and Which Are Shortcuts?
#
# The cleaned readings (NB03 settings: days with ≥ 90 readings, spikes > 15 kW dropped, all history) are turned into **one row of features per home**. This notebook decides **which features to keep**, with evidence:
#
# | Part | Question |
# |---|---|
# | A | Feature catalogue: what does each feature mean physically, and how well does it separate AC homes on its own? |
# | B | **Incremental value:** does each *group* of features add accuracy beyond the previous groups? |
# | C | **The solar shortcut:** do solar features help the model detect *ACs*, or only *solar panels*? Accuracy is checked separately on solar and non-solar homes. |
# | D | Redundancy: can a compact feature set do as well as the full one? |
# | E | Transformation for the linear model (none · standardise · log + standardise · quantile) |
#
# Same protocol as NB03: training homes only, stratified 5-fold × 3, ROC-AUC with corrected t-tests, the "change only if significantly better" rule, and two probe models.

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
from scipy.cluster import hierarchy
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, QuantileTransformer, StandardScaler

from src.config import FIGURES_DIR, REPORTS_DIR, GROUP
from src.data import load_readings, load_labels
from src.split import test_households
from src.features import FeatureConfig, household_features
from src.evaluation import repeated_cv, compare, corrected_ttest

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 170, "display.max_columns", 30)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"04_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

lab = load_labels().set_index(GROUP)
meter_ids = set(load_readings(("household_ID",)).household_ID.unique())
lab = lab[lab.index.isin(meter_ids)].copy(); lab["has_ac"] = lab.n_acs_w1 > 0
test_ids = test_households(lab.has_ac)
train_lab = lab[~lab.index.isin(test_ids)]
R = load_readings(("household_ID", "ts", "kw", "pf", "kw_export"), households=train_lab.index)
F = household_features(R, FeatureConfig()).drop(columns=["n_days"])
HOMES = F.index
y = train_lab.loc[HOMES, "has_ac"].astype(int).values
solar = (F.exports_solar == 1).values
print(f"{len(HOMES)} training homes × {F.shape[1]} features | AC {y.sum()} | solar exporters {solar.sum()}")

# %% [markdown]
# ## A. Feature catalogue

# %%
GROUPS = {
    "1 level":       ["mean_kw", "std_kw", "p95_kw", "p99_kw"],
    "2 time-of-day": ["night_kw", "night_share_gt1kw", "night_share_gt1_5kw", "evening_kw", "evening_share_gt1kw", "evening_share_gt1_5kw", "day_kw", "night_to_day"],
    "3 season":      ["night_kw_hot", "night_kw_cool", "night_hot_minus_cool"],
    "4 power factor": ["pf_loaded"],
    "5 behaviour":   ["night_run_mean_h", "night_run_max_h", "nights_with_1h_run_share", "night_switch_on_per_night", "night_excess_kw", "night_base_kw", "evening_ramp_kw"],
    "6 solar":       ["solar_export_kwh_day", "exports_solar"],
}
MEANING = {"mean_kw": "average power", "std_kw": "variability", "p95_kw": "high-load level", "p99_kw": "peak level",
           "night_kw": "night power 10pm–5am", "night_share_gt1kw": "share of night intervals > 1 kW", "night_share_gt1_5kw": "share of night intervals > 1.5 kW",
           "evening_kw": "evening power 6–10pm", "evening_share_gt1kw": "share of evening intervals > 1 kW", "evening_share_gt1_5kw": "share of evening intervals > 1.5 kW",
           "day_kw": "midday power 10am–4pm", "night_to_day": "night ÷ midday (solar-sensitive)", "night_kw_hot": "night power Mar–May",
           "night_kw_cool": "night power Nov–Jan", "night_hot_minus_cool": "seasonal rise of night power", "pf_loaded": "power factor when > 0.8 kW",
           "night_run_mean_h": "average length of night runs > 0.8 kW", "night_run_max_h": "longest night run > 0.8 kW",
           "nights_with_1h_run_share": "share of nights with a ≥ 1 h run", "night_switch_on_per_night": "compressor-like switch-ons per night",
           "night_excess_kw": "night power above own night baseline", "night_base_kw": "night baseline (fridge/standby)",
           "evening_ramp_kw": "evening minus midday power", "solar_export_kwh_day": "solar export per day", "exports_solar": "home exports solar (0/1)"}
rows = []
for g, cols in GROUPS.items():
    for c in cols:
        x = F[c]; ok = x.notna().values
        a = roc_auc_score(y[ok], x[ok]); a_ns = roc_auc_score(y[ok & ~solar], x[ok & ~solar])
        rows.append({"group": g, "feature": c, "meaning": MEANING[c], "available %": 100 * ok.mean(),
                     "AUC alone": max(a, 1 - a), "AUC alone (non-solar homes)": max(a_ns, 1 - a_ns)})
cat = pd.DataFrame(rows).set_index("feature"); cat.round(3)

# %% [markdown]
# **Observation.**
# * Almost every feature separates AC homes on its own (AUC 0.70–0.87), but **every AUC drops when only non-solar homes are scored**. For example, mean power falls from 0.79 to 0.73. Part of each feature's apparent power comes from the solar ↔ AC correlation (NB02), not from the AC itself.
# * The **most robust** features, i.e. those still strong on non-solar homes, are about **sustained high load at night and in the evening**: the share of nights with a ≥ 1-hour run (0.81), the share of night or evening intervals above 1 kW (0.81), and the longest night run (0.80). These are the physical signature of an AC.
# * **`night_to_day` collapses on non-solar homes (0.76 → 0.64).** It mostly measures solar, not AC, exactly as NB02 warned.
# * `day_kw` is useless (0.53), which confirms that ACs are not visible at midday.


# %% [markdown]
# ## B. Incremental value of each feature group
# Groups are added **one at a time** in a logical order, from "how much power" to "when" to "how it behaves" to solar. Each step is compared with the previous one using the corrected t-test.

# %%
def lr():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), FunctionTransformer(lambda a: np.log1p(np.clip(a, 0, None))),
                         StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))
def hgb():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, class_weight="balanced", random_state=0)

steps, cols, resB = [("0 baseline: mean kW only", ["mean_kw"])], [], {}
for g, c in GROUPS.items():
    cols = cols + c; steps.append((f"+ {g}", list(cols)))
for name, c in steps:
    for mn, mk in [("LogReg", lr), ("HGB", hgb)]:
        resB[(mn, name)] = repeated_cv(mk, F[c], y)
rows = []
for mn in ["LogReg", "HGB"]:
    prev = None
    for name, c in steps:
        r = resB[(mn, name)]
        t, p = (np.nan, np.nan) if prev is None else corrected_ttest(r.ROC_AUC, prev.ROC_AUC, r.n_train.mean(), r.n_test.mean())
        rows.append({"model": mn, "step": name, "n features": len(c), "ROC_AUC": r.ROC_AUC.mean(), "sd": r.ROC_AUC.std(),
                     "PR_AUC": r.PR_AUC.mean(), "F1": r.F1.mean(), "MCC": r.MCC.mean(), "gain vs previous": np.nan if prev is None else r.ROC_AUC.mean() - prev.ROC_AUC.mean(), "p vs previous": p})
        prev = r
tabB = pd.DataFrame(rows); tabB.round(4)

# %%
fig, ax = plt.subplots(figsize=(11, 4.8))
for mn, d in tabB.groupby("model"):
    ax.errorbar(range(len(d)), d.ROC_AUC, yerr=d.sd, marker="o", capsize=3, label=mn)
ax.set_xticks(range(len(steps))); ax.set_xticklabels([s[0] for s in steps], rotation=25, ha="right")
ax.set_ylabel("ROC-AUC (5×3 CV)"); ax.set_title("Adding feature groups one at a time"); ax.legend()
savefig("incremental_groups")

# %% [markdown]
# **Observation.**
# * **Level features** (variability, peaks) give the largest single jump: +0.05 AUC, significant for boosting (p = 0.006).
# * Time-of-day, season and the new **behaviour** features each add +0.004 to +0.017. Each step alone is within noise, but together they lift boosting from **0.796 to 0.886** and PR-AUC from 0.55 to 0.74. The total gain is tested formally below.
# * **Power factor adds nothing** once the other features are present (Δ ≈ 0). Its information is already captured by the load features.
# * **Solar features add nothing** (+0.001, p = 0.84).

# %%
for mn in ["LogReg", "HGB"]:
    a, b = resB[(mn, steps[-2][0])], resB[(mn, steps[0][0])]
    t, p = corrected_ttest(a.ROC_AUC, b.ROC_AUC, a.n_train.mean(), a.n_test.mean())
    print(f"{mn}: all non-solar features vs mean-kW baseline: ROC-AUC {a.ROC_AUC.mean():.3f} vs {b.ROC_AUC.mean():.3f}, PR-AUC {a.PR_AUC.mean():.3f} vs {b.PR_AUC.mean():.3f}  (corrected p = {p:.4f})")

# %% [markdown]
# **Observation.** Taken together, the engineered features beat the "average consumption" baseline **significantly**, for both models:
# * **Boosting:** ROC-AUC 0.886 vs 0.796, PR-AUC 0.742 vs 0.548 (p = 0.001).
# * **Logistic regression:** ROC-AUC 0.878 vs 0.792 (p = 0.007).
#
# Load-shape features carry real information beyond "this home uses a lot".



# %% [markdown]
# ## C. The solar shortcut: does the model detect ACs or solar panels?
# NB02 showed that 54% of AC homes have solar against 6% of non-AC homes. We train three versions and score **out-of-fold predictions separately for non-solar and solar homes**:
# * **all features** (incl. solar export)
# * **no solar features**
# * **night-only "physics" set**: night and behaviour features, which solar cannot affect
#
# If the solar features are a shortcut, the "all features" model will look best overall but **worse on non-solar homes**, where the shortcut does not help.

# %%
no_solar_cols = [c for g, cs in GROUPS.items() if g != "6 solar" for c in cs]
physics_cols = GROUPS["5 behaviour"] + ["night_kw", "night_share_gt1kw", "night_share_gt1_5kw", "night_kw_hot", "night_kw_cool", "night_hot_minus_cool", "pf_loaded"]
sets = {"all features": list(F.columns), "no solar features": no_solar_cols, "night-only physics": physics_cols}
rows = []
for rep in range(3):
    for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=rep).split(F, y)):
        for sname, c in sets.items():
            p = hgb().fit(F.iloc[tr][c], y[tr]).predict_proba(F.iloc[va][c])[:, 1]
            yv, sv = y[va], solar[va]
            rows.append({"rep": rep, "fold": k, "set": sname, "all homes": roc_auc_score(yv, p),
                         "non-solar homes": roc_auc_score(yv[~sv], p[~sv]), "solar homes": roc_auc_score(yv[sv], p[sv]) if len(set(yv[sv])) > 1 else np.nan})
C = pd.DataFrame(rows)
tabC = C.groupby("set")[["all homes", "non-solar homes", "solar homes"]].agg(["mean", "std"]).round(3)
ref = C[C.set == "all features"].reset_index(drop=True)
for sname in ["no solar features", "night-only physics"]:
    oth = C[C.set == sname].reset_index(drop=True)
    for col in ["all homes", "non-solar homes"]:
        t, p = corrected_ttest(oth[col], ref[col], len(y) * .8, len(y) * .2)
        print(f"{sname:<20} vs all features, {col:<16}: Δ = {oth[col].mean() - ref[col].mean():+.4f}  p = {p:.3f}")
print(f"\nsolar homes in training: {solar.sum()} ({y[solar].mean():.0%} of them have AC) | non-solar: {(~solar).sum()} ({y[~solar].mean():.0%} AC)")
tabC

# %%
long = C.melt(id_vars=["set"], value_vars=["all homes", "non-solar homes", "solar homes"], var_name="evaluated on", value_name="ROC_AUC")
fig, ax = plt.subplots(figsize=(11, 4.8))
sns.boxplot(data=long, x="evaluated on", y="ROC_AUC", hue="set", ax=ax); ax.set_title("Accuracy by home type: is solar a shortcut?")
savefig("solar_shortcut")

# %% [markdown]
# **Observation.**
# * Removing the solar features (or keeping only night-time physics features) changes accuracy by **≤ 0.005 AUC (all p > 0.6)**, on all homes *and* on non-solar homes. The model does **not** need to see solar export to detect ACs.
# * Accuracy is **lower when scored within one home type** (non-solar 0.846, solar 0.83) than over all homes (0.887). Over all homes the model also gets credit for separating the two groups (solar homes are 64% AC, non-solar homes 11%).
#
# **Decisions:**
# * **Drop the solar features.** They add nothing and carry shortcut risk.
# * From now on, the **non-solar AUC is reported as the honest measure** of AC detection, next to the overall AUC.

# %%
# The remaining suspect: night_to_day is solar-sensitive (NB02, part A) and ranks high in permutation importance (part D).
base_cols = no_solar_cols; no_ratio = [c for c in no_solar_cols if c != "night_to_day"]
rows = []
for rep in range(3):
    for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=rep).split(F, y)):
        for sname, c in [("no solar features", base_cols), ("… and without night_to_day", no_ratio)]:
            p = hgb().fit(F.iloc[tr][c], y[tr]).predict_proba(F.iloc[va][c])[:, 1]
            yv, sv = y[va], solar[va]
            rows.append({"set": sname, "all homes": roc_auc_score(yv, p), "non-solar homes": roc_auc_score(yv[~sv], p[~sv])})
C2 = pd.DataFrame(rows)
a, b = C2[C2.set == "… and without night_to_day"].reset_index(drop=True), C2[C2.set == "no solar features"].reset_index(drop=True)
for col in ["all homes", "non-solar homes"]:
    t, p = corrected_ttest(a[col], b[col], len(y) * .8, len(y) * .2)
    print(f"removing night_to_day, {col:<16}: {b[col].mean():.4f} → {a[col].mean():.4f}  (Δ {a[col].mean() - b[col].mean():+.4f}, p = {p:.3f})")

# %% [markdown]
# **Observation.** Removing `night_to_day` costs **nothing**: accuracy is even slightly higher without it (+0.002 overall, +0.003 on non-solar homes; not significant). It ranked high in permutation importance because it partly re-encodes solar, and once it is gone the other night features carry the same AC information.
#
# **Decision: drop `night_to_day`** (no value, shortcut risk).



# %% [markdown]
# ## D. Redundancy: can fewer features do as well?
# Many features measure similar things (NB02). We (1) cluster features by Spearman correlation, and (2) rank them by **permutation importance** inside CV, then compare the top-k features with the full set.

# %%
corr = F[no_solar_cols].corr(method="spearman").fillna(0)
link = hierarchy.linkage(hierarchy.distance.squareform(1 - np.abs(corr.values), checks=False), method="average")
fig, ax = plt.subplots(figsize=(12, 5))
hierarchy.dendrogram(link, labels=corr.columns, leaf_rotation=80, ax=ax); ax.axhline(0.3, color="r", ls="--")
ax.set_title("Feature similarity (1 − |Spearman ρ|); below the red line = strongly redundant"); savefig("feature_clusters")

imps = []
for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(F, y)):
    m = hgb().fit(F.iloc[tr][no_solar_cols], y[tr])
    pi = permutation_importance(m, F.iloc[va][no_solar_cols], y[va], scoring="roc_auc", n_repeats=5, random_state=0)
    imps.append(pd.Series(pi.importances_mean, index=no_solar_cols))
imp = pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False)
resD = {}
for kk in [3, 5, 8, 12, len(no_solar_cols)]:
    resD[f"top {kk}" if kk < len(no_solar_cols) else f"all {kk}"] = repeated_cv(hgb, F[list(imp.index[:kk])], y)
tabD = compare(resD, f"all {len(no_solar_cols)}"); print(imp.round(4).head(12)); tabD.round(4)

# %% [markdown]
# **Observation.**
# * The dendrogram shows clusters of strongly related features: the night-power family, the evening family, and the run-length family.
# * Ranked by permutation importance, the **share of nights with a ≥ 1 h run** is by far the most useful feature. Removing it from the validation data costs 0.05 AUC.
# * **Smaller sets (top 3 to 12) are never better** than the full set (all within noise, p > 0.14). With ~1,100 homes and ~20 features, overfitting from extra features is not a problem.
#
# **Decision: keep the full (non-solar) feature set.** The main model (EBM) shows each feature's effect separately anyway, so the extra features do not hurt interpretability.


# %% [markdown]
# ## E. Transformation for the linear model

# %%
def lr_with(t):
    tr = {"none": FunctionTransformer(), "standardise": StandardScaler(),
          "log + standardise": make_pipeline(FunctionTransformer(lambda a: np.log1p(np.clip(a, 0, None))), StandardScaler()),
          "quantile → normal": QuantileTransformer(output_distribution="normal", n_quantiles=200, random_state=0)}[t]
    return lambda: make_pipeline(SimpleImputer(strategy="median", add_indicator=True), tr, LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
resE = {t: repeated_cv(lr_with(t), F[no_solar_cols], y) for t in ["none", "standardise", "log + standardise", "quantile → normal"]}
tabE = compare(resE, "log + standardise"); tabE.round(4)

# %%
tabB.round(4).to_csv(REPORTS_DIR / "features_B_incremental.csv", index=False)
tabC.to_csv(REPORTS_DIR / "features_C_solar_shortcut.csv")
pd.concat({"D": tabD, "E": tabE}, names=["part"]).round(4).to_csv(REPORTS_DIR / "features_D_E.csv")
cat.round(4).to_csv(REPORTS_DIR / "feature_catalogue.csv")

# **Observation.** For the logistic baseline, all four transformations score the same within noise (ROC-AUC 0.870–0.878, all p > 0.29). **log + standardise** gives the best F1 and MCC, so it is kept. Tree-based models need no transformation, since they split on thresholds (as shown in the previous version of this project).

# ## Summary of Notebook 04: the final feature set
# | Decision | Evidence |
# |---|---|
# | Keep level, time-of-day, season, power-factor and **behaviour** features | together significantly better than the baseline (AUC 0.886 vs 0.796, p = 0.001) |
# | **Drop solar features** | add nothing (p = 0.84) and are a shortcut risk |
# | **Drop `night_to_day`** | solar-sensitive (non-solar AUC 0.64); removing it costs nothing |
# | Keep the full set (no top-k selection) | smaller sets are never better (p > 0.14) |
# | Linear baseline uses log + standardise | best F1/MCC; differences within noise |
# | Report **non-solar AUC** as the honest detection measure | overall AUC is inflated by the solar ↔ AC correlation |
#
# **Final model inputs: 22 features** describing *when* and *how* a home draws power, with nothing that directly measures solar panels. The list is stored as `MODEL_FEATURES` in `src/features.py`.
#
# **Next → Notebook 05:** model selection (baselines, lecture models, EBM and others, class-imbalance handling, tuning), plus the re-tests flagged in NB03 (dropping label-changed homes, home-month rows).
