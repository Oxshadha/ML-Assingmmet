# %% [markdown]
# # 06 · Final Evaluation on the Locked Test Homes
#
# The **282 test homes** (46 with an AC) were set aside in Notebook 02 and never used for any decision. Every threshold was fixed beforehand from training data (`src/train.py`). This is the **one honest measurement**.
#
# 1. All classification metrics, with 95% bootstrap confidence intervals
# 2. Is EBM better than the baseline and the comparison models on new homes? (paired bootstrap)
# 3. ROC, precision–recall and calibration curves; confusion matrices at both operating points
# 4. Choosing the operating point: the precision–recall trade-off in plain terms
# 5. **Subgroups**: solar vs non-solar (shortcut check), inverter vs fixed-speed AC, socio-economic class, amount of data
# 6. **Error analysis**: what do missed ACs and false alarms look like?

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
from sklearn import metrics as skm
from sklearn.calibration import calibration_curve
from sklearn.model_selection import StratifiedKFold

from src.config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, GROUP
from src.build_dataset import DATASET_FILE
from src.features import MODEL_FEATURES
from src.data import load_readings
from src import models as M

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 180, "display.max_columns", 30)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"06_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

D = pd.read_csv(DATASET_FILE)
TR, TE = D[D.split == "train"].set_index(GROUP), D[D.split == "test"].set_index(GROUP)
meta = json.loads((MODELS_DIR / "metadata.json").read_text())
Xte, y = TE[MODEL_FEATURES], TE.has_ac.astype(int).values
models = {n: joblib.load(MODELS_DIR / f"{n}.joblib") for n in ["ebm", "xgboost", "logreg"]}
P = {"EBM (main)": models["ebm"].predict_proba(Xte)[:, 1], "XGBoost": models["xgboost"].predict_proba(Xte)[:, 1],
     "Logistic regression": models["logreg"].predict_proba(Xte)[:, 1],
     "Baseline: mean kW only": joblib.load(MODELS_DIR / "baseline_mean_kw.joblib").predict_proba(Xte[["mean_kw"]])[:, 1]}
# baseline threshold chosen the same way as the others: out-of-fold F1 on training homes only
pb = np.zeros(len(TR)); ytr = TR.has_ac.astype(int).values
for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(TR, ytr):
    pb[va] = M.make_logreg().fit(TR.iloc[tr][["mean_kw"]], ytr[tr]).predict_proba(TR.iloc[va][["mean_kw"]])[:, 1]
grid = np.linspace(0.05, 0.95, 181)
TH = {"EBM (main)": meta["thresholds"]["ebm"]["balanced"], "XGBoost": meta["thresholds"]["xgboost"]["balanced"],
      "Logistic regression": meta["thresholds"]["logreg"]["balanced"],
      "Baseline: mean kW only": float(grid[np.argmax([skm.f1_score(ytr, (pb >= t).astype(int)) for t in grid])])}
nonsolar = (TE.exports_solar == 0).values
print(f"test homes {len(TE)} | AC {y.sum()} ({y.mean():.1%}) | non-solar {nonsolar.sum()} | thresholds (from training data): " + ", ".join(f"{k}: {v:.3f}" for k, v in TH.items()))

# %% [markdown]
# ## 1. Every classification metric, with 95% confidence intervals
# * **Accuracy** can be misleading: always answering "no AC" already scores 83.7%.
# * **Balanced accuracy** is the average of recall on AC homes and on non-AC homes.
# * **Precision:** when the model flags a home, how often is it right?
# * **Recall (sensitivity):** what share of the real AC homes does it find?
# * **Specificity:** what share of non-AC homes is correctly left alone?
# * **F1:** a balance of precision and recall.
# * **MCC:** a correlation between predictions and truth, robust to imbalance (0 = chance, 1 = perfect).
# * **Cohen's κ:** agreement beyond chance.
# * **ROC-AUC and PR-AUC:** ranking quality, independent of any threshold.
# * **Brier score and log loss:** quality of the probabilities.
#
# Confidence intervals come from 2,000 bootstrap resamples of the test homes.

# %%
def all_metrics(y, p, t):
    yh = (p >= t).astype(int); tn, fp, fn, tp = skm.confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return {"accuracy": skm.accuracy_score(y, yh), "balanced accuracy": skm.balanced_accuracy_score(y, yh),
            "precision": skm.precision_score(y, yh, zero_division=0), "recall": skm.recall_score(y, yh), "specificity": tn / (tn + fp),
            "F1": skm.f1_score(y, yh), "MCC": skm.matthews_corrcoef(y, yh), "Cohen κ": skm.cohen_kappa_score(y, yh),
            "ROC-AUC": skm.roc_auc_score(y, p), "PR-AUC": skm.average_precision_score(y, p),
            "Brier": skm.brier_score_loss(y, p), "log loss": skm.log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))}
rng = np.random.default_rng(0)
boot_idx = [rng.integers(0, len(y), len(y)) for _ in range(2000)]
boot_idx = [i for i in boot_idx if 0 < y[i].sum() < len(i)]
rows = {}
for name, p in P.items():
    point = all_metrics(y, p, TH[name])
    B = pd.DataFrame([all_metrics(y[i], p[i], TH[name]) for i in boot_idx])
    rows[name] = {k: f"{v:.3f} [{B[k].quantile(.025):.3f}, {B[k].quantile(.975):.3f}]" for k, v in point.items()}
rows["Always 'no AC'"] = {k: f"{v:.3f}" for k, v in all_metrics(y, np.zeros(len(y)), 0.5).items() if k not in ("ROC-AUC", "PR-AUC", "log loss")}
metrics_table = pd.DataFrame(rows).T; metrics_table

# %% [markdown]
# **Observation (282 unseen homes, 46 with an AC).**
# * **EBM: ROC-AUC 0.907 [0.84, 0.96], PR-AUC 0.750 [0.63, 0.86].** This matches cross-validation (0.908 / 0.770), so the model did not overfit to our tuning choices.
# * At the training-chosen threshold, EBM finds **65% of AC homes** with **68% precision**, correctly clears **94%** of non-AC homes, and reaches **F1 0.667** and **MCC 0.604**.
# * EBM has by far the **best-calibrated probabilities** (Brier 0.074, log loss 0.25, vs 0.10 / 0.35 for XGBoost). Its "x% likely" numbers can be trusted.
# * **Accuracy is a trap:** "always no AC" scores 83.7%. EBM's 89.4% looks only a little better, but the naive rule finds *zero* AC homes (MCC 0).
# * The **mean-kW baseline** is clearly weaker: F1 0.53, MCC 0.45, PR-AUC 0.52.
# * Logistic regression has a higher F1 here (0.727) at its own threshold. Threshold-based metrics on 46 positives are noisy (the F1 intervals overlap heavily), and its *ranking* (ROC-AUC 0.862) is significantly worse than EBM's (next cell).


# %% [markdown]
# ## 2. Is EBM really better on new homes? (paired bootstrap)
# For each bootstrap resample of the test homes we compute **metric(EBM) − metric(other)** on the *same* homes. If the 95% interval excludes 0, the difference is real.

# %%
rows = []
for other in ["Baseline: mean kW only", "Logistic regression", "XGBoost"]:
    for metric, fn in [("ROC-AUC", skm.roc_auc_score), ("PR-AUC", skm.average_precision_score)]:
        d = np.array([fn(y[i], P["EBM (main)"][i]) - fn(y[i], P[other][i]) for i in boot_idx])
        rows.append({"comparison": f"EBM − {other}", "metric": metric, "difference": d.mean(),
                     "95% CI": f"{np.percentile(d, 2.5):+.3f} to {np.percentile(d, 97.5):+.3f}", "EBM better in % of resamples": 100 * (d > 0).mean()})
pd.DataFrame(rows).round(3)

# %% [markdown]
# **Observation (paired bootstrap on the same test homes).**
# * **EBM vs the mean-kW baseline:** PR-AUC **+0.22**, 95% CI [+0.09, +0.34], **clearly significant**. ROC-AUC +0.07 (better in 97% of resamples; the CI just touches 0 because there are only 46 AC homes).
# * **EBM vs logistic regression:** ROC-AUC **+0.046** [+0.009, +0.088], **significant**.
# * **EBM vs XGBoost:** −0.009 [−0.031, +0.008], **no real difference**, as in cross-validation. EBM matches the best black-box model while staying fully explainable and better calibrated.


# %% [markdown]
# ## 3. Curves and confusion matrices

# %%
fig, ax = plt.subplots(1, 3, figsize=(21, 5.5))
for name, p in P.items():
    fpr, tpr, _ = skm.roc_curve(y, p); ax[0].plot(fpr, tpr, label=f"{name} ({skm.roc_auc_score(y, p):.3f})")
    pr, rc, _ = skm.precision_recall_curve(y, p); ax[1].plot(rc, pr, label=f"{name} ({skm.average_precision_score(y, p):.3f})")
ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set_xlabel("false positive rate"); ax[0].set_ylabel("true positive rate (recall)"); ax[0].set_title("ROC curve (test homes)"); ax[0].legend(fontsize=8)
ax[1].axhline(y.mean(), color="k", ls="--", label="no skill"); ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision"); ax[1].set_title("Precision–recall (test homes)"); ax[1].legend(fontsize=8)
for name in ["EBM (main)", "XGBoost", "Logistic regression"]:
    fr, mp = calibration_curve(y, P[name], n_bins=6, strategy="quantile"); ax[2].plot(mp, fr, "o-", label=name)
ax[2].plot([0, 1], [0, 1], "k--"); ax[2].set_xlabel("predicted probability"); ax[2].set_ylabel("observed AC share"); ax[2].set_title("Calibration (test homes)"); ax[2].legend(fontsize=8)
savefig("curves")

# %% [markdown]
# **Observation.**
# * EBM's ROC and PR curves sit with XGBoost's and well above the baseline across all thresholds.
# * The calibration plot confirms that EBM's probabilities follow the diagonal, while XGBoost and logistic regression are pushed upward. Those two over-state the chance of an AC, a side effect of their class weighting.


# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
for a, (lbl, t) in zip(ax, [("balanced (max F1)", meta["thresholds"]["ebm"]["balanced"]), ("high precision (≥ 80%)", meta["thresholds"]["ebm"]["high_precision"])]):
    cm = skm.confusion_matrix(y, (P["EBM (main)"] >= t).astype(int))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=a, xticklabels=["no AC", "AC"], yticklabels=["no AC", "AC"])
    a.set_xlabel("predicted"); a.set_ylabel("actual"); a.set_title(f"EBM, {lbl}: threshold {t:.2f}")
savefig("confusion")

# %% [markdown]
# **Observation.**
# * **Balanced threshold (0.385):** 30 of 46 AC homes found, 14 false alarms among 236 non-AC homes, 222 correctly cleared.
# * **High-precision threshold (0.511, chosen on training data for ≥ 80% precision):** 26 found and 12 false alarms. On the test homes, precision reaches 68% rather than 80%. With so few positives, precision targets set on training data are only approximate. This is reported honestly.


# %% [markdown]
# ## 4. Choosing the operating point (business view)
# Imagine a utility running a **demand-response or inverter-AC upgrade campaign** that contacts the homes the model flags. Each threshold gives a different trade-off: **how many real AC homes are reached, and how many contacts are wasted?**

# %%
rows = []
for t in [0.2, 0.3, meta["thresholds"]["ebm"]["balanced"], 0.45, meta["thresholds"]["ebm"]["high_precision"], 0.6, 0.7]:
    yh = P["EBM (main)"] >= t; tp = (yh & (y == 1)).sum()
    rows.append({"threshold": round(t, 3), "homes flagged": int(yh.sum()), "real AC homes found": f"{tp} of {y.sum()}",
                 "precision": tp / max(yh.sum(), 1), "recall": tp / y.sum(), "wasted contacts per 100 flagged": 100 * (1 - tp / max(yh.sum(), 1))})
pd.DataFrame(rows).round(3)

# %% [markdown]
# **Observation and decision.**
# * A **wide campaign** (threshold 0.2) reaches **83% of AC homes**, but about 37 of every 100 contacts are wasted.
# * A **targeted campaign** (0.6–0.7) wastes only **20–22 of every 100** contacts, but reaches about half of the AC homes.
#
# The app lets the user **choose the operating point** and shows this trade-off, with the **balanced** threshold (0.385) as the default.


# %% [markdown]
# ## 5. Does it work equally well for every kind of home?

# %%
TEe = TE.assign(p=P["EBM (main)"], y=y, pred=(P["EBM (main)"] >= TH["EBM (main)"]).astype(int))
TEe["solar"] = np.where(TEe.exports_solar == 1, "solar", "non-solar")
TEe["data"] = pd.cut(TEe.n_days, [0, 90, 180, 400], labels=["< 90 days", "90–180 days", "> 180 days"])
TEe["ac_type"] = np.where(~TEe.y.astype(bool), "no AC", np.where(TEe.ac_inverter_any_w1 == True, "inverter AC", "fixed-speed AC"))
rows = []
for col in ["solar", "socio_economic_class", "data"]:
    for g, d in TEe.groupby(col, observed=True):
        r = {"subgroup": f"{col} = {g}", "homes": len(d), "AC homes": int(d.y.sum())}
        if 0 < d.y.sum() < len(d):
            r |= {"ROC-AUC": skm.roc_auc_score(d.y, d.p), "PR-AUC": skm.average_precision_score(d.y, d.p)}
        r |= {"recall": skm.recall_score(d.y, d.pred, zero_division=np.nan) if d.y.sum() else np.nan,
              "false-alarm rate": ((d.pred == 1) & (d.y == 0)).sum() / max((d.y == 0).sum(), 1)}
        rows.append(r)
for g, d in TEe[TEe.y == 1].groupby("ac_type"):
    rows.append({"subgroup": f"AC type = {g}", "homes": len(d), "AC homes": len(d), "recall": d.pred.mean()})
sub = pd.DataFrame(rows).set_index("subgroup"); sub.round(3)

# %% [markdown]
# **Observation (fairness and robustness).**
# * **Non-solar homes: ROC-AUC 0.883.** The model detects ACs without the solar shortcut, consistent with the NB04 design. In solar homes it finds more ACs (recall 0.80) but also raises more false alarms (3 of 9 non-AC solar homes). Solar owners in this sample tend to have larger, AC-like night loads.
# * **Socio-economic class:** strong for classes A and B (AUC 0.89–0.92) but weaker for **class C (0.78)**, where there are only 5 AC homes. Recall is uneven (A 0.85, B 0.33), which is driven by the small number of positives. **Limitation:** more labelled AC homes in middle-income groups are needed to confirm fairness.
# * **Amount of data:** accuracy holds even for homes with **fewer than 90 days** (AUC 0.99 on 47 homes, 7 ACs; small sample).
# * **AC type:** inverter ACs are found 69% of the time, fixed-speed 50% (only 10 homes). There is no sign that the newer inverter ACs are harder to detect.


# %% [markdown]
# ## 6. Error analysis: what do the mistakes look like?
# We compare the **average daily load curve** of correctly found AC homes (true positives), missed AC homes (false negatives), false alarms (false positives) and correctly cleared homes (true negatives).

# %%
TEe["outcome"] = np.select([(TEe.y == 1) & (TEe.pred == 1), (TEe.y == 1) & (TEe.pred == 0), (TEe.y == 0) & (TEe.pred == 1)],
                           ["found AC (TP)", "missed AC (FN)", "false alarm (FP)"], "correct no-AC (TN)")
print(TEe.outcome.value_counts())
r = load_readings(("household_ID", "ts", "kw"), households=TEe.index)
r = r[r.kw <= 15]; r["hour"] = r.ts.dt.hour
prof = r.groupby([GROUP, "hour"], observed=True).kw.mean().reset_index().merge(TEe[["outcome"]], left_on=GROUP, right_index=True)
fig, ax = plt.subplots(figsize=(11, 5))
sns.lineplot(data=prof, x="hour", y="kw", hue="outcome", errorbar=("ci", 90), ax=ax,
             hue_order=["found AC (TP)", "missed AC (FN)", "false alarm (FP)", "correct no-AC (TN)"])
ax.set_xticks(range(0, 24, 2)); ax.set_ylabel("mean kW"); ax.set_title("Average day of each outcome group (test homes)")
savefig("error_profiles")
cols = ["mean_kw", "night_kw", "nights_with_1h_run_share", "night_run_max_h", "night_switch_on_per_night", "n_days", "exports_solar"]
TEe.groupby("outcome")[cols].median().round(3)

# %% [markdown]
# **Observation (what the mistakes look like).**
# * **Found ACs (TP)** show the classic AC curve: high from 6 pm until 6 am, with long night runs (median longest run **6.1 h**).
# * **False alarms (FP)** look **almost identical**: a night bump, a median longest run of 4.75 h, and frequent compressor-like switch-ons. On the meter they behave like AC homes.
# * **Missed ACs (FN)** look much more like non-AC homes: only a small evening rise, no long night runs (longest run 0.75 h).
#
# The model is confused only when the **load pattern itself is ambiguous**.



# %% [markdown]
# ### Are the "false alarms" really mistakes? Checking later survey waves
# The label is AC ownership in **wave 1**. If a false-alarm home reported an AC in **wave 2 or 3**, the model may have been right and the old label wrong. Likewise, a missed AC home that no longer has an AC later may have stopped using it.

# %%
from src.data import load_labels
L = load_labels().set_index(GROUP)
chk = TEe[["outcome"]].join(L[["n_acs_w1", "n_acs_w2", "n_acs_w3", "ac_hours_week_w1"]])
chk["AC in wave 2 or 3"] = (chk.n_acs_w2.fillna(0) > 0) | (chk.n_acs_w3.fillna(0) > 0)
chk["reported 0 AC hours (w1)"] = (chk.n_acs_w1 > 0) & (chk.ac_hours_week_w1 == 0)
chk.groupby("outcome").agg(homes=("n_acs_w1", "size"), **{"share with AC in wave 2 or 3": ("AC in wave 2 or 3", "mean"),
                                                       "share of AC owners reporting 0 h (w1)": ("reported 0 AC hours (w1)", "mean"),
                                                       "median AC hours/week (w1)": ("ac_hours_week_w1", "median")}).round(3)

# %%
metrics_table.to_csv(REPORTS_DIR / "test_metrics.csv"); sub.round(4).to_csv(REPORTS_DIR / "test_subgroups.csv")

# **Observation: many "errors" are not really model mistakes.**
# * **False alarms:** **21%** reported an AC in a later survey wave (vs 0.9% of correctly cleared homes). Some homes probably **got an AC after wave 1**, and the model saw it in the meter data before the survey label caught up.
# * **Missed ACs:** **44% of these owners reported using their AC 0 hours** in the survey week (median **1 h/week**, vs **24.5 h/week** for the ACs the model found). The model misses ACs that are **owned but barely used**.
#
# **Meaning:** the model detects **AC *use***, not ownership on paper. For a utility planning peak demand or a demand-response programme, *use* is what matters: an AC that is never switched on adds no load. Measured against "uses an AC", the model's real accuracy is higher than the ownership-based metrics suggest.
#
# ## Summary of the final evaluation
# | Question | Answer |
# |---|---|
# | Ranking quality on new homes | ROC-AUC **0.907** [0.84, 0.96], PR-AUC **0.750** [0.63, 0.86] |
# | Without the solar shortcut | non-solar ROC-AUC **0.883** |
# | At the balanced threshold | precision 0.68, recall 0.65, specificity 0.94, F1 0.67, MCC 0.60 |
# | Probabilities trustworthy? | yes: best calibrated (Brier 0.074) |
# | vs mean-kW baseline | PR-AUC +0.22 (significant) |
# | vs logistic regression / XGBoost | significantly better / tied |
# | Weak spots | middle-income class C (few positives); rarely used ACs; solar homes with AC-like loads |
# | Nature of errors | false alarms often gained an AC later; missed ACs are barely used |
#
# **Next → Notebook 07:** explainable AI. What exactly has EBM learned, and does it match the physics of how an AC works?
