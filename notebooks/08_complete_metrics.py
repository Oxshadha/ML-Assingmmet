# %% [markdown]
# # 08 · Complete Evaluation: Every Relevant Metric
#
# The model solves a **regression** problem (predict kWh). Two **classification** questions follow directly from it and matter for the user's bill:
#
# 1. **Binary:** *Will the household be in the expensive tariff schedule (> 180 kWh/month)?* Above 180 kWh, PUCSL charges a Rs 2,500 fixed charge and Rs 100 per unit beyond 180, so the bill jumps sharply.
# 2. **Multi-class (ordinal):** *Which of the 6 tariff blocks will the bill fall in?* (0–30, 31–60, 61–90, 91–120, 121–180, 180+ kWh)
#
# So we report **four families of metrics**, all on the **locked test set** (805 unseen households):
#
# | Family | Metrics |
# |---|---|
# | A. Regression error | MAE, MSE, RMSE, R², adjusted R², explained variance, MedAE, max error, MAPE, sMAPE, WAPE, RMSLE, **MASE** |
# | B. Probabilistic range (NGBoost + conformal) | coverage (PICP), mean width (MPIW), pinball loss, Winkler interval score |
# | C. Binary (> 180 kWh) | accuracy, balanced accuracy, precision, recall, specificity, F1, MCC, ROC-AUC, PR-AUC, Brier score |
# | D. Multi-class tariff block | accuracy, macro and weighted precision / recall / F1, Cohen's κ (linear-weighted, for ordered classes) |
#
# Each model is compared with a **naive baseline** that always predicts the training average. Most metrics only mean something *relative* to such a baseline.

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
from sklearn import metrics as skm
from sklearn.calibration import calibration_curve

from src.config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, TARGET, GROUP, FEATURES
from src.modeling import load_dataset, split, TARIFF_EDGES
from src import models as M

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 180, "display.max_columns", 30)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"08_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

train, test = split(load_dataset())
Xte, y = test[FEATURES], test[TARGET].to_numpy()
models = {n: joblib.load(MODELS_DIR / f"{n}.joblib") for n in ["ebm", "xgboost", "ridge", "ngboost"]}
qcal = json.loads((MODELS_DIR / "interval_calibration.json").read_text())["q"]
preds = {"EBM (main)": models["ebm"].predict(Xte), "XGBoost": models["xgboost"].predict(Xte),
         "Ridge": models["ridge"].predict(Xte), "NGBoost": models["ngboost"].predict(Xte),
         "Naive baseline (train mean)": np.full(len(y), train[TARGET].mean())}
preds = {k: np.clip(v, 0, None) for k, v in preds.items()}
n, p_feats = len(y), len(FEATURES)
print(f"test rows {n:,} | households {test[GROUP].nunique()} | share > 180 kWh: {np.mean(y > 180):.1%}")

# %% [markdown]
# ## A. Regression metrics
# * **MASE** (mean absolute *scaled* error) = MAE ÷ MAE of the naive baseline. Below 1 means better than naive, and 0.65 means 35% less error. It is unit-free, so it can be compared across datasets.
# * **MAPE** explodes when the real bill is close to 0 (dividing by a tiny number), so it is computed only on bills ≥ 10 kWh. **sMAPE** and **WAPE** are more stable alternatives.

# %%
naive_mae = np.mean(np.abs(y - preds["Naive baseline (train mean)"]))
def regression_report(y, p):
    r2 = skm.r2_score(y, p); keep = y >= 10
    return {"MAE": skm.mean_absolute_error(y, p), "MSE": skm.mean_squared_error(y, p),
            "RMSE": np.sqrt(skm.mean_squared_error(y, p)), "R²": r2,
            "Adjusted R²": 1 - (1 - r2) * (n - 1) / (n - p_feats - 1),
            "Explained variance": skm.explained_variance_score(y, p),
            "MedAE": skm.median_absolute_error(y, p), "Max error": skm.max_error(y, p),
            "MAPE % (y≥10)": 100 * skm.mean_absolute_percentage_error(y[keep], p[keep]),
            "sMAPE %": 100 * np.mean(2 * np.abs(p - y) / (np.abs(y) + np.abs(p) + 1e-9)),
            "WAPE %": 100 * np.abs(y - p).sum() / y.sum(),
            "RMSLE": np.sqrt(skm.mean_squared_log_error(y, p)),
            "MASE (vs naive)": skm.mean_absolute_error(y, p) / naive_mae}
regA = pd.DataFrame({k: regression_report(y, v) for k, v in preds.items()}).T
regA.round(3)

# %% [markdown]
# **Observation.**
# * All three tuned models beat the naive baseline on **every** regression metric: MAE 50 vs 72 kWh, RMSE 103 vs 131, R² 0.38 vs 0.
# * **MASE = 0.70**: the model makes **30% less error** than guessing the average bill.
# * **RMSE (103) is about twice the MAE (50)**: a minority of very large misses (max 2,249 kWh, an extreme household-month) inflate RMSE. The median error is only 28 kWh.
# * **Adjusted R² (0.376) ≈ R² (0.378)**: with 7,928 test rows, 31 features cost almost nothing, so there is no sign of feature bloat.
# * **MAPE (51%)** is much larger than **WAPE (40%)**, because small bills (e.g. 15 kWh predicted as 40) produce huge percentages. This is why WAPE and sMAPE are the better % measures here.


# %% [markdown]
# **How to read the regression metrics (EBM):**

# %%
e = regA.loc["EBM (main)"]; nb = regA.loc["Naive baseline (train mean)"]
meaning = pd.DataFrame([
    ("MAE", f"{e['MAE']:.1f} kWh", "on average a prediction is this far from the real bill", f"naive: {nb['MAE']:.1f}"),
    ("MSE", f"{e['MSE']:.0f} kWh²", "squared error; punishes big misses; the quantity squared-error models minimise", f"naive: {nb['MSE']:.0f}"),
    ("RMSE", f"{e['RMSE']:.1f} kWh", "like MAE but big misses count more; RMSE ≫ MAE means a few large misses", f"naive: {nb['RMSE']:.1f}"),
    ("R²", f"{e['R²']:.3f}", "share of the variation in bills the model explains (0 = no better than average)", "naive: ≈ 0"),
    ("Adjusted R²", f"{e['Adjusted R²']:.3f}", "R² penalised for the number of features (31); almost unchanged → no feature bloat", ""),
    ("MedAE", f"{e['MedAE']:.1f} kWh", "half of all predictions are within this distance", f"naive: {nb['MedAE']:.1f}"),
    ("Max error", f"{e['Max error']:.0f} kWh", "single worst miss: an extreme household-month", ""),
    ("MAPE (y≥10)", f"{e['MAPE % (y≥10)']:.0f} %", "average % error; inflated by small bills, so read with WAPE", f"naive: {nb['MAPE % (y≥10)']:.0f} %"),
    ("sMAPE", f"{e['sMAPE %']:.0f} %", "symmetric % error, bounded 0–200%", f"naive: {nb['sMAPE %']:.0f} %"),
    ("WAPE", f"{e['WAPE %']:.0f} %", "total error ÷ total consumption; the most stable % measure", f"naive: {nb['WAPE %']:.0f} %"),
    ("RMSLE", f"{e['RMSLE']:.3f}", "error on a log scale: judges small and large homes by *relative* error", f"naive: {nb['RMSLE']:.3f}"),
    ("MASE", f"{e['MASE (vs naive)']:.3f}", f"{(1 - e['MASE (vs naive)']) * 100:.0f}% less absolute error than always guessing the average", "naive: 1.000"),
], columns=["metric", "EBM", "meaning", "baseline"])
meaning


# %% [markdown]
# **How good is this compared with other studies?** Published models that predict household electricity use from survey, socio-demographic and appliance data typically explain **R² ≈ 0.3–0.5**:
# * UCL study of 845 English households (appliances + socio-demographics): R² = 0.39
# * Malaysian survey: 0.46
# * Greek study of 5,515 households: 0.36
# * A 2024 UK study notes that most such models stay below 0.5
#
# Our **R² = 0.378** on *unseen* households sits within this range. Many of those studies report the fit on the same households they modelled, so our test is the stricter one.

# %% [markdown]
# ## B. Probabilistic range metrics (NGBoost + conformal calibration)
# * **PICP:** share of real bills inside the range (target: the nominal level)
# * **MPIW:** mean range width (narrower is better, *if* coverage holds)
# * **Pinball loss:** the proper error measure for quantile predictions (lower is better)
# * **Winkler score:** width + a penalty for every bill outside the range (lower is better; it rewards ranges that are both narrow *and* honest)

# %%
def winkler(y, lo, hi, alpha):
    return np.mean((hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi))
def pinball(y, qpred, tau):
    d = y - qpred; return np.mean(np.maximum(tau * d, (tau - 1) * d))
rows = []
for level in (0.8, 0.95):
    for name, q in [("uncalibrated", None), ("conformal", qcal[f"{level:.2f}"])]:
        lo, hi, med = M.ngb_interval(models["ngboost"], Xte, level, q=q)
        a = 1 - level
        rows.append({"level": level, "version": name, "PICP %": 100 * np.mean((y >= lo) & (y <= hi)),
                     "MPIW kWh": np.mean(hi - lo), "median width kWh": np.median(hi - lo),
                     "pinball (lower q)": pinball(y, lo, a / 2), "pinball (upper q)": pinball(y, hi, 1 - a / 2),
                     "Winkler score": winkler(y, lo, hi, a)})
probB = pd.DataFrame(rows); probB.round(2)

# %% [markdown]
# **Observation.**
# * **80% range:** conformal calibration lifts coverage from 71% to **84%** at almost the **same Winkler score** (292 vs 288). The ranges are honest at practically no extra cost.
# * **95% range:** coverage becomes honest (85% → 96%), but the ranges get very wide (median 502 kWh), and the Winkler score gets worse. A 95% range is not useful for this problem, which is why the app shows **80%**.
# * Pinball losses are similar for both versions; the lower quantile (10%) is predicted better than the upper one (90%), which is consistent with the heavy upper tail of bills.


# %% [markdown]
# ## C. Binary classification: "expensive tariff schedule" (> 180 kWh)
# Two ways to get a classifier from our models:
# * **Threshold the point prediction:** predicted kWh > 180 → "high". This gives accuracy, precision, recall, F1 and so on.
# * **Probability:** NGBoost gives a full distribution, so **P(kWh > 180)** comes directly from it. (We widen σ by the conformal factor from NB05b, because the raw distribution is over-confident.) For ROC-AUC, any model's predicted kWh can serve as a ranking score.
#
# ~13% of test months are above 180 kWh, so the classes are **imbalanced**. Accuracy alone is misleading here, which is why balanced accuracy, F1, MCC and PR-AUC are included.

# %%
pos = (y > 180).astype(int)
d = models["ngboost"][-1].pred_dist(models["ngboost"][:-1].transform(Xte))
mu, sig = np.log(d.params["scale"]), d.params["s"]
widen = qcal["0.80"] / stats.norm.ppf(0.9)
prob_high = {"NGBoost P(>180), raw σ": 1 - stats.norm.cdf((np.log(180) - mu) / sig),
             "NGBoost P(>180), calibrated σ": 1 - stats.norm.cdf((np.log(180) - mu) / (sig * widen))}
def binary_report(y_true, label, score):
    tn, fp, fn, tp = skm.confusion_matrix(y_true, label, labels=[0, 1]).ravel()
    return {"accuracy": skm.accuracy_score(y_true, label), "balanced accuracy": skm.balanced_accuracy_score(y_true, label),
            "precision": skm.precision_score(y_true, label, zero_division=0), "recall (sensitivity)": skm.recall_score(y_true, label),
            "specificity": tn / (tn + fp), "F1": skm.f1_score(y_true, label), "MCC": skm.matthews_corrcoef(y_true, label),
            "ROC-AUC": skm.roc_auc_score(y_true, score), "PR-AUC (avg precision)": skm.average_precision_score(y_true, score)}
binC = {k: binary_report(pos, (v > 180).astype(int), v) for k, v in preds.items() if not k.startswith("Naive")}
for k, pr in prob_high.items():
    binC[k] = {**binary_report(pos, (pr > 0.5).astype(int), pr), "Brier score": skm.brier_score_loss(pos, pr)}
binC["Naive: always 'not high'"] = binary_report(pos, np.zeros_like(pos), np.zeros(len(pos)) + 0.5)
binC = pd.DataFrame(binC).T; binC.round(3)


# %% [markdown]
# **Observation.** Lowering the threshold to the F1-best value from the training data (0.34) trades precision for recall: it now catches **58%** of expensive months (up from 38%), balanced accuracy rises to 0.75, and F1 stays about the same (0.58). Which threshold to use is a **user choice**: a household that wants early warning should prefer higher recall.

# %% [markdown]
# **Observation.**
# * **Accuracy is misleading here:** always saying "not high" already scores **84.5%**. EBM's 88.6% looks only slightly better, but the naive rule finds **zero** expensive bills (recall 0, F1 0, MCC 0).
# * EBM's real skill: **ROC-AUC = 0.867**. If we pick a random high-use month and a random normal month, the model ranks the high-use one higher 87% of the time.
# * At the 180 kWh cut: **precision 0.68** (when it warns "expensive", it is right two times out of three), **recall 0.49** (it catches half of the expensive months), **F1 0.57**, MCC 0.51, specificity 0.96.
# * The raw and calibrated NGBoost probabilities give **identical labels at 0.5**, because P(> 180) > 0.5 exactly when the median is above 180. The widened σ makes the Brier score slightly *worse* (0.093 vs 0.090). Widening the range fixes *coverage*, but it does not make the "> 180" probability better calibrated. That would need its own calibration (future work).


# %% [markdown]
# A threshold of 0.5 is not always the best one: catching more expensive bills costs more false alarms. We choose the probability threshold that maximises F1 **on training households** (out-of-fold would be ideal; here we use the training fit as a simple, leak-free choice) and then apply it to the test set.

# %%
dtr = models["ngboost"][-1].pred_dist(models["ngboost"][:-1].transform(train[FEATURES]))
ptr = 1 - stats.norm.cdf((np.log(180) - np.log(dtr.params["scale"])) / (dtr.params["s"] * widen))
ths = np.linspace(.05, .9, 86); f1s = [skm.f1_score((train[TARGET] > 180).astype(int), (ptr > t).astype(int)) for t in ths]
t_best = ths[int(np.argmax(f1s))]
binC.loc[f"NGBoost calibrated, threshold {t_best:.2f} (F1-tuned on train)"] = binary_report(pos, (prob_high["NGBoost P(>180), calibrated σ"] > t_best).astype(int), prob_high["NGBoost P(>180), calibrated σ"]) | {"Brier score": skm.brier_score_loss(pos, prob_high["NGBoost P(>180), calibrated σ"])}
binC.round(3)

# %%
fig, ax = plt.subplots(1, 4, figsize=(24, 5.2))
for name, sc in [("EBM kWh", preds["EBM (main)"]), ("XGBoost kWh", preds["XGBoost"]), ("NGBoost P(>180) calibrated", prob_high["NGBoost P(>180), calibrated σ"])]:
    fpr, tpr, _ = skm.roc_curve(pos, sc); ax[0].plot(fpr, tpr, label=f"{name} (AUC {skm.roc_auc_score(pos, sc):.3f})")
    pr, rc, _ = skm.precision_recall_curve(pos, sc); ax[1].plot(rc, pr, label=f"{name} (AP {skm.average_precision_score(pos, sc):.3f})")
ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set_xlabel("false positive rate"); ax[0].set_ylabel("true positive rate"); ax[0].set_title("ROC: > 180 kWh"); ax[0].legend(fontsize=8)
ax[1].axhline(pos.mean(), color="k", ls="--", label="no-skill"); ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision"); ax[1].set_title("Precision–recall"); ax[1].legend(fontsize=8)
for k, pr in prob_high.items():
    fr, mp = calibration_curve(pos, pr, n_bins=10, strategy="quantile")
    ax[2].plot(mp, fr, "o-", label=k)
ax[2].plot([0, 1], [0, 1], "k--"); ax[2].set_xlabel("predicted P(> 180)"); ax[2].set_ylabel("observed share > 180"); ax[2].set_title("Probability calibration"); ax[2].legend(fontsize=8)
cm = skm.confusion_matrix(pos, (prob_high["NGBoost P(>180), calibrated σ"] > t_best).astype(int))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax[3], xticklabels=["≤180", ">180"], yticklabels=["≤180", ">180"])
ax[3].set_xlabel("predicted"); ax[3].set_ylabel("actual"); ax[3].set_title(f"Confusion matrix (threshold {t_best:.2f})")
savefig("binary_high_use")

# %% [markdown]
# **Observation.**
# * The ROC curves of EBM and XGBoost are almost identical (AUC 0.867).
# * The precision–recall curves sit far above the no-skill line (15.5%).
# * The calibration plot shows the NGBoost probabilities are reasonably close to the diagonal in the middle range.


# %% [markdown]
# ## D. Multi-class: which tariff block?
# The 6 blocks are **ordered**, so a mistake into the *next* block is less serious than a jump of three blocks. **Linear-weighted Cohen's κ** accounts for this: 0 = chance, 1 = perfect, and 0.4–0.6 is usually called "moderate".

# %%
labels = ["0-30", "31-60", "61-90", "91-120", "121-180", "180+"]
band = lambda v: np.digitize(v, TARIFF_EDGES[1:-1], right=True)
yt = band(y)
multiD = {}
for k, v in preds.items():
    yp = band(v)
    multiD[k] = {"accuracy": skm.accuracy_score(yt, yp), "within ±1 block": np.mean(np.abs(yt - yp) <= 1),
                 "macro precision": skm.precision_score(yt, yp, average="macro", zero_division=0),
                 "macro recall": skm.recall_score(yt, yp, average="macro", zero_division=0),
                 "macro F1": skm.f1_score(yt, yp, average="macro", zero_division=0),
                 "weighted F1": skm.f1_score(yt, yp, average="weighted", zero_division=0),
                 "Cohen κ (linear)": skm.cohen_kappa_score(yt, yp, weights="linear")}
multiD = pd.DataFrame(multiD).T; multiD.round(3)

# %% [markdown]
# **Observation.**
# * The exact block is right **38%** of the time, vs 20% for the naive baseline.
# * The predicted block is within ±1 of the real one **81%** of the time.
# * **Linear-weighted κ = 0.41**: "moderate" agreement beyond chance (the naive baseline scores 0).
# * The blocks are narrow (30–60 kWh wide) compared with the typical error (MAE 50 kWh), so exact-block accuracy is naturally limited. Being within ±1 block is the practically relevant figure for a bill estimate.


# %%
print(skm.classification_report(yt, band(preds["EBM (main)"]), target_names=labels, digits=3, zero_division=0))

# %% [markdown]
# **Observation.**
# * The **0–30 kWh** block has very low recall (0.105): tiny users are almost always predicted higher. This is the *regression to the mean* found in NB06.
# * The **180+** block is detected best (F1 0.57, precision 0.68), because heavy users have distinctive features (ACs, large houses).
# * The middle blocks (61–180) are the hardest to tell apart, because neighbouring homes there have very similar survey profiles.


# %% [markdown]
# ## E. How sure are we? 95% bootstrap intervals for the headline metrics (EBM)

# %%
rng = np.random.default_rng(0); rows_of = test.groupby(GROUP).indices; ids = list(rows_of)
pe, sc = preds["EBM (main)"], prob_high["NGBoost P(>180), calibrated σ"]
B = []
for _ in range(500):
    i = np.concatenate([rows_of[h] for h in rng.choice(ids, len(ids))])
    B.append({"MAE": np.mean(np.abs(y[i] - pe[i])), "RMSE": np.sqrt(np.mean((y[i] - pe[i]) ** 2)), "R²": skm.r2_score(y[i], pe[i]),
              "MASE": np.mean(np.abs(y[i] - pe[i])) / np.mean(np.abs(y[i] - preds["Naive baseline (train mean)"][i])),
              "ROC-AUC (>180)": skm.roc_auc_score(pos[i], sc[i]), "F1 (>180)": skm.f1_score(pos[i], (sc[i] > t_best).astype(int)),
              "Tariff-block κ": skm.cohen_kappa_score(yt[i], band(pe[i]), weights="linear")})
B = pd.DataFrame(B)
ci = pd.DataFrame({"estimate": B.mean(), "95% CI low": B.quantile(.025), "95% CI high": B.quantile(.975)}); ci.round(3)

# %%
with open(REPORTS_DIR / "all_metrics.md", "w") as f:
    for title, df in [("A. Regression", regA), ("B. Probabilistic ranges", probB.set_index(["level", "version"])),
                      ("C. Binary > 180 kWh", binC), ("D. Tariff block (multi-class)", multiD), ("E. EBM 95% bootstrap CIs", ci)]:
        f.write(f"## {title}\n\n{df.round(3).to_markdown()}\n\n")
print("saved reports/all_metrics.md")

# ## Summary: the full metric picture for EBM (test set, 95% CI)
# | Question | Metric | Value |
# |---|---|---|
# | How far off is a typical prediction? | MAE / MedAE | **50.1 kWh** [45.6, 56.4] / 28 kWh |
# | How far off, counting big misses more? | RMSE / MSE | 101 kWh [78, 134] / 10,572 kWh² |
# | How much variation is explained? | R² / adjusted R² | **0.375** [0.26, 0.49] / 0.376 |
# | Better than a naive guess? | MASE | **0.70** [0.66, 0.74] → 30% less error |
# | % error | WAPE / sMAPE / MAPE (≥ 10 kWh) | 40% / 40% / 51% |
# | Honest ranges? | PICP80 / Winkler | 84% / 292 |
# | Spot expensive (> 180 kWh) months? | ROC-AUC / F1 / precision / recall | **0.85** [0.81, 0.88] / 0.57 / 0.68 / 0.49 |
# | Right tariff block? | accuracy / ±1 block / κ | 38% / **81%** / 0.41 [0.37, 0.45] |
#
# **Verdict:** the model is clearly and significantly better than naive guessing on every metric. It sits in the typical range of published survey-based models (R² 0.3–0.5), and it identifies expensive months well (AUC 0.85). Its main weakness is exact prediction for unusual homes, which is explained in NB06 (stable household effects that the survey does not capture).
