# %% [markdown]
# # 05b · Calibrating the Prediction Intervals (Conformal Prediction)
#
# **Problem found in NB05:** NGBoost's "80% range" contained the real bill only **65%** of the time. The predicted distributions are too narrow, so the model is over-confident.
#
# **Fix: split conformal prediction (normalised).** It makes no assumptions about the data and comes with a **coverage guarantee**:
# 1. NGBoost says log(kWh) ~ Normal(μ, σ) for each household-month.
# 2. On data the model did **not** train on, measure how many σ's away the real value fell: **score = |log(y) − μ| / σ**.
# 3. For an 80% range, take the 80th percentile of these scores, **q₈₀** (with a small finite-sample correction).
# 4. The new range is **exp(μ ± q₈₀·σ)**. By construction, about 80% of new bills fall inside.
#
# The model's *shape* (which homes are more uncertain, via σ) is kept; only the *width* is corrected. If NGBoost were already calibrated, q₈₀ would equal the Normal value 1.28.
#
# **No leakage:** the scores come from **out-of-fold** predictions on the *training* households (5-fold GroupKFold). The test set stays locked until NB06.

# %%
import sys, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import GroupKFold

from src.config import FIGURES_DIR, MODELS_DIR, TARGET, GROUP, FEATURES
from src.modeling import load_dataset, split
from src import models as M

sns.set_theme(style="whitegrid", context="notebook")
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"05b_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

train, _test_locked = split(load_dataset())
X, y, groups = train[FEATURES], train[TARGET].to_numpy(), train[GROUP].to_numpy()

# %% [markdown]
# ## 1. Out-of-fold NGBoost distributions

# %%
mu, sigma = np.zeros(len(y)), np.zeros(len(y))
for tr, va in GroupKFold(5).split(X, y, groups):
    ng = M.make_ngboost().fit(X.iloc[tr], y[tr])
    d = ng[-1].pred_dist(ng[:-1].transform(X.iloc[va]))
    mu[va], sigma[va] = np.log(d.params["scale"]), d.params["s"]
scores = np.abs(np.log(y) - mu) / sigma
print(f"median predicted sigma (log scale): {np.median(sigma):.3f}")

# %%
LEVELS = np.array([.1, .2, .3, .4, .5, .6, .7, .8, .9, .95])
def conformal_q(sc, level):
    n = len(sc); return float(np.quantile(sc, min(1.0, np.ceil((n + 1) * level) / n), method="higher"))
qtab = pd.DataFrame({"level": LEVELS,
                     "normal_z (uncalibrated)": stats.norm.ppf((1 + LEVELS) / 2),
                     "conformal_q": [conformal_q(scores, L) for L in LEVELS]})
qtab["widening_factor"] = qtab["conformal_q"] / qtab["normal_z (uncalibrated)"]
qtab.round(3)

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
sns.histplot(scores, bins=80, stat="density", ax=ax[0], label="real scores")
xx = np.linspace(0, 5, 200); ax[0].plot(xx, 2 * stats.norm.pdf(xx), "r--", label="if NGBoost were calibrated (|N(0,1)|)")
ax[0].set_xlim(0, 5); ax[0].set_xlabel("|log y − μ| / σ"); ax[0].legend(); ax[0].set_title("How far real bills fall from the prediction")
ax[1].plot(qtab.level, qtab["normal_z (uncalibrated)"], "o-", label="uncalibrated (Normal z)")
ax[1].plot(qtab.level, qtab.conformal_q, "s-", label="conformal q")
ax[1].set_xlabel("interval level"); ax[1].set_ylabel("half-width in σ units"); ax[1].legend(); ax[1].set_title("Required interval half-width")
savefig("scores")

# %% [markdown]
# **Observation.**
# * The real scores have a **heavier tail** than the red curve. More bills land far from the prediction than a Normal distribution expects.
# * To really cover 80% of bills, the range must reach **±1.91σ instead of ±1.28σ** (1.49× wider). For 95% it must reach ±4.2σ (2.15× wider).
# * The widening factor **grows with the level**, which is a sign of **heavy tails**: a few months are very unusual (travel, guests, a broken meter reading, renovation). This is exactly the kind of uncertainty users should be told about.


# %% [markdown]
# ## 2. Does calibration really work? An honest check on separate households
# We split the training households in two halves: **compute q on half A, then measure coverage on half B** (and the other way round). The coverage is measured on households that played no part in choosing q.

# %%
hh = np.unique(groups); rng = np.random.default_rng(0); rng.shuffle(hh)
half = np.isin(groups, hh[: len(hh) // 2])
rows = []
for name, cal, ev in [("A→B", half, ~half), ("B→A", ~half, half)]:
    for L in LEVELS:
        z = stats.norm.ppf((1 + L) / 2); q = conformal_q(scores[cal], L)
        rows.append({"split": name, "level": L,
                     "coverage_before": np.mean(scores[ev] <= z), "coverage_after": np.mean(scores[ev] <= q),
                     "width_before_kWh": np.mean(np.exp(mu[ev] + z * sigma[ev]) - np.exp(mu[ev] - z * sigma[ev])),
                     "width_after_kWh": np.mean(np.exp(mu[ev] + q * sigma[ev]) - np.exp(mu[ev] - q * sigma[ev]))})
check = pd.DataFrame(rows).groupby("level").mean(numeric_only=True)
check.round(3)

# %%
fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.plot([0, 1], [0, 1], "k--", label="perfect")
ax.plot(check.index, check.coverage_before, "o-", color="tab:red", label="NGBoost as-is")
ax.plot(check.index, check.coverage_after, "s-", color="tab:green", label="after conformal calibration")
ax.set_xlabel("promised coverage"); ax.set_ylabel("real coverage on unseen households"); ax.legend(); ax.set_title("Reliability diagram")
savefig("reliability")

# %% [markdown]
# **Observation.**
# * **Before:** NGBoost's ranges under-cover at every level (an 80% range really covers 65%).
# * **After:** coverage on households never used for calibration matches the promise **exactly** at every level (0.80 → 0.80, 0.95 → 0.95).
# * **The price is honesty:** the average 80% range widens from 110 to 174 kWh. This is the true uncertainty of predicting *one month* of *one home* from a survey. A narrower range would simply be wrong 35% of the time instead of 20%.
#
# **Decision:** the app and API show **calibrated 80% ranges**: exp(μ ± q₈₀·σ) with q₈₀ = 1.91. We show 80% rather than 95%, because a 95% range here is too wide to be useful (about 611 kWh on average).


# %% [markdown]
# ## 3. Save the calibration for the app
# q is recomputed on **all** training households (the most data) and stored. The app and API use it for every range they show.

# %%
calib = {"method": "normalised split-conformal on out-of-fold NGBoost (LogNormal) predictions",
         "score": "|log(y) - mu| / sigma", "n_calibration_rows": int(len(scores)),
         "q": {f"{L:.2f}": conformal_q(scores, L) for L in LEVELS}}
(MODELS_DIR / "interval_calibration.json").write_text(json.dumps(calib, indent=2))
calib["q"]

# ## Summary
# | | 80% range: real coverage | average width |
# |---|---|---|
# | NGBoost as-is | 64.8% ✗ | 110 kWh |
# | **NGBoost + conformal** | **80.0% ✓** | 174 kWh |
#
# The calibration constants are saved in `models/interval_calibration.json`, and the final check on the **locked test set** follows in Notebook 06.
