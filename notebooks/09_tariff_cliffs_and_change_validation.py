# %% [markdown]
# # 09 · The Real Problem: Tariff Cliffs, Bill History, and Predicting the Effect of Changes
#
# Notebooks 01–08 built and evaluated a model that estimates monthly kWh **from a household survey**. Its error (MAE ≈ 50 kWh, R² ≈ 0.38) is typical for survey-based models, but it raises a fair question: **what practical problem does it solve?**
#
# This notebook answers that question with evidence:
# 1. **Tariff cliffs.** The Sri Lankan domestic tariff has two cliffs where one extra unit sharply raises the bill. How many households live near them?
# 2. **Bill history.** If a household *has* past bills, how good is simply repeating the last bill ("persistence")? Does the model add anything?
# 3. **The decisive test: changes.** For households that really **added or removed an air conditioner** during 2024, which predicts the new bill better: the old bill, or the old bill **plus the change the model predicts**?
#
# **Why point 3 matters.** Persistence assumes nothing changes. People make decisions such as buying an AC, and only a model of *what drives consumption* can estimate what those decisions do to the bill.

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

from src.config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, RAW_DIR, INTERIM_FILE, TARGET, GROUP, FEATURES, CATEGORICAL_FEATURES
from src.modeling import load_dataset, split, regression_metrics
from src.tariff import monthly_bill

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 170, "display.max_columns", 30)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"09_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

ebm = joblib.load(MODELS_DIR / "ebm.joblib")
data = load_dataset()
train, test = split(data)

# %% [markdown]
# ## 1. Tariff cliffs
# The PUCSL domestic tariff (effective 11 May 2026) uses **different price schedules depending on total monthly use**. Crossing 60 kWh or 180 kWh moves *every* unit onto a more expensive schedule.

# %%
units = np.arange(0, 251)
bills = np.array([monthly_bill(u)["total_lkr"] for u in units])
fig, ax = plt.subplots(1, 2, figsize=(16, 5))
ax[0].plot(units, bills, lw=2)
for c, txt in [(60, "61st unit: bill doubles\n(Rs 630 → Rs 1,260)"), (180, "181st unit: +Rs 2,030")]:
    ax[0].axvline(c, color="r", ls=":"); ax[0].annotate(txt, (c, monthly_bill(c + 1)["total_lkr"]), xytext=(c + 8, monthly_bill(c + 1)["total_lkr"] + 900), fontsize=9, arrowprops=dict(arrowstyle="->"))
ax[0].set_xlabel("monthly use (kWh)"); ax[0].set_ylabel("bill (Rs)"); ax[0].set_title("Sri Lankan domestic tariff: two cliffs")
sns.histplot(data[TARGET].clip(upper=400), bins=80, ax=ax[1])
for lo, hi in [(45, 75), (165, 195)]: ax[1].axvspan(lo, hi, color="r", alpha=.15)
ax[1].set_xlabel("monthly use (kWh)"); ax[1].set_title("Household-months, with ±15 kWh 'cliff zones' shaded")
savefig("tariff_cliffs")

near = ((data[TARGET].between(45, 75)) | (data[TARGET].between(165, 195))).mean()
cross = data.groupby(GROUP)[TARGET].agg(lambda s: ((s.min() <= 60) & (s.max() > 60)) | ((s.min() <= 180) & (s.max() > 180)))
cost = np.mean([monthly_bill(u + 10)["total_lkr"] - monthly_bill(u)["total_lkr"] for u in data[TARGET] if 50 <= u <= 60 or 170 <= u <= 180])
print(f"household-months within 15 kWh of a cliff: {near:.1%}")
print(f"households that cross a cliff in at least one month of 2024: {cross.mean():.1%}")
print(f"average extra cost of +10 kWh for homes just below a cliff: Rs {cost:,.0f}")

# %% [markdown]
# **Observation: the problem is real and large.**
# * **24%** of all household-months are within 15 kWh of a cliff.
# * **41% of households crossed a cliff in at least one month of 2024.** Their bill jumped between schedules from month to month.
# * For a home just below a cliff, using 10 kWh more costs on average **Rs 1,194** extra. At a cliff, the next unit is far more expensive than its energy cost suggests.
#
# So the useful question for a Sri Lankan household is not just *"what is my exact bill?"*, but **"how close am I to a cliff, and what would push me over it, or keep me under it?"**


# %% [markdown]
# ## 2. When bill history is available: persistence vs the model
# We add each household's **earlier bills** (from the full billing record back to Oct 2022) and compare on the **locked test households**:
# * **persistence:** next month = last month's bill
# * **average of the last 3 bills**
# * **seasonal naive:** same month last year
# * **survey-only EBM** (the model from NB05–NB06)
# * **anchored model:** last bill + the *seasonal change* the EBM predicts between last month and this month

# %%
full = pd.read_csv(INTERIM_FILE).sort_values([GROUP, "billing_month"])
g = full.groupby(GROUP)[TARGET]
full["lag1"] = g.shift(1); full["lag12"] = g.shift(12)
full["mean_prev3"] = g.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
te = test.merge(full[[GROUP, "billing_month", "lag1", "lag12", "mean_prev3"]], on=[GROUP, "billing_month"], how="left")
y = te[TARGET].to_numpy()
fallback = train[TARGET].mean()
lag1 = te.lag1.fillna(te.mean_prev3).fillna(fallback).to_numpy()
survey = ebm.predict(te[FEATURES])
prev_month = te[FEATURES].assign(month=((te.month - 2) % 12) + 1)
anchored = np.clip(lag1 + (survey - ebm.predict(prev_month)), 0, None)
cands = {"Persistence (last bill)": lag1, "Average of last 3 bills": te.mean_prev3.fillna(fallback).to_numpy(),
         "Same month last year": te.lag12.fillna(te.mean_prev3).fillna(fallback).to_numpy(),
         "Survey-only EBM": survey, "Anchored: last bill + EBM seasonal change": anchored}
rows_of = te.groupby(GROUP).indices; ids = list(rows_of); rng = np.random.default_rng(0)
boot = [np.concatenate([rows_of[h] for h in rng.choice(ids, len(ids))]) for _ in range(500)]
hist = []
for k, p in cands.items():
    m = regression_metrics(y, p); maes = [np.mean(np.abs(y[i] - p[i])) for i in boot]
    hist.append({"method": k, "MAE": m["MAE"], "MAE 95% CI": f"{np.percentile(maes, 2.5):.1f} – {np.percentile(maes, 97.5):.1f}",
                 "MedAE": m["MedAE"], "R²": m["R2"], "WAPE %": m["WAPE_%"], "tariff block acc %": m["TariffBandAcc_%"]})
hist = pd.DataFrame(hist).set_index("method"); hist.round(2)

# %% [markdown]
# **Observation: with bill history, the simplest method wins.**
# * **Repeating last month's bill** gives MAE **18 kWh** [16.5, 19.7], R² 0.88, and the right tariff block **72%** of the time.
# * Adding the model's seasonal adjustment does **not** improve it (18.4). Seasonality is small (NB07), and a home's own last bill already contains its stable "household effect", which NB06 showed is 90% of the survey model's error.
# * The survey-only model (MAE 50) is only the right tool when **there is no history**: a new home, a new tenant or a new connection.
#
# **Decision:** when a user knows their recent bills, the app bases the estimate on those bills, not on the survey model. Using a model where a simple rule is better would be bad engineering.


# %% [markdown]
# ## 3. The decisive test: do predicted changes match real changes?
# Survey **wave 2** (Oct–Nov 2024) re-recorded every household's air conditioners. Comparing it with wave 1 (mostly Dec 2023 – Mar 2024) shows which homes **added** or **removed** ACs during 2024.
#
# **Design (a natural experiment):**
# * We keep households surveyed in wave 1 **by the end of March 2024**, so their *pre* bills (Jan–Mar 2024) reflect the wave-1 situation.
# * **Observed change** = mean bill Aug–Oct 2024 − mean bill Jan–Mar 2024.
# * Season and tariff changes affect everyone, so we compare against **control households** with no AC change: the **difference-in-differences**.
# * **Model-predicted change** = EBM(wave-2 AC setup, Aug–Oct) − EBM(wave-1 setup, Jan–Mar), with all other answers unchanged.
# * **Persistence predicts no change at all** (beyond what the control group shows).

# %%
w1ac = pd.read_csv(RAW_DIR / "survey_data/wave_1/w1_ac_roster.csv")
w2ac = pd.read_csv(RAW_DIR / "survey_data/wave_2/w2_ac_roster.csv")
w2ac["hours"] = w2ac.filter(like="daytime").iloc[:, 0].fillna(0) + w2ac.filter(like="night").iloc[:, 0].fillna(0)
w2hh = pd.read_csv(RAW_DIR / "survey_data/wave_2/w2_household_information.csv")[GROUP]
dates = pd.read_csv(RAW_DIR / "survey_data/survey_dates.csv", index_col=0)
dates["w1"] = pd.to_datetime(dates.wave1, format="%m/%d/%Y", errors="coerce")
early = set(dates.loc[dates.w1 <= "2024-03-31", GROUP])
print("wave-2 AC hours per week: ", w2ac.hours.describe().round(1).to_dict())

hh = data.drop_duplicates(GROUP).set_index(GROUP)[FEATURES]
ac = pd.DataFrame(index=w2hh)
ac["n_acs_w1"] = w1ac.groupby(GROUP).size().reindex(ac.index).fillna(0)
ac["n_acs_w2"] = w2ac.groupby(GROUP).size().reindex(ac.index).fillna(0)
ac["ac_hours_w2"] = w2ac.groupby(GROUP).hours.sum().reindex(ac.index).fillna(0)
ac = ac[ac.index.isin(early) & ac.index.isin(hh.index)]
ac["group"] = np.select([ac.n_acs_w2 > ac.n_acs_w1, ac.n_acs_w2 < ac.n_acs_w1], ["added AC", "removed AC"], "no AC change")

bills = data.assign(m=data.billing_month.str[-2:].astype(int))
pre = bills[bills.m.isin([1, 2, 3])].groupby(GROUP)[TARGET].mean()
post = bills[bills.m.isin([8, 9, 10])].groupby(GROUP)[TARGET].mean()
ac["pre"], ac["post"] = pre.reindex(ac.index), post.reindex(ac.index)
ac = ac.dropna(subset=["pre", "post"])
ac["observed_change"] = ac.post - ac.pre

def avg_pred(X, months):
    return np.mean([ebm.predict(X.assign(month=m)) for m in months], axis=0)
X1 = hh.loc[ac.index]
X2 = X1.assign(n_acs=ac.n_acs_w2.values, ac_hours_week=np.where(ac.n_acs_w2 > 0, ac.ac_hours_w2.values, 0))
ac["model_change"] = avg_pred(X2, [8, 9, 10]) - avg_pred(X1, [1, 2, 3])
ac.groupby("group").agg(households=("pre", "size"), pre_kWh=("pre", "mean"), post_kWh=("post", "mean"),
                        observed_change=("observed_change", "mean"), model_predicted_change=("model_change", "mean")).round(1)

# %% [markdown]
# ### Difference-in-differences: is the AC effect real, and does the model's size match?

# %%
ctrl = ac[ac.group == "no AC change"]
did = []
for grp in ["added AC", "removed AC"]:
    d = ac[ac.group == grp]
    obs = d.observed_change.mean() - ctrl.observed_change.mean()
    mod = d.model_change.mean() - ctrl.model_change.mean()
    u, p = stats.mannwhitneyu(d.observed_change, ctrl.observed_change)
    bs = [np.mean(rng.choice(d.observed_change, len(d))) - np.mean(rng.choice(ctrl.observed_change, len(ctrl))) for _ in range(2000)]
    did.append({"group": grp, "households": len(d), "observed DiD (kWh)": obs, "95% CI": f"{np.percentile(bs, 2.5):.1f} – {np.percentile(bs, 97.5):.1f}",
                "Mann–Whitney p": p, "model-predicted DiD (kWh)": mod, "persistence predicts": 0.0})
did = pd.DataFrame(did).set_index("group"); did.round(3)

# %% [markdown]
# **Observation (difference-in-differences).**
# * **Adding an AC really raises bills:** **+34 kWh/month** compared with similar homes that made no AC change (95% CI 11 to 64; Mann–Whitney p < 0.001). This is direct, real-world evidence of the AC effect, which persistence cannot see at all (it predicts 0).
# * The model predicted **+70 kWh**, so it gets the **direction right but overstates the size about 2×**.
# * **Removing an AC** changed bills by only +9 kWh (CI −12 to +30, not a clear drop), while the model predicted −38. A plausible reason: removed ACs were often old or rarely used, so the wave-1 hours we assumed they stopped using were never really there.


# %% [markdown]
# ### Household-level test: predicting the post-change bill
# For every household that changed its ACs, we predict its **Aug–Oct bill** in three ways:
# * **persistence:** the Jan–Mar bill, shifted by the control group's average seasonal change (a *fair* persistence that also knows the season)
# * **persistence + model change:** the same, plus the model's predicted change for the household's *own* AC change
# * **survey-only:** the model's direct estimate of the Aug–Oct bill using the wave-2 AC setup

# %%
season_shift = ctrl.observed_change.mean()
ch = ac[ac.group != "no AC change"].copy()
ch["pred_persist"] = ch.pre + season_shift
ch["pred_anchored"] = ch.pre + season_shift + (ch.model_change - ctrl.model_change.mean())
ch["pred_survey"] = avg_pred(X2.loc[ch.index], [8, 9, 10])
res = []
for grp, d in [("added AC", ch[ch.group == "added AC"]), ("removed AC", ch[ch.group == "removed AC"]), ("all changers", ch)]:
    e_p, e_a, e_s = np.abs(d.post - d.pred_persist), np.abs(d.post - d.pred_anchored), np.abs(d.post - d.pred_survey)
    w, p = stats.wilcoxon(e_p, e_a)
    res.append({"group": grp, "households": len(d), "MAE persistence": e_p.mean(), "MAE persistence + model change": e_a.mean(),
                "MAE survey-only": e_s.mean(), "anchored better for % of homes": 100 * np.mean(e_a < e_p), "Wilcoxon p (persist vs anchored)": p})
res = pd.DataFrame(res).set_index("group"); res.round(3)

# %% [markdown]
# **Observation (per household).**
# * For the 184 households that changed ACs, adding the model's *raw* predicted change to their old bill is **worse** than plain persistence (MAE 86 vs 58 kWh; better for only 33% of homes).
# * The raw model effect is too big to be used as a "what happens if I change X" number.


# %%
fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
order = ["removed AC", "no AC change", "added AC"]
sns.boxplot(data=ac, x="group", y="observed_change", order=order, showfliers=False, ax=ax[0], color="tab:cyan")
ax[0].scatter(range(3), [ac[ac.group == g].model_change.mean() for g in order], color="red", marker="D", s=80, zorder=5, label="model-predicted mean change")
ax[0].axhline(0, color="k", lw=.7); ax[0].set_ylabel("bill change, Aug–Oct vs Jan–Mar (kWh)"); ax[0].legend(); ax[0].set_title("Real bill change vs model prediction")
ax[1].scatter(ch.model_change - ctrl.model_change.mean(), ch.observed_change - season_shift, c=np.where(ch.group == "added AC", "tab:red", "tab:blue"), alpha=.6)
lim = [-250, 250]; ax[1].plot(lim, lim, "k--", label="perfect"); ax[1].set_xlim(lim); ax[1].set_ylim(-400, 400)
r, pr = stats.spearmanr(ch.model_change, ch.observed_change)
ax[1].set_xlabel("model-predicted change (kWh, season-adjusted)"); ax[1].set_ylabel("observed change (kWh, season-adjusted)")
ax[1].set_title(f"Per household (red = added, blue = removed); Spearman ρ = {r:.2f}, p = {pr:.1e}"); ax[1].legend()
savefig("change_validation")

# %% [markdown]
# **Why the model overstates the effect: correlation vs causation.**
# * EBM learned from **differences between homes** (cross-sectional data). Homes with ACs are also richer and larger, have more appliances and use them more.
# * Even with those features in the model, part of the "AC-owner lifestyle" ends up in the AC terms.
# * The *causal* effect of adding an AC to the **same** home is smaller.
#
# This is a well-known limitation of observational models, and this natural experiment lets us **measure** it instead of ignoring it.
#
# **Decision: calibrate what-if effects with the real-world evidence.** The ratio of observed to predicted change for AC adders gives a **calibration factor**. We estimate it with a bootstrap below.

# %%
ad = ac[ac.group == "added AC"]
ratio = lambda a, c: (a.observed_change.mean() - c.observed_change.mean()) / (a.model_change.mean() - c.model_change.mean())
bs_ratio = [ratio(ad.sample(len(ad), replace=True, random_state=i), ctrl.sample(len(ctrl), replace=True, random_state=10_000 + i)) for i in range(2000)]
factor = ratio(ad, ctrl)
print(f"what-if calibration factor = observed / predicted change = {factor:.2f}  (95% CI {np.percentile(bs_ratio, 2.5):.2f} – {np.percentile(bs_ratio, 97.5):.2f})")
cal = {"what_if_factor": float(factor), "ci": [float(np.percentile(bs_ratio, 2.5)), float(np.percentile(bs_ratio, 97.5))],
       "observed_ac_added_did_kwh": float(did.loc["added AC", "observed DiD (kWh)"]),
       "observed_ac_added_ci": did.loc["added AC", "95% CI"], "n_households": int(len(ad)),
       "source": "notebook 09 natural experiment: households that added an AC between survey waves 1 and 2"}
(MODELS_DIR / "what_if_calibration.json").write_text(json.dumps(cal, indent=2))
cal


# %%
summary = {"near_cliff_share": float(near), "households_crossing_cliff": float(cross.mean()),
           "history_baselines": hist.round(3).reset_index().to_dict(orient="records"),
           "did": did.round(3).reset_index().to_dict(orient="records"),
           "changers": res.round(3).reset_index().to_dict(orient="records"),
           "spearman_change": [float(r), float(pr)]}
(REPORTS_DIR / "nb09_summary.json").write_text(json.dumps(summary, indent=2, default=str))

# ## Conclusions: what problem the project really solves, and how the app uses each part
# | User situation | Best evidence-based method | Accuracy / evidence |
# |---|---|---|
# | Knows recent bills, nothing changes | **persistence** (last bill), with a cliff warning | MAE 18 kWh, right block 72% |
# | No bill history (new home or tenant) | **survey model (EBM)** + calibrated 80% range + risk of > 180 kWh | MAE 50 kWh (30% better than guessing), AUC 0.87 |
# | "What if I add an AC / use it less?" | EBM change **× calibration factor** from the natural experiment, shown with the real observed range | real AC adders: +34 kWh [11, 64] |
# | "Why is my bill what it is?" | **exact EBM explanation** | additive to 10⁻¹³ kWh; agrees with SHAP (ρ = 0.93) |
#
# **Honest summary:**
# * The survey model alone is not a precise bill predictor, and NB09 shows nothing could be, when bill history exists.
# * Its value is in what history **cannot** give:
#   * an estimate when there is no history
#   * a ranking of cliff risk
#   * an explanation of the drivers
#   * evidence-calibrated estimates of what changes would do
# * Testing the model against **real behavioural changes** exposed a 2× correlation-vs-causation bias. Reporting and correcting it is part of building a trustworthy tool.
#
# **Limitations:**
# * The calibration factor rests on 95 households, and the exact month of each AC change is unknown, which dilutes the observed effect.
# * AC removal is not captured well.
# * A stronger causal design (e.g. smart-meter data before and after an appliance purchase) is future work.
