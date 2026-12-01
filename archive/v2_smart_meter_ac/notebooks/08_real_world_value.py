# %% [markdown]
# # 08 · Real-World Value: From "Has an AC" to kWh, Rupees and Peak Demand
#
# Detecting an AC is the first step. A utility, a regulator or a household needs **numbers they can act on**:
# 1. **How much electricity does each home's AC use?** We estimate it from the meter and **validate** the estimate against the AC hours owners reported in the survey.
# 2. **What does the AC cost the household?** We convert it to rupees with the PUCSL domestic tariff (May 2026) and check how many homes the AC pushes over the **180 kWh tariff cliff**.
# 3. **How much of the evening peak is AC?** PUCSL's time-of-use peak is 18:30–22:30.
# 4. **How many smart-meter homes run an AC?** We apply the detector to the **1,478 meters with no survey**. Its probabilities are well calibrated (NB05/06), so summing them gives a population estimate.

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

from src.config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, GROUP
from src.build_dataset import DATASET_FILE
from src.features import MODEL_FEATURES
from src.data import load_readings, load_labels
from src.tariff import monthly_bill

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 180, "display.max_columns", 30)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"08_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

D = pd.read_csv(DATASET_FILE).set_index(GROUP)
ebm = joblib.load(MODELS_DIR / "ebm.joblib"); meta = json.loads((MODELS_DIR / "metadata.json").read_text())
D["p_ac"] = ebm.predict_proba(D[MODEL_FEATURES])[:, 1]
D["flagged"] = D.p_ac >= meta["thresholds"]["ebm"]["balanced"]
print(D.split.value_counts().to_dict())

# %% [markdown]
# ## 1. Estimating each home's AC energy from its meter
# **Method (simple and transparent):**
# * An AC shows up as a **run**: at least 1 hour of continuous load above 0.8 kW, in the evening or at night (18:00–06:00).
# * The **AC part** of each such interval is the load *above the home's own night baseline* (the fridge and standby load, i.e. its 10th percentile at night).
# * Summed over the runs and divided by the number of days, this gives estimated **AC kWh per day**, and ×30 per month.
#
# This is a rough **disaggregation**. It may include other long evening loads (e.g. an electric water heater), so we validate it.

# %%
R = load_readings(("household_ID", "ts", "kw"))
R = R[(R.kw <= 15) & R.kw.notna()].sort_values([GROUP, "ts"])
R["day"] = R.ts.dt.floor("D"); R = R[R.groupby([GROUP, "day"], observed=True).kw.transform("size") >= 90]
h = R.ts.dt.hour; R["night"] = (h >= 18) | (h < 6)
n = R[R.night].copy()
step = n.ts.diff().dt.total_seconds().eq(900) & n[GROUP].eq(n[GROUP].shift())
on = n.kw > 0.8
run_id = (on & ~(on.shift(fill_value=False) & step)).cumsum().where(on)
run_len = n.assign(run=run_id).groupby([GROUP, "run"], observed=True).kw.transform("size") * 0.25
n["in_ac_run"] = on & (run_len >= 1.0)
base = n.groupby(GROUP, observed=True).kw.transform(lambda s: s.quantile(.10))
n["ac_kwh"] = np.where(n.in_ac_run, (n.kw - base).clip(lower=0) * 0.25, 0)
days = R.groupby(GROUP, observed=True).day.nunique()
E = pd.DataFrame({"ac_kwh_day": n.groupby(GROUP, observed=True).ac_kwh.sum() / days,
                  "ac_hours_week_est": n.groupby(GROUP, observed=True).in_ac_run.sum() * 0.25 / days * 7,
                  "total_kwh_day": R.groupby(GROUP, observed=True).kw.sum() * 0.25 / days})
peak = R[((h > 18) | ((h == 18) & (R.ts.dt.minute >= 30))) & (h < 22) | ((h == 22) & (R.ts.dt.minute < 30))]
E["peak_kw"] = peak.groupby(GROUP, observed=True).kw.mean()
E["peak_ac_kw"] = n[n.ts.dt.hour.isin([18, 19, 20, 21, 22])].groupby(GROUP, observed=True).ac_kwh.sum() / 0.25 / (days * 16)
D = D.join(E)
L = load_labels().set_index(GROUP); D = D.join(L[["ac_hours_week_w1"]])
del R, n, peak
D[["ac_kwh_day", "ac_hours_week_est", "total_kwh_day"]].describe().round(3)

# %% [markdown]
# ### Validation: does the meter-based estimate match what owners reported?
# The survey asked every AC owner how many hours the AC ran in the previous week. If our estimate captures real AC use, it should **rise with the reported hours** (Spearman ρ). Homes **without** an AC should show close to zero estimated AC energy.

# %%
lab = D[D.labelled]
own = lab[lab.has_ac == 1]
rho, p = stats.spearmanr(own.ac_hours_week_w1, own.ac_hours_week_est)
print(f"AC owners: estimated vs reported AC hours/week  Spearman ρ = {rho:.3f} (p = {p:.1e}, n = {len(own)})")
print(lab.groupby("has_ac")[["ac_kwh_day", "ac_hours_week_est"]].median().round(3).rename(index={0: "no AC (survey)", 1: "AC owner (survey)"}))
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
bins = pd.cut(own.ac_hours_week_w1, [-1, 0, 14, 35, 70, 200], labels=["0", "1–14", "15–35", "36–70", "> 70"])
sns.boxplot(x=bins, y=own.ac_kwh_day * 30, showfliers=False, ax=ax[0], color="tab:cyan")
ax[0].set_xlabel("AC hours per week reported in the survey"); ax[0].set_ylabel("estimated AC kWh per month (meter)"); ax[0].set_title("Meter estimate vs survey report (AC owners)")
sns.histplot(data=lab.assign(group=np.where(lab.has_ac == 1, "AC owner", "no AC")), x=lab.ac_kwh_day.clip(upper=8) * 30, hue="group", bins=40, stat="density", common_norm=False, ax=ax[1])
ax[1].set_xlabel("estimated AC kWh per month"); ax[1].set_title("Estimated AC energy by survey AC status")
savefig("ac_energy_validation")

# %% [markdown]
# **Observation (validation).**
# * For AC owners, the meter-based AC estimate **rises with the AC hours they reported** (Spearman ρ = 0.46, p = 6×10⁻¹⁴). The boxes climb steadily from "0 hours" to "> 70 hours".
# * Homes **without** an AC have an estimated AC energy of **0** (median).
# * The correlation is moderate, not perfect: the survey asks about a *single* week from memory, while the meter covers months.
#
# **Decision:** the estimate is good enough to size the AC's energy and cost **approximately**. The app presents it as an estimate with this caveat.


# %% [markdown]
# ## 2. What does the AC cost? Bills with and without the AC
# For each home the detector flags, we compare its typical monthly bill with the bill it would have **without** the estimated AC energy, using the PUCSL domestic tariff effective 11 May 2026.

# %%
F = D[D.flagged].copy()
F["kwh_month"] = F.total_kwh_day * 30
F["ac_kwh_month"] = (F.ac_kwh_day * 30).clip(upper=F.kwh_month)
F["bill"] = F.kwh_month.map(lambda u: monthly_bill(u)["total_lkr"])
F["bill_without_ac"] = (F.kwh_month - F.ac_kwh_month).map(lambda u: monthly_bill(u)["total_lkr"])
F["ac_cost_lkr"] = F.bill - F.bill_without_ac
F["ac_share_of_bill"] = F.ac_cost_lkr / F.bill.clip(lower=1)
F["crosses_180_due_to_ac"] = (F.kwh_month > 180) & (F.kwh_month - F.ac_kwh_month <= 180)
summ = pd.Series({"flagged homes": len(F), "median monthly use (kWh)": F.kwh_month.median(), "median AC use (kWh/month)": F.ac_kwh_month.median(),
                  "median bill (Rs)": F.bill.median(), "median AC cost (Rs/month)": F.ac_cost_lkr.median(),
                  "median AC share of bill": F.ac_share_of_bill.median(), "homes pushed over the 180 kWh cliff by the AC": int(F.crosses_180_due_to_ac.sum()),
                  "share of flagged homes pushed over 180 kWh": F.crosses_180_due_to_ac.mean()})
summ.to_frame("value").round(3)

# %% [markdown]
# **Observation (all 607 homes the detector flags, across all meters).**
# * A flagged home typically uses **≈ 282 kWh/month**, of which **≈ 64 kWh (23%) is AC**.
# * Because of the tariff blocks, those AC units are the **most expensive ones**: above 180 kWh every unit costs Rs 100 plus a Rs 2,500 fixed charge. So the AC accounts for **≈ 35% of the bill, a median of Rs 6,300 per month**.
# * **93 homes (15% of flagged homes) are pushed over the 180 kWh cliff by the AC alone.** Without the AC they would stay on the cheaper schedule.
#
# **Why this matters:** for these households a modest change (a higher thermostat setting, an inverter AC, fewer hours) can drop them below the cliff and save far more than the energy itself would suggest.


# %%
fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
sns.histplot(F.ac_cost_lkr.clip(upper=F.ac_cost_lkr.quantile(.97)), bins=40, ax=ax[0]); ax[0].set_xlabel("estimated AC cost (Rs / month)"); ax[0].set_title("What the AC costs flagged homes")
ax[1].scatter(F.kwh_month - F.ac_kwh_month, F.kwh_month, c=np.where(F.crosses_180_due_to_ac, "tab:red", "tab:blue"), s=12, alpha=.6)
ax[1].axvline(180, color="k", ls=":"); ax[1].axhline(180, color="k", ls=":"); ax[1].set_xlim(0, 600); ax[1].set_ylim(0, 800)
ax[1].set_xlabel("kWh/month without AC"); ax[1].set_ylabel("kWh/month with AC"); ax[1].set_title("Red: homes the AC pushes over the 180 kWh cliff")
savefig("bill_impact")

# %% [markdown]
# **Observation.** AC costs are spread widely, from a few hundred to over Rs 15,000 a month. The red points (homes the AC pushes over the cliff) sit just above the 180 kWh line: these are the households for which AC advice is worth the most.


# %% [markdown]
# ## 3. How much of the evening peak is AC?
# PUCSL's domestic time-of-use peak is **18:30–22:30**. We compare the peak-hour demand of flagged homes with the estimated AC part of it.

# %%
allm = D.dropna(subset=["peak_kw"])
tot_peak = allm.peak_kw.sum(); fl = allm[allm.flagged]
print(f"meters with data: {len(allm)} | flagged as AC users: {len(fl)} ({len(fl) / len(allm):.1%})")
print(f"flagged homes' share of all meters' 18:30–22:30 demand: {fl.peak_kw.sum() / tot_peak:.1%}")
print(f"estimated AC part of the total peak demand: {fl.peak_ac_kw.sum() / tot_peak:.1%}")
print(f"average peak demand: flagged homes {fl.peak_kw.mean():.2f} kW vs others {allm[~allm.flagged].peak_kw.mean():.2f} kW")

# %% [markdown]
# **Observation (peak demand).**
# * The **21% of meters flagged as AC users draw 58% of all peak-hour (18:30–22:30) demand**: on average **0.90 kW** each, against 0.17 kW for the other homes.
# * The estimated **AC part alone is ≈ 31% of peak demand** in this smart-meter population.
#
# **Meaning for the utility:** a small, identifiable group of homes drives most of the evening peak. Targeting time-of-use tariffs, demand response or inverter-AC upgrades at the flagged homes reaches most of the controllable peak, **without surveying anyone**.
#
# *Caveat:* smart-meter homes are richer and more often solar homes than average (NB01), so these shares describe the smart-meter population, not all of Sri Lanka.


# %% [markdown]
# ## 4. How many smart-meter homes run an AC? (the 1,478 meters without a survey)
# Because EBM's probabilities are calibrated, the **sum of probabilities** is an unbiased estimate of the number of AC homes. We first check this on the **test homes**, where the truth is known, then apply it to the unsurveyed meters. The interval comes from a Poisson-binomial bootstrap.

# %%
te = D[D.split == "test"]
print(f"test homes: predicted AC homes (Σp) = {te.p_ac.sum():.1f} vs actual {int(te.has_ac.sum())}  (flag count at threshold: {int(te.flagged.sum())})")
un = D[D.split == "unlabelled"]
sims = np.random.default_rng(0).binomial(1, un.p_ac.values[None, :], size=(5000, len(un))).sum(1)
print(f"unsurveyed meters: {len(un)} | estimated AC homes Σp = {un.p_ac.sum():.0f} ({un.p_ac.mean():.1%}), 95% interval {np.percentile(sims, 2.5):.0f}–{np.percentile(sims, 97.5):.0f}")
print(f"surveyed meters (truth): {D[D.labelled].has_ac.mean():.1%} own an AC")
fig, ax = plt.subplots(figsize=(9, 4.5))
sns.histplot(data=D[D.split != "train"], x="p_ac", hue="split", bins=30, stat="density", common_norm=False, ax=ax)
ax.set_xlabel("predicted probability of running an AC"); ax.set_title("Detector output: test homes vs unsurveyed meters")
savefig("unlabelled_predictions")

# %% [markdown]
# **Observation.**
# * **Check on known homes:** for the 282 test homes, the sum of probabilities predicts **47.6** AC homes against the true **46**. Calibration makes population counting reliable.
# * **Unsurveyed meters:** an estimated **390 AC homes (26%; 95% interval 368–413)**, which is higher than the 17% among surveyed homes.



# %% [markdown]
# ### Are the unsurveyed meters a different population?
# The estimate for unsurveyed meters (26%) is higher than the AC rate among surveyed homes (17%). Before trusting it, we compare the two groups on signals the model does **not** use (solar export, total use) and with a **Kolmogorov–Smirnov test** on key features.

# %%
from scipy.stats import ks_2samp
cmp = D.assign(group=np.where(D.labelled, "surveyed", "unsurveyed")).groupby("group")[["exports_solar", "total_kwh_day", "mean_kw", "nights_with_1h_run_share", "n_days"]].agg(["mean", "median"]).round(3)
print(cmp.T)
for c in ["mean_kw", "nights_with_1h_run_share", "evening_share_gt1kw"]:
    print(f"KS test {c:<26}: p = {ks_2samp(D.loc[D.labelled, c].dropna(), D.loc[~D.labelled, c].dropna()).pvalue:.2e}")

# %%
D[["p_ac", "flagged", "ac_kwh_day", "ac_hours_week_est", "total_kwh_day", "peak_kw", "peak_ac_kw"]].round(4).to_csv(REPORTS_DIR / "household_ac_estimates.csv")

# **Observation.**
# * The unsurveyed meters **really are different**: they use more on average (7.5 vs 4.3 kWh/day; the medians are close, so the difference comes from a heavier tail of big users) and show **twice** the share of nights with long runs (KS tests p ≈ 10⁻¹¹).
# * So the higher estimate mostly reflects **genuinely more AC-like behaviour**.
# * *Caveat:* the heaviest unsurveyed meters may include very large homes or small home businesses, which the model saw little of in training. Their predictions are less certain.
#
# ## Summary of Notebook 08: what the detector is worth
# | Question | Answer |
# |---|---|
# | Can we estimate AC energy from the meter? | yes, approximately: rises with reported AC hours (ρ = 0.46), and is 0 for non-AC homes |
# | What does the AC cost a flagged home? | median **≈ 64 kWh and ≈ Rs 6,300 per month (≈ 35% of the bill)** |
# | Tariff-cliff effect | the AC pushes **15%** of flagged homes over the 180 kWh cliff |
# | Peak impact | flagged homes (21%) draw **58%** of 18:30–22:30 demand; AC itself is **≈ 31%** |
# | Population estimate | calibrated: 47.6 predicted vs 46 actual on test homes; ≈ **26%** of unsurveyed meters run ACs (with a distribution-shift caveat) |
#
# **From data to decisions:**
# * **Utility / PUCSL:** find the homes behind the evening peak and target time-of-use or demand-response offers, without costly surveys.
# * **Household:** see what the AC really costs, and whether it is pushing the home over a tariff cliff.
#
# **Next:** the deployed application (Streamlit + FastAPI) with a project dashboard.
