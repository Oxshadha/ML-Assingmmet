# %% [markdown]
# # 01 · Data Understanding: Smart-Meter Readings and the "Has an AC" Label
#
# ## The problem
# Sri Lanka's electricity demand peaks in the **evening and at night**, and **air conditioners** are one of the fastest-growing loads behind that peak. Utilities (LECO, CEB) and the regulator (PUCSL) want to know **which homes run ACs** in order to:
# * plan transformer and network capacity,
# * target time-of-use tariffs and demand-response programmes,
# * offer efficiency schemes (e.g. inverter-AC upgrades).
#
# Today the only way to find out is a **household survey**, which is expensive and slow (LIRNEasia surveyed ~4,000 homes for RECON-SL). LECO is installing **smart meters** that record usage every 15 minutes.
#
# **Goal of the project:** detect whether a home uses an AC *from its smart-meter data alone*, explain *why* the model thinks so, and estimate how much of the home's bill the AC accounts for.
#
# ## What this notebook does
# 1. What readings we have: size, period, households
# 2. How complete the data is (missing readings, gaps)
# 3. Whether the values make sense (kW, power factor, solar export, meter registers)
# 4. **The label:** how to define "has an AC" from the survey, and whether it can be trusted
# 5. Whether smart-meter homes are representative of all surveyed homes
#
# Each section ends with an **Observation** and a **Decision**.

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

from src.config import FIGURES_DIR, SMART_15MIN_FILES, GROUP
from src.data import load_readings, load_labels

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 170, "display.max_columns", 30)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"01_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 1. What readings do we have?

# %%
d = load_readings(("household_ID", "ts", "kw", "pf", "kw_export", "voltage", "import_kwh_reg"))
lab = load_labels().set_index(GROUP)
inv = pd.DataFrame({"raw files": [f.name for f in SMART_15MIN_FILES]})
summary = pd.Series({"readings": len(d), "households": d[GROUP].nunique(), "first reading": d.ts.min(), "last reading": d.ts.max(),
                     "households also in the survey": d[GROUP].isin(lab.index).groupby(d[GROUP], observed=True).first().sum()})
print(inv.to_string(index=False)); summary.to_frame("value")

# %% [markdown]
# **Observation.**
# * **45.6 million** readings from **2,938** smart meters, covering **Oct 2023 – Dec 2024**.
# * **1,431** of these homes were also surveyed, so for them we know whether they own an AC. These form our **labelled dataset**.
# * The other ~1,500 meters have no survey. They are exactly the situation the model is built for, *unknown homes*, and the app can demonstrate predictions on them.


# %% [markdown]
# ## 2. How complete is the data?
# A perfect meter gives **96 readings per day** (one every 15 minutes).

# %%
d["day"] = d.ts.dt.floor("D")
per_day = d.groupby([GROUP, "day"], observed=True).size()
per_hh = d.groupby(GROUP, observed=True).agg(first=("ts", "min"), last=("ts", "max"), readings=("ts", "size"))
per_hh["span_days"] = (per_hh["last"] - per_hh["first"]).dt.days + 1
per_hh["days_with_data"] = per_day.groupby(level=0, observed=True).size()
per_hh["completeness_%"] = 100 * per_hh.readings / (per_hh.span_days * 96)
fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
sns.histplot(per_day.clip(upper=100), bins=50, ax=ax[0]); ax[0].set_title("Readings per household-day (96 = complete)")
sns.histplot(per_hh.days_with_data, bins=50, ax=ax[1]); ax[1].set_title("Days with any data, per household")
sns.histplot(per_hh["completeness_%"].clip(upper=100), bins=50, ax=ax[2]); ax[2].set_title("Completeness within each meter's own span (%)")
savefig("completeness")
print(f"complete days (96 readings): {(per_day == 96).mean():.1%} of household-days")
print(f"days with ≥ 90 readings:     {(per_day >= 90).mean():.1%}")
per_hh[["span_days", "days_with_data", "completeness_%"]].describe().round(1)

# %% [markdown]
# **Observation.**
# * When a meter reports on a day, the day is usually **complete**: 81.6% of household-days have all 96 readings, and 90.7% have at least 90. The small spike at ~1 reading per day is broken days.
# * Each meter has data on only **~172 days** (median 177) of its ~350-day span (**≈ 48% completeness**). Whole days and weeks are missing.


# %%
weekly = d.groupby([d.ts.dt.to_period("W").dt.start_time, GROUP], observed=True).size().unstack(fill_value=0)
active = (weekly > 0).sum(axis=1)
fig, ax = plt.subplots(figsize=(15, 4))
ax.plot(active.index, active.values); ax.set_ylabel("households with data"); ax.set_title("How many meters report each week")
savefig("meters_over_time")

# %% [markdown]
# **Observation.** The missing periods are **network-wide**:
# * almost no meter reports from **January to early March 2024**,
# * there are dips in **June** and **August–September**.
#
# These are **data-collection outages**, not individual faulty meters. The hot season (**mid-March to May**) is well covered, which matters because that is when ACs run most.

# %%
# Are the gaps related to AC ownership? If AC homes had systematically more or less data, the model could learn "missingness" instead of "AC".
cmp = per_hh.join((lab.n_acs_w1 > 0).rename("has_ac"), how="inner")
u, p = stats.mannwhitneyu(cmp.loc[cmp.has_ac, "days_with_data"], cmp.loc[~cmp.has_ac, "days_with_data"])
print(f"median days with data: AC homes {cmp.loc[cmp.has_ac, 'days_with_data'].median():.0f} vs others {cmp.loc[~cmp.has_ac, 'days_with_data'].median():.0f}  (Mann–Whitney p = {p:.3f})")

# %% [markdown]
# **Decision.**
# * The gaps come from collection outages that hit all homes, and the amount of data does **not** differ significantly between AC and non-AC homes (median 167 vs 178 days, p = 0.12). Missing data will not bias the model towards either class.
# * Features will be computed **per day and then averaged over the days that exist**, so a home with fewer days is not penalised. We never fill in ("impute") whole missing weeks.
# * We only use days with (nearly) complete readings. The exact threshold (e.g. ≥ 90 of 96 readings) is tested in Notebook 03.



# %% [markdown]
# ## 3. Do the values make sense?
# ### 3a. What does `kw` mean? Checking it against the meter's energy register
# `avgimportkw` should be the **average power over the 15 minutes**. If so, `kw × 0.25 h` must equal the change in the cumulative energy register (`importkwh`) between two consecutive readings.

# %%
s = d[[GROUP, "ts", "kw", "import_kwh_reg"]].sort_values([GROUP, "ts"])
s["dt_h"] = s.groupby(GROUP, observed=True).ts.diff().dt.total_seconds() / 3600
s["reg_diff"] = s.groupby(GROUP, observed=True).import_kwh_reg.diff()
c = s[(s.dt_h == 0.25) & s.kw.notna() & s.reg_diff.between(0, 20)].sample(500_000, random_state=0)
rho = stats.spearmanr(c.kw * 0.25, c.reg_diff)[0]
ratio = (c.reg_diff.sum()) / (c.kw.sum() * 0.25)
print(f"Spearman ρ(kW×0.25h, register change) = {rho:.3f};   total register energy / total kW-based energy = {ratio:.3f}")
fig, ax = plt.subplots(figsize=(6, 5))
ax.hexbin(c.kw * 0.25, c.reg_diff, gridsize=60, bins="log", extent=(0, 1.5, 0, 1.5)); ax.plot([0, 1.5], [0, 1.5], "r--")
ax.set_xlabel("kW × 0.25 h"); ax.set_ylabel("register change (kWh)"); ax.set_title("Is kW the 15-min average power?")
savefig("kw_vs_register")

# %% [markdown]
# **Observation.** kW × 0.25 h matches the meter's own energy register almost perfectly (ρ = 0.992; totals agree within 0.1%). So **`kw` is the true average import power over each 15-minute interval**, and we can trust it as our main signal.

del s, c

# %% [markdown]
# ### 3b. Value ranges

# %%
q = d[["kw", "kw_export", "pf", "voltage"]].describe(percentiles=[.001, .01, .5, .99, .999]).T
q["missing_%"] = 100 * d[["kw", "kw_export", "pf", "voltage"]].isna().mean()
print("negative kW:", int((d.kw < 0).sum()), "| kW > 15:", int((d.kw > 15).sum()), "| pf outside [0,1]:", int(((d.pf < 0) | (d.pf > 1)).sum()))
q.round(3)

# %%
fig, ax = plt.subplots(1, 3, figsize=(18, 4.2))
sns.histplot(d.kw.dropna().sample(2_000_000, random_state=0).clip(upper=5), bins=100, ax=ax[0]); ax[0].set_yscale("log"); ax[0].set_title("15-min average import power (kW), log count")
sns.histplot(d.pf.dropna().sample(2_000_000, random_state=0).clip(0, 1), bins=100, ax=ax[1]); ax[1].set_title("Power factor")
exp_hh = d.groupby(GROUP, observed=True).kw_export.max()
sns.histplot(exp_hh.clip(upper=5), bins=60, ax=ax[2]); ax[2].set_title("Max solar export per household (kW)")
savefig("value_ranges")
print(f"households that ever export (solar): {(exp_hh > 0.05).mean():.1%}")

# %% [markdown]
# **Observation.**
# * **Import power:** never negative. The median is 0.11 kW (a typical idle home: fridge, standby), and the 99th percentile is 2.9 kW. Only 0.07% of readings exceed 15 kW, which is implausible for a single-phase home and likely a meter error.
# * **Power factor:** 5% of values are negative or outside 0–1. A negative power factor usually means the meter sees power flowing *out* (solar export) or a measurement artefact.
# * **Voltage:** missing in 83% of readings, so it is not usable.
# * **Solar:** **12.2%** of homes export to the grid at some point, so they have rooftop solar.
#
# **Why solar matters here.** Panels cover part of the home's *daytime* use, so the meter sees **less daytime import**. Any feature comparing night use to day use could then mistake a solar home for an AC home. NB02 tests this, and NB04 designs features that are robust to it.
#
# **Decisions:**
# * Readings above 15 kW are treated as errors. The exact rule is tested in NB03.
# * Power factor is only used when the home is clearly importing and the value lies in (0, 1].
# * Voltage is dropped.


# %% [markdown]
# ## 4. The label: who has an air conditioner?
# The survey's AC roster lists every AC in the home in **wave 1** (Dec 2023 – Oct 2024) and again in **waves 2 and 3** (Oct 2024 – Jan 2025). The smart-meter data covers **Oct 2023 – Dec 2024**, so wave 1 describes the home during the meter period.
#
# ### 4a. Is AC ownership stable across waves? (label reliability)

# %%
sm = lab[lab.index.isin(per_hh.index)].copy()
sm["ac_w1"] = sm.n_acs_w1 > 0
for w in ["w2", "w3"]:
    sm[f"ac_{w}"] = np.where(sm[f"in_{w}"], sm[f"n_acs_{w}"] > 0, np.nan)
agree = pd.DataFrame({
    "w1 vs w2": [sm.dropna(subset=["ac_w2"]).pipe(lambda x: (x.ac_w1 == x.ac_w2.astype(bool)).mean()), sm.ac_w2.notna().sum()],
    "w1 vs w3": [sm.dropna(subset=["ac_w3"]).pipe(lambda x: (x.ac_w1 == x.ac_w3.astype(bool)).mean()), sm.ac_w3.notna().sum()]},
    index=["agreement", "households"])
print(f"smart-meter households in the survey: {len(sm):,} | AC owners in wave 1: {sm.ac_w1.mean():.1%}")
both = sm.dropna(subset=["ac_w2"])
print(pd.crosstab(both.ac_w1, both.ac_w2.astype(bool), rownames=["AC in wave 1"], colnames=["AC in wave 2"]))
kappa = __import__("sklearn.metrics", fromlist=["cohen_kappa_score"]).cohen_kappa_score(both.ac_w1, both.ac_w2.astype(bool))
print(f"Cohen's κ (w1 vs w2) = {kappa:.3f}")
agree.round(3)

# %% [markdown]
# **Observation.**
# * Of the 1,431 surveyed smart-meter homes, **17.5% own an AC** (wave 1). The classes are imbalanced, so plain accuracy will be misleading, and F1, precision–recall and MCC will matter.
# * AC ownership is **stable**: wave 1 and wave 2 agree for **94.7%** of homes (Cohen's κ = 0.80, "substantial" agreement), and wave 1 vs wave 3 agree for 95%.
# * **64 homes changed status** between waves (29 gained an AC, 35 lost one). For them, the label is uncertain during part of the meter period.
#
# **Decision:** the label is **AC ownership in wave 1**, which falls inside the meter period. Whether to **exclude the 64 homes that changed** (cleaner labels, fewer examples) is tested in NB03.


# %% [markdown]
# ### 4b. Owning an AC vs *using* it
# A meter can only see an AC that is **switched on**. Some owners report 0 hours of use in the survey week. Do those homes look like AC users or like non-owners on the meter?
#
# We compare a simple, physically motivated signal: the **average night-time power (10 pm – 5 am) in the hot months (March–May)**, when ACs are most used.

# %%
hot_night = d[(d.ts.dt.month.isin([3, 4, 5])) & ((d.ts.dt.hour >= 22) | (d.ts.dt.hour < 5))]
hn = hot_night.groupby(GROUP, observed=True).kw.mean().rename("hot_night_kw")
sm = sm.join(hn)
sm["ac_group"] = np.select([~sm.ac_w1, sm.ac_hours_week_w1 == 0, sm.ac_hours_week_w1 > 0],
                           ["no AC", "owns AC, 0 h used", "owns AC, used"], "other")
g = sm.dropna(subset=["hot_night_kw"]).groupby("ac_group").hot_night_kw.agg(["size", "median", "mean"])
print(g.round(3))
groups = [x.hot_night_kw.dropna() for _, x in sm.groupby("ac_group")]
print("Kruskal–Wallis across the three groups: p = %.2e" % stats.kruskal(*groups).pvalue)
for a_, b_ in [("owns AC, 0 h used", "no AC"), ("owns AC, 0 h used", "owns AC, used")]:
    p = stats.mannwhitneyu(sm.loc[sm.ac_group == a_, "hot_night_kw"].dropna(), sm.loc[sm.ac_group == b_, "hot_night_kw"].dropna()).pvalue
    print(f"  Mann–Whitney  {a_}  vs  {b_}: p = {p:.3g}")
fig, ax = plt.subplots(figsize=(9, 4.5))
sns.boxplot(data=sm, x="ac_group", y="hot_night_kw", order=["no AC", "owns AC, 0 h used", "owns AC, used"], showfliers=False, ax=ax, color="tab:cyan")
ax.set_ylabel("mean kW, 10 pm – 5 am, Mar–May"); ax.set_xlabel(""); ax.set_title("Night-time power in hot months by AC status")
savefig("label_usage_check")

# %% [markdown]
# **Observation.**
# * Hot-season night power differs strongly between the groups (Kruskal–Wallis p ≈ 10⁻⁵⁷): non-owners 0.14 kW, owners who used the AC 0.55 kW (≈ 4×).
# * Owners who reported **0 hours** in the survey week sit **in between** (0.25 kW), and differ significantly from *both* groups. So they *do* use their AC, just not in the particular week they were asked about.
#
# **Decision:** keep "**owns an AC**" as the positive class, including the 0-hour owners. Their meters show real AC use over the year, and the survey's one-week hours are too noisy to define the label.


# %% [markdown]
# ## 5. Are smart-meter homes representative?
# Smart meters were installed in only some homes. If those homes differ systematically (e.g. richer), the model may not transfer to other homes. **Chi-square tests** compare the two groups.

# %%
lab["smart_meter"] = lab.index.isin(per_hh.index)
rep = []
for col in ["socio_economic_class", "csc_area"]:
    ct = pd.crosstab(lab[col], lab.smart_meter); chi2, p, _, _ = stats.chi2_contingency(ct)
    rep.append({"feature": col, "chi2": chi2, "p": p, "Cramér's V": np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))})
for col in ["has_solar"]:
    ct = pd.crosstab(lab[col], lab.smart_meter); chi2, p, _, _ = stats.chi2_contingency(ct)
    rep.append({"feature": col, "chi2": chi2, "p": p, "Cramér's V": np.sqrt(chi2 / ct.values.sum())})
lab["ac_w1"] = lab.n_acs_w1 > 0
ct = pd.crosstab(lab.ac_w1, lab.smart_meter); chi2, p, _, _ = stats.chi2_contingency(ct)
rep.append({"feature": "AC owner (wave 1)", "chi2": chi2, "p": p, "Cramér's V": np.sqrt(chi2 / ct.values.sum())})
print(lab.groupby("smart_meter")[["ac_w1", "has_solar"]].mean().round(3))
print(pd.crosstab(lab.socio_economic_class, lab.smart_meter, normalize="columns").round(3))
pd.DataFrame(rep).round(4)

# **Observation.**
# * Smart-meter homes are slightly **richer** (class A 25% vs 16%), more likely to **own an AC** (17.5% vs 11.8%) and to **have solar** (14% vs 8%). These are small effects (Cramér's V ≈ 0.08–0.12).
# * They are **concentrated in particular LECO areas** (V = 0.68), because the rollout went area by area.
#
# **Decision and limitation:** the model is trained on smart-meter homes, and it will be **used** on smart-meter homes, which is exactly the population that has the data. Results may not carry over to areas where meters have not been installed yet. This is reported as a limitation.
#
# ## Summary of Notebook 01
# | # | Finding | Decision |
# |---|---|---|
# | 1 | 2,938 meters, 1,431 with survey labels | labelled set = 1,431 homes; unlabelled meters used for the app demo |
# | 2 | gaps are network-wide outages | compute features per day and average over available days; no imputation of missing weeks |
# | 3 | `kw` matches the energy register (ρ = 0.992) | `kw` is the main signal |
# | 4 | rare > 15 kW readings; odd power factors; voltage mostly missing | drop > 15 kW (tested in NB03); PF only when importing; drop voltage |
# | 5 | 12% of homes have solar, which lowers daytime import | design solar-robust features (NB02, NB04) |
# | 6 | 17.5% own an AC; labels stable across waves (κ = 0.80) | label = AC ownership in wave 1; imbalanced, so F1/PR-AUC/MCC |
# | 7 | 64 homes changed AC status | exclusion tested in NB03 |
# | 8 | 0-hour owners still show AC use | keep them as positives |
# | 9 | smart-meter homes slightly richer, area-clustered | limitation; the model targets smart-meter homes |
#
# **Next → Notebook 02:** what does an AC look like in the load curve? (EDA and hypothesis tests on training homes only)
