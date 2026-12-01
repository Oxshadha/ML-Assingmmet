# %% [markdown]
# # 01 · Data Understanding & Data Quality
#
# **Project:** Predicting a Sri Lankan household's monthly electricity use (kWh) and bill, and explaining *why*.
#
# **Why this matters for Sri Lanka:** electricity tariffs rose sharply in 2022–2023 (more than 2× for many homes) and changed again in 2024–2026.
# Families need to know which appliances and habits drive their bill. LECO/CEB can use the same model to plan demand and spot unusual bills.
#
# **What this notebook does.** It looks at the raw data *before* we decide anything:
# 1. What files we have and how large they are
# 2. Quality of the target (monthly kWh): wrong types, missing values, zeros, extreme values
# 3. How consumption changes over time (seasonality, tariff changes)
# 4. **Which months to use**: how well the survey matches the billing months
# 5. Missing values in the survey features
#
# Each section ends with an **Observation** (what we saw) and a **Decision** (what we do next, and why).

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

from src.config import RAW_DIR, INTERIM_FILE, FIGURES_DIR, TARGET, FEATURES, NUMERIC_FEATURES
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 160, "display.max_columns", 40)

def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"01_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 1. What data do we have?
# RECON-SL (LIRNEasia, IEEE DataPort, CC BY 4.0) has two parts:
# * **Consumption:** monthly billed kWh for every household, plus smart-meter readings (15-min / 6-hour) for a subset of households.
# * **Survey (3 waves):** the house, the people, every appliance, AC, fan and bulb, solar panels, cooking and water heating.

# %%
rows = []
for f in sorted(RAW_DIR.rglob("*.csv")):
    size_mb = f.stat().st_size / 1e6
    n = sum(1 for _ in open(f, "rb")) - 1 if size_mb < 200 else None
    rows.append({"file": str(f.relative_to(RAW_DIR)), "size_MB": round(size_mb, 1), "rows": n})
files = pd.DataFrame(rows)
files

# %% [markdown]
# **Observation.** The monthly billing file covers *all* households (~101k household-months). The smart-meter files are large (GBs) but only cover a subset of households and periods.
#
# **Decision.** Use the **monthly billing data** as the prediction target. It covers every household, and it matches what a user wants to know ("what will my monthly bill be?"). The smart-meter data is out of scope (future work: hourly load profiles).

# %% [markdown]
# ## 2. Target quality: monthly kWh

# %%
raw = pd.read_csv(RAW_DIR / "consumption_data/non_smart_meter/monthly_consumption.csv", dtype={"consumption": str})
num = pd.to_numeric(raw.consumption, errors="coerce")
fixed = pd.to_numeric(raw.consumption.str.replace(",", "", regex=False), errors="coerce")
quality = pd.Series({
    "total rows": len(raw),
    "households": raw.household_ID.nunique(),
    "billing months": raw.month.nunique(),
    "missing (empty)": int(raw.consumption.isna().sum()),
    "text values like '1,476' (comma)": int((num.isna() & fixed.notna()).sum()),
    "zero kWh": int((fixed == 0).sum()),
    "negative kWh": int((fixed < 0).sum()),
}, name="count").to_frame()
quality["% of rows"] = (100 * quality["count"] / len(raw)).round(2)
quality

# %% [markdown]
# **Observation.** A few values are stored as text with a thousands separator (e.g. `"1,476"`). A naive numeric conversion would turn these *largest* bills into missing values and bias the data downwards.
#
# **Decision.** Remove the comma before converting (this is done in `src/data_prep.py`). Missing targets cannot be used for training, so those rows are dropped (we cannot "impute" the answer we want to predict).

# %%
df = pd.read_csv(INTERIM_FILE)
y = df[TARGET].dropna()
desc = y.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99, .999]).to_frame("kWh").T
desc["skewness"] = stats.skew(y); desc["kurtosis"] = stats.kurtosis(y)
desc.round(2)

# %%
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
sns.histplot(y[y < y.quantile(.995)], bins=80, ax=ax[0]); ax[0].set_title("Monthly kWh (below 99.5th pct)")
sns.histplot(np.log1p(y), bins=80, ax=ax[1], color="tab:green"); ax[1].set_title("log(1 + kWh)")
sns.boxplot(x=y, ax=ax[2], color="tab:orange"); ax[2].set_title("Box plot: all values"); ax[2].set_xscale("symlog")
savefig("target_distribution")

# %% [markdown]
# **Observation.**
# * Typical household: **median 96 kWh/month**; the middle 50% use 60–148 kWh.
# * The distribution is strongly **right-skewed (skewness 5.6) and heavy-tailed (kurtosis 62)**: a few households use 500–3,000 kWh.
# * After a **log transform** the shape is close to a bell curve, apart from a spike at 0 (zero-kWh months).
#
# **Decision.** Very skewed targets make squared-error models chase the few huge bills. We will **test** training on `log(1+kWh)` vs raw kWh in Notebook 03, and keep whichever gives lower error on the real kWh scale.


# %% [markdown]
# ### Hypothesis test: is monthly kWh normally distributed?
# * **H0:** kWh follows a normal distribution. **H1:** it does not.
# * We use the **D'Agostino–Pearson K² test**, which looks at skewness and kurtosis. On 100k rows almost any small deviation is "significant", so we also look at the **Q-Q plot** and the effect size (skewness).

# %%
sample = y.sample(5000, random_state=0)
for name, s in {"raw kWh": sample, "log(1+kWh)": np.log1p(sample[sample > 0])}.items():
    k2, p = stats.normaltest(s)
    print(f"{name:<12} K2={k2:9.1f}  p={p:.2e}  skew={stats.skew(s):5.2f}")
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
stats.probplot(sample, plot=ax[0]); ax[0].set_title("Q-Q plot: raw kWh")
stats.probplot(np.log1p(sample[sample > 0]), plot=ax[1]); ax[1].set_title("Q-Q plot: log(1+kWh)")
savefig("qq_target")

# %% [markdown]
# **Observation.** H0 is rejected for both versions (p ≈ 0), as expected with this many rows. Skewness falls from **6.2 to −1.1** and the Q-Q plot is much closer to the straight line after the log. The remaining left tail comes from tiny and zero bills.
#
# **Decision.** Because the target is not normal, we use **non-parametric tests** (Spearman, Mann–Whitney, Kruskal–Wallis, Friedman) throughout the EDA instead of t-tests and Pearson correlation.


# %% [markdown]
# ### Zero-kWh months: who are they?

# %%
zero_share = df.assign(z=df[TARGET].eq(0)).groupby("household_ID").z.mean()
zs = pd.cut(zero_share, [-.01, 0, .1, .5, .99, 1], labels=["never zero", "≤10% months", "10–50%", "50–99%", "always zero"]).value_counts().sort_index()
print(zs.to_frame("households"))
z = df[df[TARGET].notna()].assign(is_zero=lambda d: d[TARGET].eq(0))
print("\nZero-kWh rate by solar ownership:")
print(z.groupby("has_solar").is_zero.agg(["mean", "size"]).rename(columns={"mean": "share_zero"}).round(3))
ct = pd.crosstab(z.has_solar, z.is_zero)
chi2, p, dof, _ = stats.chi2_contingency(ct)
print(f"\nChi-square test (solar vs zero bill): chi2={chi2:.1f}, p={p:.2e}")

# %% [markdown]
# **Observation.**
# * 2.3% of household-months are 0 kWh. **13 households are always zero** (empty or disconnected), and most of the rest have only an occasional zero month.
# * Our first guess was that zeros come from **rooftop solar** (net metering). The data says the opposite: solar homes have **fewer** zero months (1.5% vs 2.4%, χ² p < 0.001).
#
# **Decision.** A zero bill mostly means *nobody used the meter that month* (vacant house, travel, or a meter that was not read). Our survey features cannot explain that event, and it is not normal "consumption behaviour". We **remove zero-kWh months** from training, and the app clearly states it predicts for an *occupied* house.


# %% [markdown]
# ## 3. How does consumption change over time?

# %%
monthly = df.dropna(subset=[TARGET]).query(f"{TARGET} > 0").groupby("billing_month")[TARGET]
m = monthly.agg(["mean", "median", "count", "sem"])
fig, ax = plt.subplots(figsize=(15, 4.5))
ax.plot(m.index, m["mean"], marker="o", label="mean")
ax.fill_between(m.index, m["mean"] - 1.96 * m["sem"], m["mean"] + 1.96 * m["sem"], alpha=.25, label="95% CI of mean")
ax.plot(m.index, m["median"], marker="s", ls="--", label="median")
for d, lab in {"2023-02": "Feb-2023 tariff +66%", "2023-07": "Jul-2023 cut", "2024-03": "Mar-2024 cut", "2024-07": "Jul-2024 cut"}.items():
    if d in m.index: ax.axvline(d, color="grey", ls=":"); ax.text(d, ax.get_ylim()[1]*0.97, lab, rotation=90, va="top", fontsize=8)
ax.set_ylabel("kWh per household"); ax.set_title("Average monthly consumption per household (zeros excluded)")
plt.xticks(rotation=60); ax.legend(); savefig("consumption_over_time")

# %% [markdown]
# **Observation.**
# * **Seasonality:** consumption peaks every **April–May**, Sri Lanka's hottest months (more fans and AC), and dips around **October** and February–March.
# * **Tariff effect:** after the Feb-2023 tariff increase, use fell to its lowest point (Mar-2023). After the 2024 tariff cuts, use rose to the highest levels in the data. Households react to price.


# %% [markdown]
# ### Hypothesis test: does the calendar month change consumption?
# The same households appear in every month (repeated measures), so we use the **Friedman test**. It is a non-parametric test, chosen because the target is not normal.
# * **H0:** median consumption is the same in every month. **H1:** at least one month differs.

# %%
wide = df.query("billing_month >= '2024-01'").pivot(index="household_ID", columns="billing_month", values=TARGET).dropna()
chi2, p = stats.friedmanchisquare(*[wide[c] for c in wide.columns])
kendall_w = chi2 / (len(wide) * (wide.shape[1] - 1))
print(f"Friedman chi2={chi2:.1f}, p={p:.2e}, n households={len(wide)}, effect size Kendall's W={kendall_w:.3f}")

# %% [markdown]
# **Observation.** H0 is rejected (p ≈ 0): the month clearly matters. The effect size is small (Kendall's W ≈ 0.09), so *who the household is* matters much more than *which month it is*, but the seasonal pattern is real and consistent.
#
# **Decision.** Keep **calendar month** as a feature.


# %% [markdown]
# ## 4. Which months should we use?
# The survey (wave 1) records each household's appliances **at one point in time**. If a bill is far from the survey date, the house may have had different appliances or people, and the survey would no longer describe it.

# %%
dates = pd.read_csv(RAW_DIR / "survey_data/survey_dates.csv", index_col=0)
w1 = pd.to_datetime(dates.wave1, format="%m/%d/%Y", errors="coerce")
fig, ax = plt.subplots(figsize=(12, 3.5))
w1.dt.to_period("M").value_counts().sort_index().plot.bar(ax=ax, color="tab:purple")
ax.set_title("When was each household surveyed (wave 1)?"); ax.set_ylabel("households")
savefig("survey_dates")
print("wave-1 survey dates:", w1.min().date(), "to", w1.max().date(), "| median", w1.median().date())

# %% [markdown]
# **Experiment: how well do the survey features explain the bill in each month?**
# We build a simple *appliance load index* from the survey: AC hours, fridges, lighting, fans and electric cooking. For each billing month we then measure its **Spearman correlation** with kWh.
# If the survey describes the house well, the correlation should be **highest near the survey date** and fall away from it.

# %%
d = df.dropna(subset=[TARGET]).query(f"{TARGET} > 0").copy()
load_index = (d.ac_hours_week.rank(pct=True) + d.n_refrigerators.rank(pct=True) + d.lighting_kwh_week.rank(pct=True)
              + d.fan_hours_week.rank(pct=True) + d.uses_grid_for_cooking + d.household_members.rank(pct=True))
d["load_index"] = load_index
corr = d.groupby("billing_month").apply(lambda g: pd.Series(stats.spearmanr(g.load_index, g[TARGET], nan_policy="omit"), index=["rho", "p"]))
fig, ax = plt.subplots(figsize=(15, 4))
ax.plot(corr.index, corr.rho, marker="o")
ax.axvspan("2023-12", "2024-08", color="tab:purple", alpha=.12, label="wave-1 survey period")
ax.set_ylabel("Spearman ρ (load index vs kWh)"); ax.set_title("How well the survey describes each billing month")
plt.xticks(rotation=60); ax.legend(); savefig("survey_relevance_by_month")
corr.T.round(3)

# %% [markdown]
# **Observation.**
# * The survey explains the bill **best around the survey period** (ρ ≈ 0.46–0.47 for Dec-2023 to Mar-2024).
# * The match gets **steadily weaker for older bills**, down to ρ = 0.41 in late 2022. Those homes probably had different appliances, members or habits before the survey.
# * For 2024 bills it stays high (≥ 0.445).
#
# **Decision: use billing months January–October 2024.**
# 1. These months overlap the survey (Dec-2023 – Oct-2024), so the features describe the house as it was when it was billed.
# 2. Using **one calendar year** means each month appears only once. Otherwise "October" would mix 2022, 2023 and 2024 bills under very different tariffs (see the chart above), and the month feature would be confounded with the tariff period.
# 3. This still leaves about 40,000 household-months, which is plenty for the models we plan.


# %% [markdown]
# ## 5. Missing values in the features

# %%
hh = df.drop_duplicates("household_ID")
miss = hh[FEATURES].isna().mean().mul(100).round(2).sort_values(ascending=False)
miss = miss[miss > 0].to_frame("% households missing")
miss

# %% [markdown]
# ### Is the missingness random?
# If people who skip the *expenditure* question use different amounts of electricity, the values are **not missing completely at random (MCAR)**. Dropping those rows would then bias the model, and the choice of imputation method would matter.
# * **H0:** kWh is the same whether expenditure is missing or not. Tested with **Mann–Whitney U** (non-parametric).

# %%
hh_mean = df.query(f"{TARGET} > 0").groupby("household_ID")[TARGET].mean()
hh2 = hh.set_index("household_ID").join(hh_mean.rename("mean_kwh"))
for col in miss.index:
    is_na = hh2[col].isna()
    u, p = stats.mannwhitneyu(hh2.loc[is_na, "mean_kwh"].dropna(), hh2.loc[~is_na, "mean_kwh"].dropna())
    print(f"{col:<26} missing n={is_na.sum():4d}  median kWh missing={hh2.loc[is_na,'mean_kwh'].median():6.1f} "
          f"vs present={hh2.loc[~is_na,'mean_kwh'].median():6.1f}   Mann-Whitney p={p:.3g}")
print("\nSocio-economic class of households that skipped expenditure:")
print(pd.crosstab(hh2.monthly_expenditure_lkr.isna(), hh2.socio_economic_class, normalize="index").round(3))

# **Observation.**
# * Only two features have gaps: **expenditure (3.3%)** and **floor area (0.6%)**.
# * Households that skipped *expenditure* use the same electricity as everyone else (p = 0.65). They lean slightly towards the richer class A, which is consistent with people not wanting to report spending. This looks close to **missing at random**.
# * Households that skipped *floor area* use **less** electricity (median 57 vs 98 kWh, p = 0.016). These are probably small houses, annexes or rentals where the respondent did not know the size. This is **not random**: the fact that it is missing carries information.
#
# **Decision.**
# * Do not drop these households: we would lose real, informative cases.
# * In Notebook 03 we will **compare imputation methods** with cross-validation: median, median plus a "was missing" flag, KNN, iterative (MICE), and EBM's built-in handling of missing values. We pick the best by validation error.
# * All imputation is fitted **on training folds only**, inside a pipeline, so no information leaks from the test set.

# %% [markdown]
# ## Summary of decisions from Notebook 01
# | # | Finding | Decision | Evidence |
# |---|---|---|---|
# | 1 | Monthly billing covers every household | Target = monthly kWh | file inventory |
# | 2 | 57 large bills stored as text "1,476" | Remove the comma before converting | quality table |
# | 3 | Missing target (0.6%) | Drop those rows (cannot impute the label) | quality table |
# | 4 | Zero-kWh months (2.3%) are vacancy or unread meters, not solar | Drop zero months | χ² test, zeros by household |
# | 5 | Target heavily skewed (skew 5.6) | Test a log transform in NB03 | histogram, Q-Q, K² test |
# | 6 | Strong April–May peak | Keep `month` as a feature | Friedman test |
# | 7 | Survey matches 2024 bills best; tariffs differ by year | Use Jan–Oct 2024 | Spearman by month |
# | 8 | Floor area is not missing at random | Compare imputers in NB03 | Mann–Whitney |
#
# **Next step → Notebook 02 (EDA on the training households only):** which survey features are linked to consumption, how strongly, and are any features redundant?
