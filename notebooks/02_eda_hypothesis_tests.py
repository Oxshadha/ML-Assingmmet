# %% [markdown]
# # 02 · What Does an Air Conditioner Look Like in a Smart-Meter Load Curve?
#
# **Goal:** find the measurable differences between homes with and without an AC, and test them statistically, before building any model.
#
# **Rules:**
# 1. **Lock the test set first.** 20% of labelled homes (stratified by AC status) are set aside and never looked at until the final evaluation.
# 2. **One home = one observation** in every test. A home has thousands of readings, but they are not independent, so all statistics are computed on per-home summaries.
# 3. **Non-parametric tests** (Mann–Whitney, Kruskal–Wallis, Wilcoxon), because power readings are very skewed.
# 4. **Effect sizes, not just p-values.** With ~1,100 homes even small effects become "significant". We report the **AUC of each single signal** (0.5 = useless, 1.0 = perfect separation), which reads like "how well does this signal alone tell AC homes apart?"
# 5. **Holm correction** whenever many tests are run together.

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
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

from src.config import FIGURES_DIR, GROUP
from src.data import load_readings, load_labels
from src.split import test_households

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 170, "display.max_columns", 30)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"02_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 1. Lock the test set

# %%
lab = load_labels().set_index(GROUP)
meter_ids = set(load_readings(("household_ID",)).household_ID.unique())
lab = lab[lab.index.isin(meter_ids)].copy()
lab["has_ac"] = lab.n_acs_w1 > 0
test_ids = test_households(lab.has_ac)
train_lab = lab[~lab.index.isin(test_ids)]
print(f"labelled smart-meter homes: {len(lab)}  →  train {len(train_lab)} ({train_lab.has_ac.sum()} AC)  |  test {len(test_ids)} ({lab.loc[list(test_ids)].has_ac.sum()} AC)")

# %% [markdown]
# **Observation.** 1,145 training homes (201 with an AC) and **286 locked test homes (50 with an AC)**. The stratified split keeps the AC share equal (≈ 17.5%) in both sets. From here on, only training homes are used.


# %% [markdown]
# Readings for **training homes only**. We keep days with at least 90 of 96 readings (NB01; the threshold is tested in NB03) and drop readings above 15 kW.

# %%
r = load_readings(("household_ID", "ts", "kw", "pf", "kw_export"), households=train_lab.index)
r = r[r.kw.notna() & (r.kw <= 15)]
r["day"] = r.ts.dt.floor("D")
n = r.groupby([GROUP, "day"], observed=True).kw.transform("size")
r = r[n >= 90]
r["hour"] = r.ts.dt.hour; r["month"] = r.ts.dt.month
r["season"] = np.select([r.month.isin([3, 4, 5]), r.month.isin([11, 12, 1])], ["hot (Mar–May)", "cool (Nov–Jan)"], "other")
r = r.merge(train_lab[["has_ac", "has_solar"]], left_on=GROUP, right_index=True)
r["group"] = np.where(r.has_ac, "AC", "no AC")
print(f"{len(r):,} readings from {r[GROUP].nunique()} training homes")

# %% [markdown]
# ## 2. The average day: AC vs non-AC homes
# Average power for each hour of the day, per home first and then averaged across homes, so every home counts equally.

# %%
prof = r.groupby([GROUP, "group", "season", "hour"], observed=True).kw.mean().reset_index()
fig, axes = plt.subplots(1, 2, figsize=(17, 5), sharey=True)
for ax, season in zip(axes, ["hot (Mar–May)", "cool (Nov–Jan)"]):
    sns.lineplot(data=prof[prof.season == season], x="hour", y="kw", hue="group", errorbar=("ci", 95), ax=ax)
    ax.axvspan(22, 23.9, color="grey", alpha=.12); ax.axvspan(0, 5, color="grey", alpha=.12)
    ax.set_title(f"Average daily load curve, {season}"); ax.set_ylabel("mean kW"); ax.set_xticks(range(0, 24, 2))
savefig("daily_profiles")

# %% [markdown]
# **Observation: the AC fingerprint is clear.**
# * **Hot season:** non-AC homes draw a flat ~0.15 kW all night. AC homes climb from ~0.5 kW at 6 pm to **0.75 kW at 10–11 pm** and stay high (0.5–0.7 kW) until about 6 am. That is people cooling the bedroom while they sleep.
# * **Cool season:** the same shape appears, but **smaller** (≈ 0.3–0.45 kW). AC use drops when it is cooler.
# * **Daytime (8 am – 4 pm): the curves almost touch.** Either the AC is not used during the day (people are at work or school), or rooftop solar covers it (see section 6).


# %%
hm = r.groupby([GROUP, "group", "month", "hour"], observed=True).kw.mean().groupby(["group", "month", "hour"]).mean().unstack("hour")
diff = hm.loc["AC"] - hm.loc["no AC"]
fig, ax = plt.subplots(figsize=(14, 5))
sns.heatmap(diff, cmap="Reds", ax=ax, cbar_kws={"label": "extra kW in AC homes"})
ax.set_title("How much more power AC homes draw, by month and hour"); ax.set_ylabel("month")
savefig("ac_extra_heatmap")

# %% [markdown]
# **Observation.**
# * The extra load in AC homes is concentrated at **night (6 pm – 6 am) in every month**, strongest in **March** (the hottest month, up to +1 kW) and weakest in **November–January**.
# * Sri Lanka is warm all year, so ACs are used in every month, but the seasonal swing is visible.
# * Daytime hours show almost no difference. So the most useful information is in the **evening/night hours** and in the **seasonal contrast**.


# %% [markdown]
# ## 3. Candidate signals, one value per home
# Each signal comes from a physical idea about how an AC behaves:
#
# | signal | idea |
# |---|---|
# | `mean_kw` | AC homes simply use more (the "obvious" baseline) |
# | `night_kw_hot` | ACs run while people sleep in hot months (10 pm – 5 am, Mar–May) |
# | `night_kw_cool` | same, in cool months: should differ less |
# | `night_hot_minus_cool` | the *seasonal* rise at night, which is specific to cooling |
# | `night_share_gt1kw` | share of night intervals above 1 kW: an AC compressor draws ~0.8–1.5 kW for long stretches |
# | `night_to_day` | night power ÷ midday power (may be distorted by solar; tested below) |
# | `pf_loaded` | power factor when the home draws > 0.8 kW: compressor motors are inductive, which lowers the PF |
# | `p95_kw` | how high the home's peaks go |

# %%
def home_signals(x):
    night = x[(x.hour >= 22) | (x.hour < 5)]
    nh, nc = night[night.season == "hot (Mar–May)"], night[night.season == "cool (Nov–Jan)"]
    mid = x[(x.hour >= 10) & (x.hour < 16)]
    loaded = x[(x.kw > 0.8) & x.pf.between(0.01, 1)]
    return pd.Series({"mean_kw": x.kw.mean(), "night_kw_hot": nh.kw.mean(), "night_kw_cool": nc.kw.mean(),
                      "night_share_gt1kw": (night.kw > 1).mean(), "night_to_day": night.kw.mean() / max(mid.kw.mean(), 1e-3),
                      "pf_loaded": loaded.pf.mean(), "p95_kw": x.kw.quantile(.95)})
H = r.groupby(GROUP, observed=True).apply(home_signals)
H["night_hot_minus_cool"] = H.night_kw_hot - H.night_kw_cool
H = H.join(train_lab[["has_ac", "has_solar", "ac_inverter_any_w1", "socio_economic_class"]])
H[sig_cols_all := ["mean_kw", "p95_kw", "night_kw_hot", "night_kw_cool", "night_hot_minus_cool", "night_share_gt1kw", "night_to_day", "pf_loaded"]].groupby(H.has_ac).median().T.round(3)

# %% [markdown]
# ## 4. Hypothesis tests: which signals really separate AC homes?
# For each signal: **H0:** AC and non-AC homes have the same distribution. **Mann–Whitney U** test, **Holm-adjusted**, with the **single-signal AUC** as the effect size and a bootstrap 95% CI. (If AC homes have *lower* values, e.g. power factor, the AUC is reported for the reversed direction.)

# %%
sig_cols = ["mean_kw", "p95_kw", "night_kw_hot", "night_kw_cool", "night_hot_minus_cool", "night_share_gt1kw", "night_to_day", "pf_loaded"]
rng = np.random.default_rng(0); rows = []
for c in sig_cols:
    x = H[[c, "has_ac"]].dropna(); y, v = x.has_ac.values, x[c].values
    auc = roc_auc_score(y, v); sign = 1 if auc >= .5 else -1
    boots = [roc_auc_score(y[i], sign * v[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(500)) if y[i].min() != y[i].max()]
    rows.append({"signal": c, "median AC": np.median(v[y]), "median no AC": np.median(v[~y]),
                 "p": stats.mannwhitneyu(v[y], v[~y]).pvalue, "AUC": max(auc, 1 - auc),
                 "AUC 95% CI": f"{np.percentile(boots, 2.5):.3f} – {np.percentile(boots, 97.5):.3f}", "homes": len(x)})
T = pd.DataFrame(rows); T["p (Holm)"] = multipletests(T.p, method="holm")[1]
T.sort_values("AUC", ascending=False).set_index("signal").round(4)

# %% [markdown]
# **Observation (all 8 signals significant after Holm correction; ranked by single-signal AUC).**
# 1. **`night_share_gt1kw` is the strongest single signal (AUC 0.87, CI 0.83–0.90).** It is the share of night-time quarter-hours in which the home draws more than 1 kW, i.e. long stretches at the power level of an AC compressor. Non-AC homes almost never do this (median 0%); AC homes do it in ~7% of night intervals.
# 2. **Peak power (p95, AUC 0.83)** and **hot-season night power (0.82)** come next.
# 3. **Average consumption alone reaches AUC 0.79.** This is the "obvious" baseline the model must clearly beat.
# 4. **Power factor** is lower in AC homes (0.926 vs 0.964), as physics predicts for inductive compressor motors. It is weaker on its own (AUC 0.69) but carries *different* information.
# * `night_kw_hot` exists for only 875 of 1,135 homes, because some homes have no hot-season data (the outages from NB01). Features must cope with missing seasons.


# %%
fig, axes = plt.subplots(2, 4, figsize=(20, 9)); axes = axes.ravel()
for ax, c in zip(axes, sig_cols):
    sns.boxplot(data=H, x="has_ac", y=c, showfliers=False, ax=ax, palette=["tab:blue", "tab:red"])
    ax.set_xticklabels(["no AC", "AC"]); ax.set_xlabel(""); ax.set_title(c)
savefig("signals_by_ac")

# %% [markdown]
# ## 5. Is the AC signal *seasonal*? (paired test within homes)
# If the extra night load really comes from cooling, an AC home's night power should **rise from cool to hot months more** than a non-AC home's. A **Wilcoxon signed-rank test** compares each home with itself (hot vs cool), and a Mann–Whitney test compares the size of the rise between the groups.

# %%
paired = H.dropna(subset=["night_kw_hot", "night_kw_cool"])
for g, x in paired.groupby("has_ac"):
    w = stats.wilcoxon(x.night_kw_hot, x.night_kw_cool)
    print(f"{'AC' if g else 'no AC':>6}: night kW hot {x.night_kw_hot.median():.3f} vs cool {x.night_kw_cool.median():.3f}  (Wilcoxon p = {w.pvalue:.2e}, homes {len(x)})")
u = stats.mannwhitneyu(paired.loc[paired.has_ac, "night_hot_minus_cool"], paired.loc[~paired.has_ac, "night_hot_minus_cool"])
print(f"seasonal rise, AC vs no AC: median {paired.loc[paired.has_ac, 'night_hot_minus_cool'].median():.3f} vs {paired.loc[~paired.has_ac, 'night_hot_minus_cool'].median():.3f} kW  (Mann–Whitney p = {u.pvalue:.2e})")

# %% [markdown]
# **Observation.**
# * Both groups use a little more at night in hot months. Non-AC homes rise by only ~0.01 kW (fans), while AC homes rise **7× more** (0.083 kW; p = 10⁻¹⁰). The extra night load is **cooling-driven**, which supports a causal reading of the signal.
# * The seasonal-rise signal needs both hot and cool data, which only 765 homes have. Its single AUC (0.70) is lower, but it is the most AC-*specific* signal, because a large but steady load (e.g. a water pump or an aquarium) does not rise with temperature.


# %% [markdown]
# ## 6. The solar trap: does rooftop solar fake an "AC-like" signal?
# Solar panels reduce **daytime import**. A ratio like night ÷ day could then look high in solar homes *without* any AC. We test this among **non-AC homes only**.

# %%
noac = H[~H.has_ac]
for c in ["night_to_day", "night_kw_hot", "night_share_gt1kw", "mean_kw"]:
    a, b = noac.loc[noac.has_solar, c].dropna(), noac.loc[~noac.has_solar, c].dropna()
    print(f"{c:<20} non-AC homes: solar {a.median():.3f} vs no solar {b.median():.3f}   Mann–Whitney p = {stats.mannwhitneyu(a, b).pvalue:.2e}")
fig, ax = plt.subplots(figsize=(9, 4.5))
sns.boxplot(data=H.assign(kind=np.select([H.has_ac, H.has_solar], ["AC", "no AC, solar"], "no AC, no solar")),
            x="kind", y="night_to_day", order=["no AC, no solar", "no AC, solar", "AC"], showfliers=False, ax=ax, color="tab:orange")
ax.set_yscale("log"); ax.set_title("Night ÷ day ratio: solar homes vs AC homes"); ax.set_xlabel("")
savefig("solar_trap")

# %% [markdown]
# **Observation: the solar trap is real.**
# * Among homes **without** an AC, solar homes have a **night ÷ day ratio of 6.1, against 1.2** for non-solar homes. Solar removes daytime import, so the ratio explodes. That is as high as real AC homes (4.0)!
# * Solar non-AC homes also show higher night power (0.25 vs 0.14 kW), because solar owners tend to be larger, wealthier homes.

# %%
print(pd.crosstab(train_lab.has_ac, train_lab.has_solar, normalize="index").rename(columns={False: "no solar", True: "solar"}).round(3))

# %% [markdown]
# **Observation: solar is a strong confounder.**
# * **54% of AC homes have rooftop solar, against only 6% of non-AC homes.** A likely reason is that LECO installs smart meters for solar net-metering customers, and the homes that buy solar panels are often the same homes that buy ACs.
# * The meter itself records solar export, so a model could take a **shortcut**: "exports solar → probably has an AC". That would look accurate on this data but would **fail** on AC homes without solar, and wrongly flag solar homes without an AC.
#
# **Decisions:**
# * The ratio `night_to_day` is unreliable on its own and is **not** used as-is. NB04 builds **solar-robust** features from night hours, where solar produces nothing.
# * Solar status (detectable from export) is tested as an explicit feature in NB04.
# * **Every evaluation reports results separately for solar and non-solar homes**, to prove that the model detects ACs and not solar panels.



# %% [markdown]
# ## 7. Do inverter ACs look different?
# Inverter ACs vary their speed instead of switching fully on and off, so they draw a **lower, smoother** load. If they are much harder to see, the model will miss them more often.

# %%
ac_only = H[H.has_ac]
for c in ["night_kw_hot", "night_share_gt1kw", "pf_loaded"]:
    a, b = ac_only.loc[ac_only.ac_inverter_any_w1, c].dropna(), ac_only.loc[~ac_only.ac_inverter_any_w1, c].dropna()
    print(f"{c:<18} inverter {a.median():.3f} (n={len(a)}) vs fixed-speed {b.median():.3f} (n={len(b)})   p = {stats.mannwhitneyu(a, b).pvalue:.3g}")

# %% [markdown]
# **Observation.** Inverter and fixed-speed ACs look **statistically the same** on these signals (all p > 0.4). Inverter ACs are the majority (≈ 72%), and the model should be able to detect both types. This is good news for the future, as inverter ACs are becoming the norm.


# %% [markdown]
# ## 8. Are the signals telling the same story? (redundancy)

# %%
corr = H[sig_cols].corr(method="spearman")
fig, ax = plt.subplots(figsize=(9, 7.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax); ax.set_title("Spearman correlation between signals")
savefig("signal_correlation")

# **Observation.**
# * Mean, peak and night power are strongly correlated (ρ ≈ 0.7–0.9): they all partly measure "how big is this home's consumption".
# * The **power factor** and the **seasonal rise** correlate only weakly with the others. They add genuinely *different* evidence, which is why combining signals in a model should beat any single one.
#
# ## Summary of Notebook 02
# | Finding | Evidence | Consequence |
# |---|---|---|
# | AC = high, sustained **night** load, especially in hot months | load curves, heatmap | features focus on evening/night windows and season |
# | Best single signal: share of night intervals > 1 kW | AUC 0.87 [0.83, 0.90] | core physics feature |
# | Average consumption alone: AUC 0.79 | Mann–Whitney + AUC | **baseline the model must beat significantly** |
# | Night load rises with heat 7× more in AC homes | Wilcoxon, Mann–Whitney p = 10⁻¹⁰ | seasonal-contrast feature |
# | AC homes have lower power factor under load | AUC 0.69 | adds independent evidence |
# | **Solar confounds**: 54% of AC homes vs 6% of non-AC homes have solar; solar inflates night/day ratios | χ² table, tests | solar-robust features; **separate evaluation for solar / non-solar homes** |
# | Inverter vs fixed-speed ACs look alike | p > 0.4 | one model for both |
# | Some homes lack hot-season data | 875 of 1,135 | features must handle missing seasons |
#
# **Next → Notebook 03:** preprocessing experiments (day-completeness threshold, spike rule, label cleaning, time window), each decided by cross-validation.
