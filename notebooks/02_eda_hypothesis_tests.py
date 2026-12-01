# %% [markdown]
# # 02 · Exploratory Data Analysis & Hypothesis Tests
#
# **Goal:** find out which household characteristics are linked to electricity use, how strongly, and whether some features repeat each other.
#
# **Rules we follow (to avoid fooling ourselves):**
# 1. **Split first.** 20% of *households* are locked away as the final test set *before* any exploration, so test data cannot influence our choices.
# 2. **Split by household, not by row.** Each house appears in up to 10 months. A random row split would put the same house in both train and test, and the model would just "remember" it.
# 3. **Test on household averages.** The 10 months of one house are not independent observations. Testing on 31k rows would make p-values look far stronger than they really are, so every statistical test uses **one row per household** (its average kWh).
# 4. **Non-parametric tests**, because kWh is not normal (Notebook 01).
# 5. **Holm correction** when many tests are run together, so a few "significant" results are not just luck.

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
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.feature_selection import mutual_info_regression

from src.config import FIGURES_DIR, TARGET, GROUP, CATEGORICAL_FEATURES, NUMERIC_FEATURES, FEATURES
from src.modeling import load_dataset, split

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 160, "display.max_columns", 40)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"02_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 1. Train / test split by household

# %%
df = load_dataset()
train, test = split(df)
overlap = set(train[GROUP]) & set(test[GROUP])
print(f"train: {len(train):,} rows, {train[GROUP].nunique():,} households")
print(f"test : {len(test):,} rows, {test[GROUP].nunique():,} households")
print(f"households in both sets: {len(overlap)}")
ks_rows = stats.ks_2samp(train[TARGET], test[TARGET])
ks_hh = stats.ks_2samp(train.groupby(GROUP)[TARGET].mean(), test.groupby(GROUP)[TARGET].mean())
print(f"KS test on rows (NOT independent): D={ks_rows.statistic:.3f}, p={ks_rows.pvalue:.4f}")
print(f"KS test on household means       : D={ks_hh.statistic:.3f}, p={ks_hh.pvalue:.4f}")
fig, ax = plt.subplots(figsize=(8, 3.5))
sns.kdeplot(np.log1p(train[TARGET]), label="train", ax=ax); sns.kdeplot(np.log1p(test[TARGET]), label="test", ax=ax)
ax.set_xlabel("log(1 + kWh)"); ax.legend(); ax.set_title("Target distribution: train vs test")
savefig("split_check")

# %% [markdown]
# **Observation.** No household appears in both sets. On *rows*, the KS test looks "significant", but rows from the same house are not independent, and with 39k rows even a tiny difference (D = 0.04) gets a small p-value. On **household means** (the correct unit), the difference is not significant (D = 0.05, p = 0.06). The two curves almost overlap.
#
# **Decision.** The split is representative. Lock the test set away until Notebook 05.


# %% [markdown]
# Everything below uses **`train` only**. `hh` has one row per training household, with its average monthly kWh.

# %%
hh = train.groupby(GROUP).agg({**{f: "first" for f in FEATURES if f != "month"}, TARGET: "mean"}).rename(columns={TARGET: "kwh"})
hh["log_kwh"] = np.log1p(hh.kwh)
num_feats = [f for f in NUMERIC_FEATURES if f != "month"]
print(hh.shape)
hh[num_feats].describe().T.round(2)

# %% [markdown]
# ## 2. What do the households look like?

# %%
fig, axes = plt.subplots(6, 4, figsize=(18, 20)); axes = axes.ravel()
for ax, f in zip(axes, num_feats):
    v = hh[f].dropna()
    sns.histplot(v.clip(upper=v.quantile(.99)), bins=30, ax=ax, color="tab:blue")
    ax.set_title(f, fontsize=10); ax.set_xlabel("")
for ax in axes[len(num_feats):]: ax.axis("off")
savefig("numeric_distributions")

# %%
fig, axes = plt.subplots(2, 3, figsize=(18, 9)); axes = axes.ravel()
for ax, f in zip(axes, CATEGORICAL_FEATURES):
    hh[f].value_counts().plot.barh(ax=ax, color="tab:purple"); ax.set_title(f); ax.invert_yaxis()
savefig("categorical_counts")

# %% [markdown]
# ## 3. Which numeric features move with consumption?
# **Spearman's ρ** measures whether two variables rise together, even when the relationship is curved. It is robust to outliers.
# **Mutual information (MI)** catches *any* kind of dependence, including non-monotonic patterns that ρ misses.
# H0 for each feature: ρ = 0 (no monotonic link with kWh). P-values are Holm-adjusted for 24 tests.

# %%
rows = []
for f in num_feats:
    d = hh[[f, "kwh"]].dropna()
    rho, p = stats.spearmanr(d[f], d.kwh)
    rows.append({"feature": f, "spearman_rho": rho, "p_raw": p})
assoc = pd.DataFrame(rows)
assoc["p_holm"] = multipletests(assoc.p_raw, method="holm")[1]
X_mi = hh[num_feats].fillna(hh[num_feats].median())
assoc["mutual_info"] = mutual_info_regression(X_mi, hh.log_kwh, random_state=0)
assoc["significant (Holm, 5%)"] = assoc.p_holm < 0.05
assoc = assoc.sort_values("spearman_rho", key=abs, ascending=False).reset_index(drop=True)
assoc.round(4)

# %%
fig, ax = plt.subplots(1, 2, figsize=(16, 7))
a = assoc.set_index("feature")
a.spearman_rho.sort_values().plot.barh(ax=ax[0], color=np.where(a.spearman_rho.sort_values() > 0, "tab:red", "tab:blue"))
ax[0].set_title("Spearman ρ with household mean kWh"); ax[0].axvline(0, color="k", lw=.8)
a.mutual_info.sort_values().plot.barh(ax=ax[1], color="tab:green"); ax[1].set_title("Mutual information with log kWh")
savefig("numeric_association")

# %% [markdown]
# **Observation.**
# * All 24 numeric features pass the Holm-corrected test. But with 3,200 households even tiny effects become "significant", so we look at the **size** of the effect.
# * The strongest are about *how much stuff the house has*: **fans (ρ = 0.51), bulbs, rooms, washing machine, ACs, spending, fridges** (ρ ≈ 0.41–0.44).
# * Very weak: **hours at home (ρ = 0.04, MI = 0), elders 60+ (ρ = 0.05), home business (ρ = 0.06, MI = 0)** and **water pump (MI ≈ 0.001)**. These add almost nothing on their own.
# * No single feature explains most of the variation (best ρ ≈ 0.5), so we need a model that **combines many features**.
#
# **Decision.** Keep all features for now. Features that look useless (elders, hours at home, water pump, home business) will be tested in a **feature ablation experiment in Notebook 03**: we remove them and check whether cross-validated error gets worse.


# %% [markdown]
# ### Shape of the relationships
# A straight line is not always right. We plot the **average kWh in bins** of each strong feature to see whether the effect is linear, saturating or threshold-like. This shape is exactly what EBM learns and shows later.

# %%
top = assoc.feature.head(8).tolist()
fig, axes = plt.subplots(2, 4, figsize=(18, 8)); axes = axes.ravel()
for ax, f in zip(axes, top):
    d = hh[[f, "kwh"]].dropna()
    bins = pd.qcut(d[f], q=10, duplicates="drop") if d[f].nunique() > 10 else d[f]
    g = d.groupby(bins, observed=True).kwh.agg(["mean", "sem", "size"])
    x = np.arange(len(g))
    ax.errorbar(x, g["mean"], yerr=1.96 * g["sem"], marker="o", capsize=3)
    ax.set_xticks(x); ax.set_xticklabels([str(i)[:12] for i in g.index], rotation=60, fontsize=7)
    ax.set_title(f, fontsize=10); ax.set_ylabel("mean kWh")
savefig("binned_relationships")

# %% [markdown]
# **Observation.** Most relationships are **monotonic but not straight lines**:
# * Spending shows a **step** around Rs 80,000/month.
# * Rooms and bulbs **bend upward** in the largest houses.
# * Fridges jump strongly at 4+, which is likely a shop or business.
#
# **Decision.** A purely linear model will miss these shapes. This motivates **non-linear additive models**: EBM learns one curve per feature, and we can plot that curve to *see* the learned shape.


# %% [markdown]
# ## 4. Categorical features: do the groups differ?
# **Kruskal–Wallis test** (non-parametric one-way ANOVA). H0: all groups have the same kWh distribution.
# Effect size **ε²** (epsilon squared) shows *how much* the groups differ: around 0.01 is small, 0.08 medium, and 0.26 or more large.

# %%
rows = []
for f in CATEGORICAL_FEATURES:
    groups = [g.kwh.values for _, g in hh.groupby(f) if len(g) >= 5]
    H, p = stats.kruskal(*groups)
    n = sum(len(g) for g in groups); k = len(groups)
    rows.append({"feature": f, "groups": k, "H": H, "p": p, "epsilon_sq": (H - k + 1) / (n - k)})
kw = pd.DataFrame(rows)
kw["p_holm"] = multipletests(kw.p, method="holm")[1]
kw.sort_values("epsilon_sq", ascending=False).round(4)

# %% [markdown]
# **Observation.**
# * **Water heating (ε² = 0.14)** and **socio-economic class (0.12)** have medium effects. **House type (0.08)** and **location / CSC area (0.05)** are small-to-medium.
# * **Built period** and **tenure** are significant but have tiny effects (ε² < 0.01).


# %%
fig, axes = plt.subplots(3, 2, figsize=(18, 16)); axes = axes.ravel()
for ax, f in zip(axes, CATEGORICAL_FEATURES):
    order = hh.groupby(f).kwh.median().sort_values().index
    sns.boxplot(data=hh, y=f, x="kwh", order=order, ax=ax, showfliers=False, color="tab:cyan")
    ax.set_xscale("log"); ax.set_title(f"{f}  (median kWh by group)"); ax.set_ylabel("")
savefig("categorical_boxplots")

# %% [markdown]
# **Observation.**
# * Bigger houses use more: 3+ floors ≈ 2× a flat.
# * Class A uses about 2× class E.
# * By area, urban **Nugegoda, Maharagama and Kandana** use the most, while southern coastal **Hikkaduwa and Payagala** use the least.
# * Homes with **solar water heaters** show *high* bills, which again points to wealth rather than the heater itself.


# %% [markdown]
# ## 5. Testing specific hypotheses about Sri Lankan homes
# Before looking at the numbers, we wrote down what we *expected*. Here we test each expectation formally.
#
# | ID | Hypothesis (H1) | Test |
# |---|---|---|
# | H1 | Homes with an AC use more electricity | Mann–Whitney U + rank-biserial effect |
# | H2 | Use rises with socio-economic class (E → A) | Spearman on the ordered class |
# | H3 | Solar homes have *lower* billed kWh (panels offset grid use) | Mann–Whitney U |
# | H4 | An electric geyser raises consumption | Mann–Whitney U |
# | H5 | Bigger households use more in total but *less per person* | Spearman |
# | H6 | Homes running a business use more | Mann–Whitney U |

# %%
def mw(a, b):
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    r = 1 - 2 * u / (len(a) * len(b))   # rank-biserial correlation (effect size)
    return u, p, -r

res = []
def add(h, desc, a, b):
    u, p, r = mw(a, b)
    res.append({"H": h, "comparison": desc, "median_A": np.median(a), "median_B": np.median(b), "p": p, "effect_r": r})

add("H1", "AC (A) vs no AC (B)", hh.kwh[hh.n_acs > 0], hh.kwh[hh.n_acs == 0])
add("H3", "solar (A) vs no solar (B)", hh.kwh[hh.has_solar == 1], hh.kwh[hh.has_solar == 0])
add("H4", "grid geyser (A) vs no hot water (B)", hh.kwh[hh.water_heating == "Electric geyser (grid)"], hh.kwh[hh.water_heating == "No hot water"])
add("H6", "home business (A) vs none (B)", hh.kwh[hh.home_business == 1], hh.kwh[hh.home_business == 0])
sec_rank = hh.socio_economic_class.map({"E": 1, "D": 2, "C": 3, "B": 4, "A": 5})
rho2, p2 = stats.spearmanr(sec_rank, hh.kwh)
res.append({"H": "H2", "comparison": "SEC rank (E=1..A=5) vs kWh", "median_A": np.nan, "median_B": np.nan, "p": p2, "effect_r": rho2})
rho5a, p5a = stats.spearmanr(hh.household_members, hh.kwh)
rho5b, p5b = stats.spearmanr(hh.household_members, hh.kwh / hh.household_members)
res.append({"H": "H5a", "comparison": "members vs total kWh", "median_A": np.nan, "median_B": np.nan, "p": p5a, "effect_r": rho5a})
res.append({"H": "H5b", "comparison": "members vs kWh per person", "median_A": np.nan, "median_B": np.nan, "p": p5b, "effect_r": rho5b})
hyp = pd.DataFrame(res)
hyp["p_holm"] = multipletests(hyp.p, method="holm")[1]
hyp["reject H0"] = hyp.p_holm < 0.05
hyp.round(4)

# %% [markdown]
# **Results of the hypothesis tests (all Holm-adjusted):**
# * **H1 ✔ AC:** homes with an AC use **2.5× more** (median 233 vs 93 kWh). This is a large effect (r = 0.68), the strongest single factor.
# * **H2 ✔ Class:** consumption rises steadily from class E to A (ρ = 0.33).
# * **H3 ✘ Solar, opposite direction!** We expected solar homes to show *lower* grid bills, but they show **higher** ones (222 vs 95). Solar owners are mostly large, wealthy, AC-owning households. This is **confounding**: solar does not raise use, but solar owners differ in other ways. The billed kWh may also record gross import rather than net use.
# * **H4 ✔ Geyser:** an electric geyser goes with about 85% higher use (168 vs 91 kWh).
# * **H5 ✔ Household size:** bigger families use more *in total* (ρ = +0.27) but **less per person** (ρ = −0.30), because the fridge, TV and lights are shared ("economies of scale").
# * **H6 ✔ Home business:** a small but real increase.
#
# **Why this matters for modelling.** H3 shows that **looking at one feature at a time can mislead**. We need a *multivariable* model that judges each feature *while holding the others fixed*. EBM does exactly this, and it shows each feature's effect separately, so in Notebook 06 we can check whether solar's effect turns negative once wealth and appliances are accounted for.


# %%
fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
sns.boxplot(x=hh.socio_economic_class, y=hh.kwh, order=list("EDCBA"), showfliers=False, ax=ax[0], color="tab:olive"); ax[0].set_title("H2: kWh by socio-economic class")
g = hh.groupby(hh.household_members.clip(upper=8)).agg(total=("kwh", "median"))
g["per_person"] = (hh.kwh / hh.household_members).groupby(hh.household_members.clip(upper=8)).median()
g.total.plot(ax=ax[1], marker="o", label="total kWh"); ax1b = ax[1].twinx(); g.per_person.plot(ax=ax1b, marker="s", color="tab:red", label="kWh per person")
ax[1].set_title("H5: household size (8 = 8+)"); ax[1].legend(loc="upper left"); ax1b.legend(loc="upper right")
sns.boxplot(x=hh.n_acs.clip(upper=3), y=hh.kwh, showfliers=False, ax=ax[2], color="tab:red"); ax[2].set_title("H1: kWh by number of ACs (3 = 3+)")
savefig("hypotheses")

# %% [markdown]
# ## 6. Are some features telling the same story? (multicollinearity)
# If two features carry the same information (e.g. *number of fans* and *fan hours*):
# * linear models get unstable coefficients, and
# * explanations split the credit between them, which makes them harder to read.
#
# We check the **Spearman correlation matrix** and the **Variance Inflation Factor (VIF)**. A VIF above about 10 means a feature is almost fully explained by the others.

# %%
corr = hh[num_feats].corr(method="spearman")
fig, ax = plt.subplots(figsize=(15, 12))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True, fmt=".1f", annot_kws={"size": 7}, ax=ax)
ax.set_title("Spearman correlation between numeric features")
savefig("feature_correlation")
pairs = corr.where(~mask).stack().rename("rho").reset_index().query("abs(rho) > 0.6").sort_values("rho", key=abs, ascending=False)
pairs

# %% [markdown]
# **Observation.** Only three pairs are strongly correlated:
# * *n_acs* vs *ac_hours_week* (0.83)
# * *n_bulbs* vs *n_rooms* (0.72)
# * *n_bulbs* vs *n_fans* (0.60)

# %%
Xv = hh[num_feats].fillna(hh[num_feats].median())
Xv = (Xv - Xv.mean()) / Xv.std()
Xv["const"] = 1
vif = pd.Series([variance_inflation_factor(Xv.values, i) for i in range(len(num_feats))], index=num_feats, name="VIF").sort_values(ascending=False)
vif.round(2).to_frame()

# %% [markdown]
# **Observation.** **All VIFs are below 3**, far under the usual warning level of 5–10. The correlated pairs still carry *different* information: owning an AC is not the same as running it for 50 hours.
#
# **Decision.** **No features are dropped for multicollinearity.** For the Ridge baseline, the L2 penalty already handles mild correlation.


# %% [markdown]
# ## 7. Interactions: does one feature change the effect of another?
# Example: does an AC add the same kWh for a poor and a rich household? If not, a model needs **interaction terms**. EBM can learn pairwise interactions, and the number of interactions will be tuned.

# %%
pv = hh.assign(ac=np.where(hh.n_acs > 0, "has AC", "no AC")).pivot_table(index="socio_economic_class", columns="ac", values="kwh", aggfunc="median").loc[list("EDCBA")]
pv["AC adds (kWh)"] = pv["has AC"] - pv["no AC"]
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
sns.heatmap(pv[["no AC", "has AC"]], annot=True, fmt=".0f", cmap="YlOrRd", ax=ax[0]); ax[0].set_title("Median kWh: class × AC")
pv["AC adds (kWh)"].plot.bar(ax=ax[1], color="tab:red"); ax[1].set_title("Extra kWh from having an AC, by class")
savefig("interaction_ac_class")
pv.round(1)

# **Observation.** An AC adds about **60 kWh in class E but about 120 kWh in classes A–D**. Richer homes run their ACs longer or have bigger ones. *The effect of one feature depends on another*: this is an **interaction**.
#
# **Decision.** The main model should be able to learn **pairwise interactions**. EBM ("GA²M") adds a small number of automatically detected pairs, and each pair can still be drawn as a heatmap, so it stays explainable. The number of interactions will be tuned in Notebook 04.

# %% [markdown]
# ## Summary of decisions from Notebook 02
# | Finding | Evidence | Decision |
# |---|---|---|
# | Split by household is clean and representative | 0 overlap, KS on household means | Lock the test set until NB05 |
# | Many weak-to-moderate signals, none dominant (max ρ ≈ 0.51) | Spearman + MI, Holm | A multivariable model is needed |
# | Non-linear, threshold-like shapes | binned plots | Use non-linear models; EBM shows the shapes |
# | AC (r = 0.68), class, geyser, house type matter most | Mann–Whitney, Kruskal–Wallis ε² | Keep them; check later that the model agrees |
# | Solar looks "positive" because of confounding | H3 | Multivariable model + check EBM's solar effect in NB06 |
# | Weak features: elders, hours at home, water pump, business | ρ, MI ≈ 0 | **Ablation test** in NB03 |
# | No harmful multicollinearity (all VIF < 3) | VIF | Keep all features |
# | AC effect depends on class | interaction heatmap | Allow pairwise interactions (EBM GA²M) |
#
# **Next step → Notebook 03:** preprocessing experiments, where each choice is decided by cross-validation:
# target transform, outlier rule, imputation method and feature subset.
