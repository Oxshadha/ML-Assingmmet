# %% [markdown]
# # 07 · Explainable AI: What Has the Model Learned, and Is It Physically Sensible?
#
# A utility can only act on a model it can **justify**: *"we flagged your home because…"*. We explain the AC detector in several independent ways and check whether they agree with each other **and with the physics of how an AC runs**.
#
# | Method | Type | Question it answers |
# |---|---|---|
# | EBM term importance & shape functions | glass-box, exact | which signals matter, and what shape each effect has |
# | EBM interactions | glass-box, exact | which pairs of signals work together |
# | EBM local explanations | exact, per home | why *this* home got *this* probability |
# | SHAP (TreeExplainer) on XGBoost | post-hoc, black box | does an independent model rely on the same signals? |
# | LIME on EBM | post-hoc, local surrogate | does an approximate method recover the exact answer? |
# | Permutation importance (test homes) | model-agnostic | how much accuracy is lost when a signal is scrambled? |
#
# **How to read EBM scores.** EBM works in **log-odds**: each feature adds or subtracts points, and the total becomes a probability. A score of +1 multiplies the odds of "has an AC" by e¹ ≈ 2.7, and −1 divides them by 2.7.

# %%
import sys, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib, shap
from sklearn.inspection import permutation_importance
from lime.lime_tabular import LimeTabularExplainer

from src.config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, GROUP
from src.build_dataset import DATASET_FILE
from src.features import MODEL_FEATURES
from src.data import load_readings

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 180, "display.max_columns", 30)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"07_{name}.png", dpi=120, bbox_inches="tight"); plt.show()

D = pd.read_csv(DATASET_FILE)
TR, TE = D[D.split == "train"].set_index(GROUP), D[D.split == "test"].set_index(GROUP)
meta = json.loads((MODELS_DIR / "metadata.json").read_text())
ebm, xgb = joblib.load(MODELS_DIR / "ebm.joblib"), joblib.load(MODELS_DIR / "xgboost.joblib")
Xtr, Xte, yte = TR[MODEL_FEATURES], TE[MODEL_FEATURES], TE.has_ac.astype(int).values
b0 = float(np.ravel(ebm.intercept_)[0])
print(f"EBM terms: {len(ebm.term_names_)} ({sum('&' in t for t in ebm.term_names_)} interactions) | intercept {b0:.2f} log-odds = {1 / (1 + np.exp(-b0)):.1%} base probability")

# %% [markdown]
# ## 1. Which signals matter most? (global, exact)

# %%
imp = pd.DataFrame({"term": ebm.term_names_, "importance": ebm.term_importances()}).sort_values("importance", ascending=False)
fig, ax = plt.subplots(figsize=(9, 8))
top = imp.head(20).iloc[::-1]
ax.barh(top.term, top.importance, color=["tab:orange" if "&" in t else "tab:blue" for t in top.term])
ax.set_xlabel("mean |contribution| (log-odds)"); ax.set_title("EBM term importance (orange = interaction)")
savefig("ebm_importance"); imp.head(12).round(3)

# %% [markdown]
# **Observation.**
# * The single most important term is **`nights_with_1h_run_share`**: how often the home has at least one hour of continuous load above 0.8 kW at night. It is twice as important as any other term.
# * Next come **evening load above 1 kW**, the daytime and cool-season night levels (used as *contrasts*, see below), **compressor-like switch-ons**, **power factor** and the **seasonal rise**.
# * The two interactions are minor. The model is essentially a **sum of single-signal curves**, which keeps it easy to read.


# %% [markdown]
# ## 2. The shape of each effect
# Each curve shows how much one signal pushes a home towards "AC" (above 0) or "no AC" (below 0), with ±2 standard deviations across EBM's 8 internal bagged models. A wide band means the effect is uncertain there (few homes).

# %%
def curve(name):
    i = ebm.term_names_.index(name); f = ebm.term_features_[i][0]
    sc, sd = ebm.term_scores_[i][1:-1], ebm.standard_deviations_[i][1:-1]
    edges = np.asarray(ebm.bins_[f][0], float)
    x = np.concatenate([[edges[0] - (edges[1] - edges[0] if len(edges) > 1 else 1)], edges])
    return x, sc, sd

mains = [t for t in imp.term if "&" not in t][:12]
fig, axes = plt.subplots(3, 4, figsize=(20, 12)); axes = axes.ravel()
for ax, name in zip(axes, mains):
    x, sc, sd = curve(name)
    ax.step(x, sc, where="post"); ax.fill_between(x, sc - 2 * sd, sc + 2 * sd, step="post", alpha=.2)
    hi = np.nanpercentile(Xtr[name], 98); ax.set_xlim(x[0], max(hi, x[1])); ax.axhline(0, color="k", lw=.7)
    ax.set_title(name, fontsize=10); ax.set_ylabel("log-odds towards AC")
savefig("ebm_shapes")

# %% [markdown]
# **Reading the curves (all directions checked against physics):**
# * **Nights with a ≥ 1 h run:** a steep jump as soon as a home has *any* such nights (0 → +0.5 log-odds), then a steady rise up to +1.0. **Regular long night runs are the AC fingerprint.**
# * **Longest run and average run length:** rise steadily from about 1.5 h. A kettle or iron never runs for hours, a compressor does.
# * **Switch-ons per night:** more compressor-like start-ups mean more likely an AC.
# * **Evening intervals above 1 kW:** saturating. A little evening heavy load already counts, more adds little.
# * **Seasonal rise (hot − cool night power):** negative or zero rise pushes *against* AC, a rise above ~0.05 kW pushes *towards* it. **Cooling follows the heat.**
# * **Power factor:** flat until ~0.95, then a sharp drop for homes whose heavy loads have a near-perfect power factor (≥ 0.98, i.e. resistive loads such as heaters and kettles). **Inductive compressor loads keep the power factor lower.**
# * **Daytime power and mean power:** *higher* values slightly **lower** P(AC) once the night features are known. This is the day–night contrast (tested below).
# * **Cool-season night power near 0:** a jump of +0.9 for the ~63 training homes with almost no night load at all (probably vacant or rarely occupied homes; their AC rate is the average 17.5%). All their other features are very low, which pushes them strongly towards "no AC". EBM's additive structure "corrects" this with one compensating term. This is a known quirk of additive models; it has no physical meaning, and the wide uncertainty band shows it rests on few homes.


# %% [markdown]
# ## 3. The interactions EBM chose
# Tuning allowed only **2 interactions** (NB05). Each heatmap shows the *extra* effect of a feature pair on top of their individual curves.

# %%
pairs = [i for i, t in enumerate(ebm.term_names_) if "&" in t]
fig, axes = plt.subplots(1, max(len(pairs), 1), figsize=(8 * max(len(pairs), 1), 5.5))
for ax, i in zip(np.atleast_1d(axes), pairs):
    f1, f2 = ebm.term_features_[i]; sc = ebm.term_scores_[i][1:-1, 1:-1]
    e1, e2 = ebm.bins_[f1][-1], ebm.bins_[f2][-1]
    lab = lambda e, n: [f"≤{v:.2g}" for v in e][:n] + [">"] * max(0, n - len(e))
    sns.heatmap(pd.DataFrame(sc, index=lab(e1, sc.shape[0]), columns=lab(e2, sc.shape[1])), cmap="RdBu_r", center=0, ax=ax)
    ax.set_ylabel(ebm.feature_names_in_[f1]); ax.set_xlabel(ebm.feature_names_in_[f2]); ax.set_title(ebm.term_names_[i])
savefig("ebm_interactions")

# %% [markdown]
# **Observation.** The two interaction heatmaps adjust the prediction by only small amounts in specific corners. They refine the main curves rather than change the story, which confirms that the AC signal is **mostly additive** (NB05's tuning chose only 2 pairs).


# %% [markdown]
# ## 4. Physics sanity checks
# A trustworthy detector must behave the way an AC physically behaves. We check the **direction** of key effects with a *what-if* on real test homes: change only one signal and watch the predicted probability.
#
# | Expectation | Physical reason |
# |---|---|
# | more nights with ≥ 1 h runs above 0.8 kW → higher AC probability | compressors run for long stretches at about 1 kW |
# | bigger rise of night power from cool to hot months → higher | cooling demand grows with heat |
# | lower power factor under load → higher | compressor motors are inductive |
# | higher *daytime* power alone → should **not** raise it much | NB02: ACs are used at night; daytime load is other appliances |

# %%
def what_if(feature, lo_q=.1, hi_q=.9):
    lo, hi = np.nanquantile(Xtr[feature], [lo_q, hi_q])
    p_lo = ebm.predict_proba(Xte.assign(**{feature: lo}))[:, 1]; p_hi = ebm.predict_proba(Xte.assign(**{feature: hi}))[:, 1]
    return {"feature": feature, "low value (p10)": lo, "high value (p90)": hi, "mean P(AC) at low": p_lo.mean(),
            "mean P(AC) at high": p_hi.mean(), "change (percentage points)": 100 * (p_hi - p_lo).mean()}
pd.DataFrame([what_if(f) for f in ["nights_with_1h_run_share", "night_share_gt1kw", "night_hot_minus_cool", "pf_loaded", "night_switch_on_per_night", "day_kw", "mean_kw"]]).set_index("feature").round(3)

# %% [markdown]
# **Observation (what-if on 282 real test homes).** Every physical expectation holds:
# * more nights with long runs: **+7.5 pp** P(AC)
# * compressor switch-ons: **+2.9 pp**
# * night share above 1 kW: **+2.3 pp**
# * seasonal rise: **+2.0 pp**
# * **higher power factor: −3.7 pp**
# * more **daytime** power **lowers** P(AC) (−4.2 pp), and so does overall mean power (−1.7 pp), once the night pattern is known.
#
# The model behaves like a domain expert would expect.


# %% [markdown]
# **Is `day_kw` a hidden solar shortcut?** Higher daytime power *lowers* P(AC). Solar homes import little in the daytime, and many of them have ACs (NB02), so this could secretly encode solar. Two tests: (1) the same what-if on **non-solar homes only**; (2) cross-validated accuracy **with and without `day_kw`**.

# %%
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from src import models as M
from src.evaluation import corrected_ttest
Xn = Xte[TE.exports_solar == 0]; lo, hi = np.nanquantile(Xtr.day_kw, [.1, .9])
print(f"non-solar test homes: day_kw p10→p90 changes P(AC) by {100 * (ebm.predict_proba(Xn.assign(day_kw=hi))[:, 1] - ebm.predict_proba(Xn.assign(day_kw=lo))[:, 1]).mean():+.2f} pp")
ytr = TR.has_ac.astype(int).values; ns = (TR.exports_solar == 0).values; rows = []
for rep in range(3):
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=rep).split(Xtr, ytr):
        for nm, cols in [("all 22", MODEL_FEATURES), ("without day_kw", [c for c in MODEL_FEATURES if c != "day_kw"])]:
            pp = M.make_ebm(**meta["best_params"]["ebm"]).fit(Xtr.iloc[tr][cols], ytr[tr]).predict_proba(Xtr.iloc[va][cols])[:, 1]
            rows.append({"set": nm, "all homes": roc_auc_score(ytr[va], pp), "non-solar": roc_auc_score(ytr[va][ns[va]], pp[ns[va]])})
dk = pd.DataFrame(rows); a, b = dk[dk.set == "without day_kw"].reset_index(), dk[dk.set == "all 22"].reset_index()
for c in ["all homes", "non-solar"]:
    print(f"CV ROC-AUC {c}: all 22 {b[c].mean():.4f} | without day_kw {a[c].mean():.4f} | p = {corrected_ttest(a[c], b[c], len(ytr) * .8, len(ytr) * .2)[1]:.3f}")

# %% [markdown]
# **Observation.** The daytime effect is **just as strong in non-solar homes** (−3.9 pp), so it is **not** a solar shortcut. Removing `day_kw` changes cross-validated accuracy by only −0.004 (p > 0.3).
#
# The effect is a genuine **"explaining away"** pattern. For the same night-time load, a home that is *also* busy all day looks like a general heavy user (many appliances, people at home). A home whose load rises **only at night** looks like night cooling. The model uses the *contrast* between day and night, which is exactly the AC signature found in NB02. **Decision: keep `day_kw`.**



# %% [markdown]
# ## 5. Local explanations: why was *this* home flagged (or not)?
# Four real test homes: a found AC, a missed AC, a false alarm and a correctly cleared home. Each is shown with its **actual average day** (left) and **EBM's exact explanation** (right). The bars add up exactly to the home's log-odds.

# %%
p = ebm.predict_proba(Xte)[:, 1]; t = meta["thresholds"]["ebm"]["balanced"]
outcome = np.select([(yte == 1) & (p >= t), (yte == 1) & (p < t), (yte == 0) & (p >= t)], ["found AC", "missed AC", "false alarm"], "cleared (no AC)")
picks = {o: TE.index[outcome == o][np.argmax(np.where(outcome == o, np.abs(p - t), -1)[outcome == o])] for o in ["found AC", "missed AC", "false alarm", "cleared (no AC)"]}
R = load_readings(("household_ID", "ts", "kw"), households=list(picks.values())); R = R[R.kw <= 15]
fig, axes = plt.subplots(4, 2, figsize=(18, 20), gridspec_kw={"width_ratios": [1, 1.4]})
for row, (o, hid) in zip(axes, picks.items()):
    prof = R[R[GROUP] == hid].groupby(R.ts.dt.hour).kw.mean()
    row[0].plot(prof.index, prof.values, marker="o"); row[0].set_xticks(range(0, 24, 3)); row[0].set_ylabel("mean kW")
    row[0].set_title(f"{o}: home {hid}, average day")
    x1 = Xte.loc[[hid]]; contrib = ebm.eval_terms(x1)[0]
    e = pd.Series(contrib, index=ebm.term_names_).sort_values(key=np.abs, ascending=False).head(8).iloc[::-1]
    row[1].barh(e.index, e.values, color=np.where(e.values > 0, "tab:red", "tab:blue")); row[1].axvline(0, color="k", lw=.7)
    row[1].set_title(f"P(AC) = {ebm.predict_proba(x1)[0, 1]:.2f}  (base {b0:+.2f} + Σ terms {contrib.sum():+.2f} log-odds)")
savefig("local_examples")
chk = [abs(b0 + ebm.eval_terms(Xte.iloc[[i]])[0].sum() - np.log(p[i] / (1 - p[i]))) for i in range(len(Xte))]
print(f"additivity check on all {len(Xte)} test homes: max |intercept + Σ terms − logit(P)| = {max(chk):.2e}")

# %% [markdown]
# **Observation.**
# * **Found AC:** a classic night-cooling curve (rising from 6 pm, high all night). Its explanation is dominated by long night runs and evening load above 1 kW.
# * **Missed AC:** a flat, low curve. The owner barely uses the AC (NB06), so there is nothing for any model to see.
# * **False alarm:** a clear night bump with long runs. The explanation shows *why* it looks like an AC; per NB06, some of these homes reported an AC in a later survey wave.
# * **Cleared home:** flat and low, and every term pushes towards "no AC".
# * **Additivity is exact** (max error 2×10⁻¹⁵ over all test homes). The explanation shown in the app *is* the model's calculation, not an approximation.


# %% [markdown]
# ## 6. SHAP on the black-box XGBoost: does it rely on the same signals?

# %%
sv = shap.TreeExplainer(xgb).shap_values(Xte)
shap_imp = pd.Series(np.abs(sv).mean(0), index=MODEL_FEATURES).sort_values(ascending=False)
fig, ax = plt.subplots(1, 2, figsize=(19, 7))
shap_imp.head(12).iloc[::-1].plot.barh(ax=ax[0], color="tab:green"); ax[0].set_title("XGBoost: mean |SHAP| (log-odds)")
plt.sca(ax[1]); shap.summary_plot(sv, Xte, max_display=12, show=False, plot_size=None); ax[1].set_title("SHAP beeswarm (red = high feature value)")
savefig("shap_xgboost")

# %% [markdown]
# **Observation.** For the independent black-box XGBoost, SHAP ranks **`nights_with_1h_run_share` first** as well, followed by the longest night run and switch-ons per night: the same *compressor-behaviour* family. The beeswarm shows the same directions as EBM's curves (high run values push towards AC).


# %% [markdown]
# ## 7. Permutation importance on the test homes
# Shuffle one signal across the test homes and measure **how much ROC-AUC drops**. Repeated 20 times.

# %%
pi = permutation_importance(ebm, Xte, yte, scoring="roc_auc", n_repeats=20, random_state=0, n_jobs=-1)
perm = pd.DataFrame({"feature": MODEL_FEATURES, "AUC drop": pi.importances_mean, "sd": pi.importances_std}).sort_values("AUC drop", ascending=False)
fig, ax = plt.subplots(figsize=(9, 6.5)); q = perm.head(12).iloc[::-1]
ax.barh(q.feature, q["AUC drop"], xerr=q.sd, color="tab:red"); ax.set_xlabel("drop in test ROC-AUC when shuffled"); ax.set_title("Permutation importance: EBM on test homes")
savefig("permutation"); perm.head(10).round(4)

# %% [markdown]
# **Observation.**
# * Shuffling **any single** feature lowers test ROC-AUC by **less than 0.01**. The top drop is again `nights_with_1h_run_share` (with the evening features close behind).
# * The drops are small because of **redundancy**: when one night feature is scrambled, its siblings (other run-length and night-level features) still carry the information. That makes the model robust to one noisy signal.


# %% [markdown]
# ## 8. LIME: can an approximate method recover EBM's exact explanation?

# %%
med = Xtr.median()
lime = LimeTabularExplainer(Xtr.fillna(med).values, feature_names=MODEL_FEATURES, class_names=["no AC", "AC"], mode="classification",
                            discretize_continuous=True, random_state=0)
predict_fn = lambda a: ebm.predict_proba(pd.DataFrame(a, columns=MODEL_FEATURES))
overlap = []
for i in np.random.default_rng(1).choice(len(Xte), 40, replace=False):
    ex = lime.explain_instance(Xte.iloc[i].fillna(med).values, predict_fn, num_features=5, num_samples=3000)
    lime_top = {MODEL_FEATURES[k] for k, _ in ex.as_map()[1]}
    ebm_top = set(pd.Series(ebm.eval_terms(Xte.iloc[[i]])[0], index=ebm.term_names_).loc[lambda s: ~s.index.str.contains("&")].abs().nlargest(5).index)
    overlap.append(len(lime_top & ebm_top) / 5)
    if len(overlap) == 1:
        ex.as_pyplot_figure(); plt.title("LIME explanation for one test home"); savefig("lime_example")
print(f"LIME vs EBM exact: average overlap of the top-5 signals = {np.mean(overlap):.0%} (40 test homes)")

# %% [markdown]
# **Observation.** LIME recovers only about **half (52%) of EBM's true top-5 signals** per home. Its random sampling and discretisation make it an *approximation*.
#
# **Why this matters:** with a black-box model we would have to trust approximate explainers like LIME. With EBM we can show the **exact** reasons, and use LIME and SHAP only as cross-checks.


# %% [markdown]
# ## 9. Do the methods agree?

# %%
ebm_main = imp[~imp.term.str.contains("&")].set_index("term").importance
comp = pd.DataFrame({"EBM importance": ebm_main, "SHAP (XGBoost)": shap_imp, "Permutation (EBM, test)": perm.set_index("feature")["AUC drop"]}).dropna()
rc = comp.corr(method="spearman")
fig, ax = plt.subplots(figsize=(7, 5.5)); sns.heatmap(rc, annot=True, fmt=".2f", cmap="Greens", vmin=0, vmax=1, ax=ax); ax.set_title("Rank agreement between methods")
savefig("method_agreement"); comp.rank(ascending=False).sort_values("EBM importance").head(10)

# %% [markdown]
# **Why do the full rankings agree only weakly?** Many features are near-substitutes (NB04: the night-power, run-length and evening families). When signals are redundant, each method spreads the credit differently among them, and permutation importance is small for each one, because scrambling one feature is compensated by its siblings. The fair comparison is at the level of **signal families**: we add up each method's importance per family.

# %%
FAMILY = {"overall level": ["mean_kw", "std_kw", "p95_kw", "p99_kw"],
          "night level": ["night_kw", "night_share_gt1kw", "night_share_gt1_5kw", "night_excess_kw", "night_base_kw"],
          "compressor behaviour": ["night_run_mean_h", "night_run_max_h", "nights_with_1h_run_share", "night_switch_on_per_night"],
          "evening": ["evening_kw", "evening_share_gt1kw", "evening_share_gt1_5kw", "evening_ramp_kw"],
          "season": ["night_kw_hot", "night_kw_cool", "night_hot_minus_cool"], "power factor": ["pf_loaded"], "daytime": ["day_kw"]}
fam = pd.DataFrame({fam_name: comp.loc[[c for c in cols if c in comp.index]].clip(lower=0).sum() for fam_name, cols in FAMILY.items()}).T
fam_share = fam / fam.sum()
fig, ax = plt.subplots(figsize=(11, 4.8)); fam_share.plot.bar(ax=ax); ax.set_ylabel("share of total importance"); ax.set_title("Importance by signal family")
plt.xticks(rotation=20); savefig("family_importance")
print("Spearman rank agreement between methods, by family:"); print(fam_share.corr(method="spearman").round(2))
fam_share.round(3)

# %% [markdown]
# **Observation.**
# * At the level of signal families, the methods tell **the same story**. **Compressor behaviour** (long night runs, switch-ons) and **evening/night load** carry most of the importance in EBM, SHAP-on-XGBoost *and* permutation importance. Overall consumption level and daytime power matter much less.
# * All methods agree on the single most important feature: **`nights_with_1h_run_share`**, the share of nights with at least one hour of continuous load above 0.8 kW. That is the physical fingerprint of an AC compressor cooling a bedroom.



# %%
comp.round(4).to_csv(REPORTS_DIR / "xai_importance_comparison.csv")

# ## Summary of the explainability analysis
# | Question | Finding |
# |---|---|
# | What reveals an AC? | **Long continuous night loads above 0.8 kW** (the compressor fingerprint), evening heavy load, switch-ons, the seasonal rise, and lower power factor |
# | Do the effects match physics? | yes: every what-if direction is as expected (+7.5 pp for long night runs, −3.7 pp for a high power factor, …) |
# | Is `day_kw` a solar shortcut? | no: same effect in non-solar homes; it is a day-vs-night contrast |
# | Quirks | one compensating term for near-vacant homes (documented above) |
# | Are the explanations exact? | yes: additive to 10⁻¹⁵ |
# | Do other methods agree? | same #1 feature; at the family level EBM vs SHAP ρ = 0.86, EBM vs permutation ρ = 0.89 |
# | Approximate explainers | LIME recovers only 52% of the exact top-5, which supports the glass-box choice |
#
# **Conclusion:** the detector relies on the **physical signature of an air conditioner**, not on solar panels or overall consumption, and every prediction can be explained exactly. That is what makes it usable by a utility.
#
# **Next → Notebook 08:** real-world value. How much of each home's bill is AC use (kWh and LKR), and what does that mean for the national evening peak?
