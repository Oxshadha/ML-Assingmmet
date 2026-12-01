"""Smart-meter AC detector for Sri Lankan homes: web app + project dashboard.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.predict import MIN_DAYS, RECOMMENDED_DAYS, analyse_readings, artifacts, prepare_readings, thresholds

st.set_page_config(page_title="Smart-Meter AC Detector · Sri Lanka", page_icon="❄️", layout="wide")
FIG = ROOT / "reports" / "figures"
REP = ROOT / "reports"
GITHUB = "https://github.com/Oxshadha/ML-Assingmmet"


@st.cache_data
def demo():
    return pd.read_parquet(ROOT / "data" / "demo" / "demo_readings.parquet"), json.loads((ROOT / "data" / "demo" / "demo_homes.json").read_text())


@st.cache_data
def all_meters():
    f = pd.read_csv(ROOT / "data" / "processed" / "smart_meter_ac_features.csv").set_index("household_ID")
    e = pd.read_csv(REP / "household_ac_estimates.csv").set_index("household_ID")
    return f.join(e[["p_ac", "ac_kwh_day", "total_kwh_day", "peak_kw", "peak_ac_kw"]])


@st.cache_data
def run_analysis(readings: pd.DataFrame, op: str) -> dict:
    return analyse_readings(readings, op)


def gauge(p: float, t: float):
    fig = go.Figure(go.Indicator(mode="gauge+number", value=100 * p, number={"suffix": "%"},
                                 gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#d1495b" if p >= t else "#2e86ab"},
                                        "threshold": {"line": {"color": "black", "width": 3}, "value": 100 * t}}))
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=10, b=0))
    return fig


st.title("❄️ Smart-Meter AC Detector for Sri Lankan Homes")
st.caption("Detects whether a home runs an air conditioner from its 15-minute smart-meter readings, explains why, "
           "and estimates what the AC costs, using an Explainable Boosting Machine trained on LECO smart meters (RECON-SL).")
tab_home, tab_util, tab_dash, tab_about = st.tabs(["🔍 Check a home", "🏙️ Utility view", "📊 Project dashboard", "ℹ️ About"])

# ------------------------------------------------------------------ check a home
with tab_home:
    left, right = st.columns([1, 2])
    with left:
        src_choice = st.radio("Readings", ["Demo meter", "Upload CSV"], horizontal=True)
        readings, truth = None, None
        if src_choice == "Demo meter":
            r, homes = demo()
            labels = {f"{h['name']} · {h['group']}": h for h in homes}
            h = labels[st.selectbox("Choose a meter", list(labels))]
            readings = prepare_readings(r[r.household_ID == h["household_ID"]], h["name"])
            truth = h["survey_has_ac"]
        else:
            st.markdown("CSV with columns **`ts`** (timestamp) and **`kw`** (15-minute average import kW); optional `pf`, `kw_export`.")
            up = st.file_uploader("15-minute readings", type="csv")
            if up is not None:
                try:
                    readings = prepare_readings(pd.read_csv(up), "uploaded meter")
                except ValueError as e:
                    st.error(str(e))
        op = st.radio("Operating point", ["balanced", "high_precision"], format_func=lambda s: {"balanced": "Balanced (best F1)", "high_precision": "High precision (fewer false alarms)"}[s])
    if readings is not None:
        try:
            res = run_analysis(readings, op)
        except ValueError as e:
            st.error(str(e)); st.stop()
        with left:
            st.plotly_chart(gauge(res["probability_ac"], res["threshold"]), use_container_width=True)
            verdict = "runs an AC" if res["uses_ac"] else "does not appear to run an AC"
            (st.error if res["uses_ac"] else st.success)(f"**This home {verdict}.**  P(AC) = {res['probability_ac']:.0%} (threshold {res['threshold']:.0%})")
            if truth is not None:
                st.caption(f"Survey answer for this home: {'owns an AC' if truth else 'no AC'}")
            dq = {"good": "✅", "limited": "⚠️", "too little": "❌"}[res["data_quality"]]
            st.caption(f"{dq} Based on {res['days_used']} complete days. At least {MIN_DAYS} days are needed; {RECOMMENDED_DAYS}+ is recommended.")
        with right:
            prof = pd.DataFrame({"hour": range(24), "all days": res["profile"]["all"], "hot months (Mar–May)": res["profile"]["hot_months"]})
            fig = go.Figure()
            for c in ["all days", "hot months (Mar–May)"]:
                fig.add_trace(go.Scatter(x=prof.hour, y=prof[c], mode="lines+markers", name=c))
            fig.add_vrect(x0=22, x1=23.5, fillcolor="grey", opacity=.12, line_width=0); fig.add_vrect(x0=0, x1=5, fillcolor="grey", opacity=.12, line_width=0)
            fig.update_layout(title="Average day (shaded: night 10 pm – 5 am)", xaxis_title="hour", yaxis_title="kW", height=320, margin=dict(t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)
            e = pd.DataFrame(res["explanation"]).head(10).iloc[::-1]
            fig = go.Figure(go.Bar(x=e.contribution, y=e.signal, orientation="h", marker_color=np.where(e.contribution > 0, "#d1495b", "#2e86ab"),
                                   text=[f"{v:+.2f}" for v in e.contribution], textposition="outside"))
            fig.update_layout(title="Why? Exact model explanation (red = towards AC, blue = against)", xaxis_title="effect on log-odds", height=400, margin=dict(t=40, b=10, l=10))
            st.plotly_chart(fig, use_container_width=True)
            st.caption(f"Start from the base rate ({res['intercept']:+.2f} log-odds); the bars add up exactly to this home's prediction.")
        en = res["energy"]
        st.subheader("What the AC costs")
        c = st.columns(4)
        c[0].metric("Monthly use", f"{en['kwh_month']:.0f} kWh")
        c[1].metric("Estimated AC use", f"{en['ac_kwh_month_est']:.0f} kWh/month", f"≈ {en['ac_hours_week_est']:.0f} h/week")
        c[2].metric("Monthly bill", f"Rs {en['bill_lkr']:,.0f}")
        c[3].metric("Estimated AC cost", f"Rs {en['ac_cost_lkr']:,.0f}", f"{100 * en['ac_cost_lkr'] / max(en['bill_lkr'], 1):.0f}% of bill")
        if en["crosses_180_due_to_ac"]:
            st.warning("⚠️ The AC pushes this home over the **180 kWh tariff cliff**: above it, every unit costs Rs 100 and the fixed charge is Rs 2,500. "
                       "Raising the thermostat or using the AC fewer hours could bring the home back to the cheaper schedule.")
        st.caption(f"{en['tariff']}; taxes excluded. The AC energy is an estimate from long evening/night runs (validated against survey hours, ρ = 0.46).")

# ------------------------------------------------------------------ utility view
with tab_util:
    M = all_meters().dropna(subset=["p_ac"])
    t = st.slider("Flag homes with P(AC) at least", 0.050, 0.950, float(round(thresholds()["balanced"], 3)), 0.005, format="%.3f")
    fl = M[M.p_ac >= t]
    c = st.columns(4)
    c[0].metric("Smart meters analysed", f"{len(M):,}")
    c[1].metric("Flagged as AC users", f"{len(fl):,}", f"{len(fl) / len(M):.0%}")
    c[2].metric("Share of 18:30–22:30 demand", f"{fl.peak_kw.sum() / M.peak_kw.sum():.0%}")
    c[3].metric("Estimated AC homes (Σ probabilities)", f"{M.p_ac.sum():,.0f}")
    test = pd.read_csv(REP / "test_metrics.csv", index_col=0)
    st.caption("Precision/recall on the 282 locked test homes at the default threshold: "
               f"precision {test.loc['EBM (main)', 'precision'].split()[0]}, recall {test.loc['EBM (main)', 'recall'].split()[0]}.")
    fig = go.Figure(go.Histogram(x=M.p_ac, nbinsx=40)); fig.add_vline(x=t, line_dash="dash")
    fig.update_layout(title="Predicted AC probability across all meters", xaxis_title="P(AC)", height=320)
    st.plotly_chart(fig, use_container_width=True)
    show = fl.sort_values("p_ac", ascending=False)[["p_ac", "total_kwh_day", "ac_kwh_day", "peak_kw", "n_days"]].rename(columns={
        "p_ac": "P(AC)", "total_kwh_day": "kWh/day", "ac_kwh_day": "est. AC kWh/day", "peak_kw": "peak-hour kW", "n_days": "days of data"})
    st.dataframe(show.round(3), use_container_width=True, height=350)
    st.download_button("Download flagged homes (CSV)", show.round(4).to_csv().encode(), "flagged_ac_homes.csv")

# ------------------------------------------------------------------ project dashboard
with tab_dash:
    st.header("How this model was built: every step backed by evidence")
    st.markdown(f"All notebooks: [{GITHUB}/tree/main/notebooks]({GITHUB}/tree/main/notebooks)")
    test = pd.read_csv(REP / "test_metrics.csv", index_col=0)
    c = st.columns(6)
    for col, k in zip(c, ["ROC-AUC", "PR-AUC", "F1", "MCC", "precision", "recall"]):
        col.metric(f"Test {k}", test.loc["EBM (main)", k].split()[0])
    st.caption("EBM on 282 locked test homes (46 with an AC). On non-solar homes ROC-AUC = 0.883 (no solar shortcut).")
    steps = pd.DataFrame([
        ("01 Data understanding", "45.6 M readings from 2,938 meters; 1,431 surveyed", "label = AC ownership (wave 1); labels stable (κ = 0.80); gaps are network-wide"),
        ("02 EDA & hypothesis tests", "AC homes draw 0.5–0.75 kW all night in hot months", "focus on night/evening; solar is a confounder (54% vs 6%)"),
        ("03 Preprocessing experiments", "completeness and spike rules make no difference; 14 days → AUC 0.80–0.84", "≥ 90 readings/day, drop > 15 kW, use all history"),
        ("04 Feature engineering", "behavioural night features; solar features add nothing", "22 solar-robust features (AUC 0.886 vs 0.796 baseline, p = 0.001)"),
        ("05 Model selection", "EBM 0.908 ≈ XGBoost ≈ voting ≈ stacking; best calibrated", "EBM chosen; no class weighting; Optuna-tuned"),
        ("06 Test evaluation", "ROC-AUC 0.907, PR-AUC 0.750; misses are barely used ACs", "balanced threshold 0.385 chosen on training data"),
        ("07 Explainable AI", "#1 signal: nights with ≥ 1 h continuous load (compressor)", "physics checks pass; SHAP/permutation agree (ρ ≈ 0.86–0.89)"),
        ("08 Real-world value", "AC ≈ Rs 6,300/month (35% of bill); flagged homes = 58% of peak", "decision support for utilities and households"),
    ], columns=["Notebook", "Key evidence", "Decision"])
    st.dataframe(steps, use_container_width=True, hide_index=True)
    figs = [("02_daily_profiles.png", "AC fingerprint: AC homes stay high all night in hot months"),
            ("02_solar_trap.png", "The solar trap: why night ÷ day ratios mislead"),
            ("04_incremental_groups.png", "Each feature family's added value"),
            ("04_solar_shortcut.png", "Shortcut check: accuracy on solar vs non-solar homes"),
            ("05_final_comparison.png", "Model comparison (5-fold × 3 CV)"),
            ("06_curves.png", "ROC, precision–recall and calibration on test homes"),
            ("06_error_profiles.png", "What the mistakes look like"),
            ("07_ebm_shapes.png", "What EBM learned: one curve per signal"),
            ("07_family_importance.png", "Do EBM, SHAP and permutation importance agree?"),
            ("08_bill_impact.png", "What ACs cost and the 180 kWh cliff")]
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for col, (f, cap) in zip(cols, figs[i:i + 2]):
            if (FIG / f).exists():
                col.image(str(FIG / f), caption=cap, use_column_width=True)
    with st.expander("Model comparison table (cross-validation)"):
        st.dataframe(pd.read_csv(REP / "model_selection_cv.csv", index_col=0).round(3), use_container_width=True)
    with st.expander("All test metrics with 95% confidence intervals"):
        st.dataframe(test, use_container_width=True)

# ------------------------------------------------------------------ about
with tab_about:
    meta = artifacts()["meta"]
    st.markdown(f"""
**Problem.** Air conditioners drive Sri Lanka's evening and night electricity peak. Utilities don't know which homes run them without expensive surveys. This tool detects AC use from 15-minute smart-meter data, which LECO already collects.

**Data.** RECON-SL: Residential Electricity Consumption Dataset for Sri Lanka (LIRNEasia et al., IEEE DataPort 2025, CC BY 4.0). 45.6 M readings from 2,938 LECO smart meters (Oct 2023 – Dec 2024), with AC ownership labels from the household survey for {meta['train_homes'] + meta['test_homes']} homes.

**Model.** Explainable Boosting Machine (glass-box GA²M), tuned with Optuna, on 22 load-signature features. It was chosen over logistic regression, a decision tree, SVM, k-NN, Random Forest, XGBoost, voting and stacking after cross-validated, statistically tested comparisons.

**Bill.** PUCSL domestic tariff effective 11 May 2026 (30-day cycle, taxes excluded).

**Limitations.**
* Covers LECO smart-meter homes (richer, more often with solar, area-clustered).
* It detects AC *use*: rarely used ACs are missed.
* Accuracy for middle-income homes rests on few AC examples.
* The AC energy estimate is approximate.

Code and notebooks: {GITHUB}
""")
