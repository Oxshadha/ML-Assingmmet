"""Streamlit front end: Sri Lanka household electricity & bill predictor with explanations.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.predict import global_importance, load_artifacts, predict, shape_function

st.set_page_config(page_title="Sri Lanka Home Electricity Predictor", page_icon="⚡", layout="wide")

meta = load_artifacts()["metadata"]
cats, d = meta["categories"], meta["defaults"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
PRETTY = {
    "ac_hours_week": "AC usage", "n_acs": "Number of ACs", "n_fans": "Number of fans",
    "fan_hours_week": "Fan usage", "n_bulbs": "Number of bulbs", "lighting_kwh_week": "Lighting energy",
    "n_refrigerators": "Refrigerators", "n_tvs": "TVs", "n_computers": "Computers / laptops",
    "has_washing_machine": "Washing machine", "has_water_pump": "Water pump",
    "has_electric_cooktop": "Electric cooktop", "has_microwave_or_oven": "Microwave / oven",
    "has_electric_kettle": "Electric kettle", "uses_grid_for_cooking": "Cooking with electricity",
    "has_solar": "Rooftop solar", "home_business": "Business at home", "csc_area": "Location (LECO area)",
    "house_type": "House type", "tenure": "Ownership", "socio_economic_class": "Socio-economic class",
    "built_period": "Year built", "water_heating": "Water heating", "month": "Month (season)",
    "floor_area_sqft": "Floor area", "household_members": "Household size",
    "children_under_15": "Children (<15)", "elders_60_plus": "Elders (60+)",
    "avg_hours_at_home_week": "Time spent at home", "monthly_expenditure_lkr": "Monthly spending",
    "n_rooms": "Number of rooms",
}


def pretty(term: str) -> str:
    return " × ".join(PRETTY.get(t.strip(), t.strip()) for t in term.split("&"))


def idx(options, value):
    return options.index(value) if value in options else 0


# ------------------------------------------------------------------ sidebar inputs
st.sidebar.title("🏠 Your household")
with st.sidebar.expander("📍 Location & house", expanded=True):
    csc_area = st.selectbox("LECO area", cats["csc_area"], index=idx(cats["csc_area"], d["csc_area"]))
    house_type = st.selectbox("House type", cats["house_type"], index=idx(cats["house_type"], d["house_type"]))
    tenure = st.selectbox("Ownership", cats["tenure"], index=idx(cats["tenure"], d["tenure"]))
    built_period = st.selectbox("Built", cats["built_period"], index=idx(cats["built_period"], d["built_period"]))
    floor_area = st.number_input("Floor area (sq ft)", 100, 10000, int(d["floor_area_sqft"]), step=100)
    n_rooms = st.number_input("Rooms (incl. kitchen, bathrooms)", 1, 40, int(d["n_rooms"]))
with st.sidebar.expander("👨‍👩‍👧 People", expanded=True):
    members = st.number_input("Household members", 1, 20, int(d["household_members"]))
    children = st.number_input("Children under 15", 0, 15, 0)
    elders = st.number_input("Elders 60+", 0, 10, int(d["elders_60_plus"]))
    home_hours_day = st.slider("Average hours a member spends at home per day", 0, 24,
                               int(round(d["avg_hours_at_home_week"] / 7)))
    sec = st.select_slider("Socio-economic class (E = lowest, A = highest)", options=["E", "D", "C", "B", "A"],
                           value=d["socio_economic_class"])
    spend = st.number_input("Total household spending last month (Rs)", 5000, 500000,
                            int(d["monthly_expenditure_lkr"]), step=5000)
with st.sidebar.expander("❄️ Cooling", expanded=True):
    n_acs = st.number_input("Air conditioners", 0, 10, 0)
    ac_hours_day = st.slider("AC hours per day (all ACs together)", 0, 48, 0, disabled=n_acs == 0)
    n_fans = st.number_input("Fans", 0, 30, int(d["n_fans"]))
    fan_hours_day = st.slider("Fan hours per day (all fans together)", 0, 150, int(round(d["fan_hours_week"] / 7)))
with st.sidebar.expander("💡 Lighting & appliances"):
    n_bulbs = st.number_input("Bulbs", 0, 100, int(d["n_bulbs"]))
    bulb_w = st.selectbox("Most bulbs are", ["LED (~9 W)", "CFL (~15 W)", "Incandescent (~60 W)"])
    bulb_hours = st.slider("Hours a typical bulb is on per day", 0, 24, 3)
    fridges = st.number_input("Refrigerators", 0, 5, int(d["n_refrigerators"]))
    tvs = st.number_input("TVs", 0, 6, int(d["n_tvs"]))
    computers = st.number_input("Computers / laptops", 0, 10, int(d["n_computers"]))
    c1, c2 = st.columns(2)
    washing = c1.checkbox("Washing machine", value=bool(d["has_washing_machine"]))
    pump = c2.checkbox("Water pump")
    cooktop = c1.checkbox("Electric cooktop")
    microwave = c2.checkbox("Microwave / oven")
    kettle = c1.checkbox("Electric kettle")
    grid_cook = c2.checkbox("Cook with electricity")
with st.sidebar.expander("🔥 Water, solar & business"):
    water = st.selectbox("Bathing water heating", cats["water_heating"], index=idx(cats["water_heating"], d["water_heating"]))
    solar = st.checkbox("Rooftop solar panels")
    business = st.checkbox("Business run from home")
month = st.sidebar.selectbox("Month to predict", MONTHS, index=3)

watts = {"LED (~9 W)": 9, "CFL (~15 W)": 15, "Incandescent (~60 W)": 60}[bulb_w]
inputs = {
    "csc_area": csc_area, "house_type": house_type, "tenure": tenure, "socio_economic_class": sec,
    "built_period": built_period, "water_heating": water, "month": MONTHS.index(month) + 1,
    "floor_area_sqft": floor_area, "household_members": members, "children_under_15": children,
    "elders_60_plus": elders, "avg_hours_at_home_week": home_hours_day * 7, "monthly_expenditure_lkr": spend,
    "n_rooms": n_rooms, "n_acs": n_acs, "ac_hours_week": ac_hours_day * 7 if n_acs else 0,
    "n_fans": n_fans, "fan_hours_week": fan_hours_day * 7, "n_bulbs": n_bulbs,
    "lighting_kwh_week": n_bulbs * watts * bulb_hours * 7 / 1000, "n_refrigerators": fridges, "n_tvs": tvs,
    "n_computers": computers, "has_washing_machine": int(washing), "has_water_pump": int(pump),
    "has_electric_cooktop": int(cooktop), "has_microwave_or_oven": int(microwave),
    "has_electric_kettle": int(kettle), "uses_grid_for_cooking": int(grid_cook), "has_solar": int(solar),
    "home_business": int(business),
}

# ------------------------------------------------------------------ main page
st.title("⚡ Sri Lanka Household Electricity & Bill Predictor")
st.caption("Predicts monthly electricity use and the PUCSL domestic bill for homes in the LECO service area, "
           "and explains *why*, using an Explainable Boosting Machine trained on 4,000 real Sri Lankan households (RECON-SL).")

tab_pred, tab_whatif, tab_model, tab_perf, tab_about = st.tabs(
    ["🔮 Prediction", "🔁 What if?", "🧠 How the model thinks", "📊 Model performance", "ℹ️ About"])

res = predict(inputs)
with tab_pred:
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted use", f"{res['predicted_kwh']:.0f} kWh / month")
    c2.metric("Estimated bill", f"Rs {res['bill']['total_lkr']:,.0f}",
              help=f"{res['bill']['tariff']}: energy Rs {res['bill']['energy_charge_lkr']:,.0f} + "
                   f"fixed Rs {res['bill']['fixed_charge_lkr']:,.0f}. Taxes not included.")
    lo, hi = res["interval_kwh"]
    c3.metric("Likely range (80%)", f"{lo:.0f} – {hi:.0f} kWh",
              help="From an NGBoost model: 8 out of 10 similar homes fall inside this range.")
    st.info(f"**Bill range:** Rs {res['bill_range_lkr'][0]:,.0f} – Rs {res['bill_range_lkr'][1]:,.0f} "
            f"· **Tariff band:** {res['bill']['band']}. "
            "Crossing 60 or 180 kWh moves you to a more expensive tariff schedule.")

    st.subheader("Why this prediction?")
    contrib = pd.DataFrame(res["contributions"])
    top = contrib.head(10).iloc[::-1]
    fig = go.Figure(go.Bar(x=top.kwh_effect, y=[pretty(t) for t in top.term], orientation="h",
                           marker_color=["#d1495b" if v > 0 else "#2e86ab" for v in top.kwh_effect],
                           text=[f"{v:+.0f} kWh" for v in top.kwh_effect], textposition="outside"))
    fig.update_layout(height=420, margin=dict(l=10, r=40, t=10, b=10), xaxis_title="effect on monthly kWh",
                      xaxis_zeroline=True)
    st.plotly_chart(fig, use_container_width=True)
    other = contrib.iloc[10:].kwh_effect.sum()
    st.markdown(f"Start from a **typical household: {res['baseline_kwh']:.0f} kWh**. The bars show how *your* answers "
                f"push the prediction up (red) or down (blue). All other factors together add **{other:+.0f} kWh**. "
                f"The effects add up exactly to the prediction.")
    ups = contrib[contrib.kwh_effect > 0].head(3)
    downs = contrib[contrib.kwh_effect < 0].head(2)
    lines = [f"- **{pretty(r.term)}** adds about **{r.kwh_effect:.0f} kWh**" for r in ups.itertuples()]
    lines += [f"- **{pretty(r.term)}** saves about **{-r.kwh_effect:.0f} kWh**" for r in downs.itertuples()]
    st.markdown("\n".join(lines))

with tab_whatif:
    st.write("See how changes to your household would change the prediction.")
    scenarios = {"Your household (as entered)": inputs}
    if n_acs:
        scenarios["Use the AC half as much"] = {**inputs, "ac_hours_week": inputs["ac_hours_week"] / 2}
        scenarios["No AC at all"] = {**inputs, "n_acs": 0, "ac_hours_week": 0}
    else:
        scenarios["Add 1 AC used 6 h/day"] = {**inputs, "n_acs": 1, "ac_hours_week": 42}
    if watts > 9:
        scenarios["Switch all bulbs to LED"] = {**inputs, "lighting_kwh_week": n_bulbs * 9 * bulb_hours * 7 / 1000}
    for m_name, m_num in [("April (hot season)", 4), ("December (cool season)", 12)]:
        if inputs["month"] != m_num:
            scenarios[f"Same home in {m_name}"] = {**inputs, "month": m_num}
    if members > 1:
        scenarios["One person fewer"] = {**inputs, "household_members": members - 1}
    if water == "Electric geyser (grid)":
        scenarios["Replace geyser with solar heater"] = {**inputs, "water_heating": "Solar heater"}
    rows = []
    for name, inp in scenarios.items():
        r = predict(inp)
        rows.append({"Scenario": name, "kWh / month": r["predicted_kwh"], "Bill (Rs)": r["bill"]["total_lkr"]})
    wf = pd.DataFrame(rows)
    wf["Change (Rs)"] = wf["Bill (Rs)"] - wf["Bill (Rs)"].iloc[0]
    st.dataframe(wf.style.format({"kWh / month": "{:.0f}", "Bill (Rs)": "Rs {:,.0f}", "Change (Rs)": "{:+,.0f}"}),
                 use_container_width=True, hide_index=True)
    st.caption("These are model estimates based on how similar households behave, not engineering guarantees.")

with tab_model:
    st.write("EBM is a *glass-box* model: its prediction is a sum of one learned curve per feature "
             "(plus a few pairwise interactions), so we can show exactly what it learned.")
    gi = global_importance().head(15).iloc[::-1]
    fig = go.Figure(go.Bar(x=gi.importance, y=[pretty(t) for t in gi.term], orientation="h", marker_color="#6c5b7b"))
    fig.update_layout(height=480, margin=dict(l=10, r=10, t=30, b=10), title="Overall importance (mean |effect|)")
    st.plotly_chart(fig, use_container_width=True)
    mains = [t for t in global_importance().term if "&" not in t]
    feat = st.selectbox("Show the learned effect of", mains, format_func=pretty)
    sf = shape_function(feat)
    fig = go.Figure(go.Bar(x=sf.value.astype(str), y=sf.score) if feat in meta["categorical_features"]
                    else go.Scatter(x=sf.value, y=sf.score, mode="lines", line_shape="hv"))
    fig.update_layout(height=380, yaxis_title="effect on √kWh (above 0 = more use)", xaxis_title=pretty(feat))
    st.plotly_chart(fig, use_container_width=True)

with tab_perf:
    r = pd.DataFrame(meta["results"]).T
    show = r[["test_MAE", "test_RMSE", "test_R2", "test_MedAE", "test_TariffBandAcc_%", "cv_MAE"]].round(2)
    show.columns = ["MAE (kWh)", "RMSE (kWh)", "R²", "Median abs. error", "Tariff-band accuracy %", "CV MAE"]
    st.write(f"Evaluated on **{meta['test_households']} households never seen during training** "
             f"({meta['test_rows']:,} household-months).")
    st.dataframe(show, use_container_width=True)
    ng = meta["results"].get("ngboost", {})
    if "test_PICP80_%" in ng:
        st.write(f"NGBoost 80% range contained the real bill **{ng['test_PICP80_%']:.1f}%** of the time "
                 f"(average width {ng['test_MeanWidth80_kWh']:.0f} kWh).")
    for img in ["05_final_comparison.png", "06_residuals.png"]:
        p = ROOT / "reports" / "figures" / img
        if p.exists():
            st.image(str(p))

with tab_about:
    st.markdown("""
**Data:** RECON-SL, the Residential Electricity Consumption Dataset for Sri Lanka (LIRNEasia et al., IEEE DataPort, 2025, CC BY 4.0).
LECO monthly bills for about 4,000 households (Jan–Oct 2024), linked to a detailed household and appliance survey.

**Models:** an Explainable Boosting Machine (main prediction and explanations) and NGBoost (likely range).
Both were chosen over Ridge, Decision Tree, Random Forest, XGBoost, voting and stacking ensembles after cross-validated experiments.

**Bill:** PUCSL domestic tariff effective 11 May 2026 (30-day cycle, taxes excluded).

**Limitations:** covers the LECO area only (Western and Southern coastal towns). Survey answers are self-reported.
A typical prediction error is about ±50 kWh, because one month's bill also depends on things no survey captures.
""")
