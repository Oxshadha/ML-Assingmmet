"""Sinhala AI-text detector: web app with the detector, a results dashboard and the model card.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.predict import DOMAINS, get_detector

DASH = ROOT / "reports" / "dashboard"
AI, HUMAN, GREY = "#f47230", "#257de0", "#9a9a9a"          # identity colours: AI = orange, human = blue
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SINHALA_FONT = "'Noto Sans Sinhala','Iskoola Pota','Sinhala MN',sans-serif"

st.set_page_config(page_title="Sinhala AI-Text Detector", page_icon="🔎", layout="wide")
st.markdown(f"""<style>
.block-container {{padding-top: 2rem; max-width: 1250px}}
.si-text {{font-family: {SINHALA_FONT}; font-size: 1.05rem; line-height: 2.1}}
.si-text span {{padding: 2px 3px; border-radius: 4px}}
.verdict {{font-size: 1.6rem; font-weight: 700; margin: .2rem 0}}
.muted {{color: #777; font-size: .9rem}}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the model…")
def detector():
    return get_detector()


@st.cache_data
def table(name: str) -> pd.DataFrame:
    return pd.read_csv(DASH / name)


@st.cache_data
def examples() -> list[dict]:
    return json.loads((ROOT / "data" / "demo" / "examples.json").read_text(encoding="utf-8"))["examples"]


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def style(fig: go.Figure, h: int = 340, **kw) -> go.Figure:
    legend = len(fig.data) > 1 and kw.get("showlegend", True)
    layout = dict(height=h, margin=dict(l=10, r=10, t=80 if legend else 40, b=10), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                  legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0), font=dict(size=13))
    if isinstance(kw.get("title"), str):          # title on top, legend between title and plot
        kw["title"] = dict(text=kw["title"], x=0, xanchor="left", y=1, yanchor="top", yref="container", pad=dict(t=10, l=4))
    fig.update_layout(**(layout | kw))
    fig.update_xaxes(showgrid=False); fig.update_yaxes(gridcolor="rgba(128,128,128,.18)")
    return fig


# ======================================================================================= detector
def highlight(words: list[tuple[str, float]]) -> str:
    vmax = max((abs(v) for _, v in words), default=1) or 1
    spans = []
    for w, v in words:
        a = min(abs(v) / vmax, 1) * .8
        rgb = "244,114,48" if v > 0 else "37,125,224"
        spans.append(f'<span title="{v:+.3f} log-odds" style="background:rgba({rgb},{a:.2f})">{html.escape(w)}</span>')
    return f'<div class="si-text">{" ".join(spans)}</div>'


def gauge(p: float) -> go.Figure:
    fig = go.Figure(go.Indicator(mode="gauge+number", value=100 * p, number={"suffix": "%", "font": {"size": 40, "color": "#333"}},
                                 gauge={"axis": {"range": [0, 100], "tickvals": [0, 10, 30, 70, 90, 100]},
                                        "bar": {"color": "#333", "thickness": .25},
                                        "steps": [{"range": [0, 10], "color": "#b9d4f5"}, {"range": [10, 30], "color": "#dce9fa"},
                                                  {"range": [30, 70], "color": "#eeeeee"}, {"range": [70, 90], "color": "#fcdcc9"},
                                                  {"range": [90, 100], "color": "#f9b993"}]}))
    return style(fig, h=230, margin=dict(l=30, r=40, t=20, b=0))


def detector_tab():
    st.subheader("Is this Sinhala text written by a person or by AI?")
    st.markdown('<span class="muted">Paste a Sinhala text of at least 50 words: a news article, an encyclopaedia-style text or a social-media post. '
                "The result is <b>evidence for a person to weigh, never proof</b>.</span>", unsafe_allow_html=True)
    ex = examples()
    c1, c2 = st.columns([3, 1])
    with c2:
        pick = st.selectbox("Try an example from the test set", ["—"] + [e["title"] for e in ex])
        if pick != "—":
            e = next(e for e in ex if e["title"] == pick)
            if st.session_state.get("loaded") != pick:
                st.session_state.update(text=e["text"], domain=e["domain"], loaded=pick)
        dom_keys = ["unknown"] + list(DOMAINS)
        domain = st.radio("Kind of text", dom_keys, format_func=lambda k: DOMAINS.get(k, "not sure"),
                          index=dom_keys.index(st.session_state.get("domain", "unknown")))
    with c1:
        text = st.text_area("Text", key="text", height=230, placeholder="මෙහි සිංහල පාඨය ඇතුළත් කරන්න…")
        go_ = st.button("Analyse", type="primary", disabled=not text.strip())
    if not (go_ or st.session_state.get("loaded")) or not text.strip():
        return
    with st.spinner("Analysing…"):
        r = detector().analyse(text, domain=None if domain == "unknown" else domain)

    st.divider()
    left, right = st.columns([1, 1.4])
    with left:
        if r["status"] != "ok":
            st.markdown(f'<div class="verdict">{r["verdict"][0].upper() + r["verdict"][1:]}</div>', unsafe_allow_html=True)
            st.info(r["warnings"][0])
        else:
            colour = AI if r["probability_ai"] >= .7 else HUMAN if r["probability_ai"] < .3 else "#555"
            st.markdown(f'<div class="verdict" style="color:{colour}">{r["verdict"][0].upper() + r["verdict"][1:]}</div>', unsafe_allow_html=True)
            st.plotly_chart(gauge(r["probability_ai"]), use_container_width=True)
            st.caption("Calibrated probability that the text is AI-generated. Bands: < 10% very likely human · 10–30% likely human · "
                       "30–70% uncertain · 70–90% likely AI · ≥ 90% very likely AI.")
        for w in r["warnings"][(0 if r["status"] == "ok" else 1):]:
            st.warning(w)
        st.caption(f'{r["n_words"]} words analysed · {pct(r["sinhala_share"], 0)} Sinhala letters')
    with right:
        if r["status"] != "ok":
            with st.expander("Show the (unreliable) score anyway"):
                st.write(f'P(AI) = {r["probability_ai"]:.2f}')
        m = r["members"]
        names = {"nbsvm_char": "char NB-SVM", "nbsvm_word": "word NB-SVM", "lightgbm_tuned": "LightGBM"}
        fig = go.Figure(go.Bar(x=[100 * v for v in m.values()], y=[names[k] for k in m], orientation="h",
                               marker_color=[AI if v >= .5 else HUMAN for v in m.values()],
                               text=[f"{100 * v:.0f}%" for v in m.values()], textposition="outside", hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
        fig.add_vline(x=50, line_dash="dot", line_color=GREY)
        st.plotly_chart(style(fig, h=200, title="The three member models (before calibration)", xaxis=dict(range=[0, 112], title="P(AI) %")),
                        use_container_width=True)
        st.markdown('<span class="muted">The final score averages the three members, then corrects the average so that, for example, '
                    '"80%" means about 80 of 100 such texts are AI (Platt scaling, notebook 06).</span>', unsafe_allow_html=True)

    st.markdown("#### Why? The words that drove the decision")
    st.markdown(f'<span class="muted"><span style="background:rgba(244,114,48,.6);padding:1px 6px;border-radius:4px">orange</span> pushes towards AI, '
                f'<span style="background:rgba(37,125,224,.6);padding:1px 6px;border-radius:4px">blue</span> towards human; stronger colour = stronger evidence. '
                "Hover over a word for its exact contribution. These are the model's actual computations (exact NB-SVM weights + TreeSHAP), "
                "checked in notebook 07: deleting the highlighted words changes the score far more than deleting random words.</span>", unsafe_allow_html=True)
    ex_ = r["explanation"]
    st.markdown(highlight(ex_["words"]), unsafe_allow_html=True)
    words = pd.DataFrame(ex_["words"], columns=["word", "contribution"]).groupby("word").contribution.sum()
    a, b = st.columns(2)
    a.markdown("**Strongest evidence for AI**")
    a.dataframe(words.nlargest(8).rename("log-odds").round(3).to_frame()[lambda d: d["log-odds"] > 0], use_container_width=True)
    b.markdown("**Strongest evidence for human**")
    b.dataframe(words.nsmallest(8).rename("log-odds").round(3).to_frame()[lambda d: d["log-odds"] < 0], use_container_width=True)
    with st.expander("How to read this, and what the detector cannot do"):
        st.markdown("""
* The model reads **writing style**. AI Sinhala is "textbook" Sinhala: formal connectives (මෙම, ඇත, සහ, පිළිබඳව) and perfect spelling.
  People write less formally and often use non-standard spellings (සදහා, තුල, කල, වු).
* So a **careful, formal human writer can be flagged**, and an **AI text that closely copies a human original can pass**.
* Changing only 2–3 spellings can change the result (notebook 06 spelling attack). **Never use this score alone to accuse anyone.**
""")


# ====================================================================================== dashboard
def dashboard_tab():
    s = json.loads((DASH / "summary.json").read_text(encoding="utf-8"))
    t = s["test"]
    st.subheader("Project dashboard: data, model selection, test results, robustness, explainability")
    st.caption(f"Final model: soft vote of char NB-SVM + word NB-SVM + tuned LightGBM, Platt-calibrated · trained {s['trained_at']} · commit {s['git_commit']}")
    k = st.columns(6)
    k[0].metric("Test accuracy", pct(t["accuracy"]))
    k[1].metric("ROC-AUC", f"{t['roc_auc']:.3f}")
    k[2].metric("F1 (AI)", f"{t['f1']:.3f}")
    k[3].metric("MCC", f"{t['mcc']:.3f}")
    k[4].metric("Calibration error (ECE)", f"{t['ece']:.3f}")
    k[5].metric("Over the best simple rule", f"+{100 * (t['accuracy'] - table('test_models.csv').set_index('model').loc['single style rule', 'accuracy']):.0f} pts")
    st.caption("All test numbers come from the official test split (1,350 texts, 675 source groups), which was opened once, after every choice was fixed.")

    sec = st.radio("Section", ["Data", "Model selection", "Test results", "Robustness", "Explainability"], horizontal=True, label_visibility="collapsed")

    if sec == "Data":
        d = table("dataset_overview.csv")
        c1, c2 = st.columns([1.3, 1])
        g = d.groupby(["domain", "cls"]).texts.sum().unstack()
        fig = go.Figure([go.Bar(name=c, x=g.index.str.replace("_", " "), y=g[c], marker_color=AI if c == "AI" else HUMAN,
                                hovertemplate="%{x}: %{y} texts<extra>" + c + "</extra>") for c in ["human", "AI"]])
        c1.plotly_chart(style(fig, title="SAID-HAT: 8,994 texts, a human text and its AI twin per source", barmode="group"), use_container_width=True)
        gen = table("dataset_generators.csv")
        gg = gen.groupby("generator").texts.sum()
        fig = go.Figure(go.Bar(x=gg.values, y=gg.index, orientation="h", marker_color=SERIES[2:5], hovertemplate="%{y}: %{x} texts<extra></extra>"))
        c2.plotly_chart(style(fig, title="AI texts by generator"), use_container_width=True)
        st.dataframe(d.pivot_table(index=["set", "domain"], columns="cls", values=["texts", "median_words"]).astype(int), use_container_width=True)
        st.markdown("* **Split:** official train + validation = development (7,644 texts, used for every choice); official test = locked (1,350 texts).\n"
                    "* **No leakage:** the human text and its AI twin share a source, so all folds and the test split keep source groups together (0 groups shared between development and test).\n"
                    "* Social-media texts have **no punctuation in either class** (removed by the dataset authors), which makes that domain the hardest.")

    elif sec == "Model selection":
        sc = table("cv_screening.csv")
        fig = go.Figure([go.Bar(x=100 * g.accuracy, y=g.model, orientation="h", name=lab, error_x=dict(array=100 * g["accuracy sd"], color="#666"),
                                marker_color=col, hovertemplate="%{y}: %{x:.2f}%<extra></extra>")
                         for lab, col, g in [("lecture model", "#b8b8b8", sc[sc["lecture model"]]), ("other model", SERIES[0], sc[~sc["lecture model"]])]])
        fig.update_yaxes(categoryorder="array", categoryarray=sc.model.tolist()[::-1])
        c1, c2 = st.columns(2)
        c1.plotly_chart(style(fig, h=430, title="Screening: 13 models, 5×2 source-grouped CV", xaxis=dict(range=[45, 92], title="accuracy %")),
                        use_container_width=True)
        f = table("cv_10x5_folds.csv")
        fig = go.Figure()
        for i, col in enumerate(["final ensemble (vote of 3)", "vote char NB-SVM + LightGBM", "NB-SVM (char)", "LightGBM (tuned)", "NB-SVM (word)"]):
            fig.add_trace(go.Box(y=100 * f[col], name=col.replace(" (", "<br>("), marker_color=SERIES[i], boxpoints="all", jitter=.4, pointpos=0))
        c2.plotly_chart(style(fig, h=430, title="Ensemble test: 10×5 grouped CV, 50 folds", yaxis=dict(title="accuracy %"), showlegend=False),
                        use_container_width=True)
        sm = table("cv_10x5_summary.csv")
        st.dataframe(sm.assign(accuracy=lambda d: (100 * d.accuracy).round(2), sd=lambda d: (100 * d.sd).round(2)).round(4).fillna("—"),
                     use_container_width=True, hide_index=True)
        st.markdown("* **Main model (not from the lectures): NB-SVM** (Wang & Manning 2012), a Naive-Bayes-weighted linear classifier on binary character n-grams, tuned with Optuna. Best single model.\n"
                    "* **Final model:** a soft vote of char NB-SVM + word NB-SVM (Sinhala tokeniser) + tuned LightGBM. +1.0 point over NB-SVM, better in 47 of 50 folds, "
                    "corrected t-test p = 0.012 after Holm adjustment (unadjusted p in the table). The design was fixed before this test ran.\n"
                    "* Lecture models (LightGBM, logistic regression, XGBoost, random forest, decision tree) are the comparisons.")

    elif sec == "Test results":
        tm = table("test_models.csv")
        st.dataframe(tm.set_index("model").rename(columns={"fpr": "false accusation rate"}).round(3), use_container_width=True)
        c1, c2 = st.columns(2)
        roc = table("test_roc.csv"); fig = go.Figure()
        for i, (n, g) in enumerate(roc.groupby("model", sort=False)):
            auc = tm.set_index("model").loc[n, "roc_auc"]
            fig.add_trace(go.Scatter(x=g.fpr, y=g.tpr, name=f"{n} ({auc:.3f})", line=dict(width=2, color=SERIES[i])))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dot", color=GREY, width=1), showlegend=False, hoverinfo="skip"))
        c1.plotly_chart(style(fig, h=420, title="ROC curves, test set", xaxis=dict(title="humans flagged as AI"), yaxis=dict(title="AI caught"),
                              legend=dict(orientation="v", x=.45, y=.05)), use_container_width=True)
        cm = pd.read_csv(DASH / "test_confusion.csv", index_col=0)
        fig = go.Figure(go.Heatmap(z=cm.values, x=cm.columns, y=cm.index, colorscale=[[0, "#f3f3f3"], [1, "#257de0"]], showscale=False,
                                   text=cm.values, texttemplate="%{text}", textfont=dict(size=22)))
        fig.update_yaxes(autorange="reversed")
        c2.plotly_chart(style(fig, h=420, title="Confusion matrix, final model (threshold 0.5)"), use_container_width=True)

        sl = table("test_slices.csv")
        labels = {"domain": "Domain", "generator": "Generator", "generation_mode": "Generation mode", "length band": "Length (words)"}
        cols = st.columns(4)
        for c, (key, lab) in zip(cols, labels.items()):
            g = sl[sl.slice == key]
            fig = go.Figure(go.Bar(x=g.value.str.replace("_", " "), y=100 * g.accuracy, marker_color=SERIES[0], text=[f"{100 * v:.0f}" for v in g.accuracy],
                                   textposition="outside", customdata=g.texts, hovertemplate="%{x}: %{y:.1f}% of %{customdata} texts<extra></extra>"))
            c.plotly_chart(style(fig, h=300, title=lab, yaxis=dict(range=[0, 114], title="accuracy %")), use_container_width=True)
        c1, c2 = st.columns(2)
        cb = table("test_calibration.csv"); fig = go.Figure()
        for i, (v, g) in enumerate(cb.groupby("version", sort=False)):
            fig.add_trace(go.Scatter(x=g["mean predicted"], y=g["observed AI share"], name=v, mode="lines+markers", marker=dict(size=9), line=dict(color=SERIES[i + 1 if i else 4])))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dot", color=GREY), name="perfect"))
        c1.plotly_chart(style(fig, h=380, title="Calibration: does 80% mean 80%?", xaxis=dict(title="predicted P(AI)"), yaxis=dict(title="observed share of AI")),
                        use_container_width=True)
        cf = table("test_confidence.csv")
        fig = go.Figure([go.Bar(name="share of texts", x=cf.band, y=100 * cf["share of texts"], marker_color=SERIES[2]),
                         go.Bar(name="accuracy on them", x=cf.band, y=100 * cf.accuracy, marker_color=SERIES[0])])
        c2.plotly_chart(style(fig, h=380, title="Confident answers are very accurate", barmode="group", yaxis=dict(title="%")), use_container_width=True)
        st.markdown("* **Ensemble vs NB-SVM on the test set:** equal accuracy (difference −0.15 points, 95% CI −1.3 to +1.0), slightly better probabilities (ROC-AUC, log loss). "
                    "The final model was fixed before the test, so it was not switched afterwards.\n"
                    "* **Weak spots:** social media (77.6%), texts under 50 words, AI paraphrases that copy the human original almost word for word.")

    elif sec == "Robustness":
        r = table("robustness_unseen.csv")
        c1, c2 = st.columns(2)
        g = r[r.test == "unseen generator"]
        fig = go.Figure([go.Bar(name="seen in training", x=g["held out"], y=100 * g["in-distribution reference"], marker_color=SERIES[0]),
                         go.Bar(name="left out of training", x=g["held out"], y=100 * g["AI caught (held-out generator)"], marker_color=SERIES[1])])
        c1.plotly_chart(style(fig, title="AI caught when the generator was never seen", barmode="group", yaxis=dict(range=[0, 100], title="% (recall / accuracy)")),
                        use_container_width=True)
        g = r[r.test == "unseen domain"]
        fig = go.Figure([go.Bar(name="domain seen in training", x=g["held out"].str.replace("_", " "), y=100 * g["in-distribution reference"], marker_color=SERIES[0]),
                         go.Bar(name="domain left out", x=g["held out"].str.replace("_", " "), y=100 * g["accuracy (held-out domain)"], marker_color=SERIES[1])])
        fig.add_hline(y=50, line_dash="dot", line_color=GREY)
        c2.plotly_chart(style(fig, title="Accuracy on a domain never seen in training", barmode="group", yaxis=dict(range=[0, 100], title="accuracy %")),
                        use_container_width=True)
        c1, c2 = st.columns(2)
        tr = table("robustness_truncation.csv"); fig = go.Figure()
        for i, col in enumerate(["accuracy", "AI caught", "humans falsely accused"]):
            fig.add_trace(go.Scatter(x=tr["first N words"], y=100 * tr[col], name=col, mode="lines+markers", marker=dict(size=9), line=dict(color=SERIES[i])))
        c1.plotly_chart(style(fig, title="Same long texts, cut to their first N words", yaxis=dict(title="%", range=[0, 100]),
                             xaxis=dict(type="category", title="words kept")), use_container_width=True)
        sp = table("robustness_spelling.csv")
        fig = go.Figure([go.Bar(name="before", x=sp.measured, y=100 * sp["rate before"], marker_color=SERIES[0]),
                         go.Bar(name="after changing 2–3 spellings", x=sp.measured, y=100 * sp["rate after"], marker_color=SERIES[1])])
        c2.plotly_chart(style(fig, title="Spelling attack", barmode="group", yaxis=dict(title="%")), use_container_width=True)
        st.markdown("* It learned a **general AI style**: 74–85% of texts from a generator it never saw are still caught.\n"
                    "* It **must be trained on the kind of text it is used on**: an unseen domain can fall to chance (social media 52%).\n"
                    "* **Short texts raise false accusations** (8% → 35%), hence the 50-word rule in the detector.\n"
                    "* **Spelling is a weak point**: a few changed spellings hide AI text (91% → 62% caught) or expose humans (0.7% → 10.7% accused).")

    else:
        g = table("xai_global.csv")
        member = st.radio("Member", ["word NB-SVM", "char NB-SVM"], horizontal=True)
        c1, c2 = st.columns(2)
        for c, side, col in [(c1, "AI", AI), (c2, "human", HUMAN)]:
            d = g[(g.member == member) & (g.side == side)].head(15).iloc[::-1]
            fig = go.Figure(go.Bar(x=d.impact.abs(), y=d.pattern.str.replace(" ", "␣"), orientation="h", marker_color=col,
                                   customdata=d[["weight", "texts"]], hovertemplate="%{y}<br>weight %{customdata[0]:+.2f} log-odds, in %{customdata[1]} texts<extra></extra>"))
            c.plotly_chart(style(fig, h=460, title=f"Most influential evidence for {side}", xaxis=dict(title="|weight| × development texts containing it")),
                           use_container_width=True)
        st.caption("Ranked by total impact (weight × how many texts contain the pattern), as in notebook 07; hover for the exact weight. ␣ = space, ↵ = line break.")
        dl = table("xai_deletion.csv")
        fig = go.Figure([go.Bar(name=kind, x=g_.k.astype(str) + " words", y=100 * g_["drop"], marker_color=SERIES[0] if kind.startswith("expl") else "#b8b8b8")
                         for kind, g_ in dl.groupby("kind")])
        st.plotly_chart(style(fig, h=320, title="Faithfulness: drop in confidence after deleting words (200 test texts)", barmode="group",
                              yaxis=dict(title="confidence drop (points)")), use_container_width=True)
        st.markdown("* **AI ⇐ formal 'textbook' Sinhala** (මෙම, ඇත, සහ, පිළිබඳව); **human ⇐ non-standard spelling** (වු, සදහා, තුල, කල) and typing habits. "
                    "This matches the hypothesis tests of the EDA (78% of significant marker words agree, p = 6 × 10⁻⁹).\n"
                    "* LightGBM (TreeSHAP) relies on the same patterns: 72 of its top 100 n-grams are shared with the NB-SVM, 99% the same direction.\n"
                    "* The explanations are faithful (deleting 5 highlighted words: −29 points vs −1 for random words) and agree with LIME (ρ = 0.71).")


# ========================================================================================== about
def about_tab():
    meta = detector().meta
    st.subheader("Model card")
    st.markdown(f"""
| | |
|---|---|
| **Task** | Binary classification of Sinhala text: human-written (0) vs AI-generated (1) |
| **Data** | SAID-HAT (CC BY-SA 4.0): 8,994 texts, news / Wikipedia / social media, AI by GPT-4o, Gemini 2.5 Pro, DeepSeek-V3 |
| **Model** | Soft vote of char NB-SVM (2–5 char n-grams) + word NB-SVM (1–2 word n-grams, Sinhala tokeniser) + tuned LightGBM; Platt-calibrated |
| **Main (non-lecture) model** | NB-SVM, Wang & Manning (2012) |
| **Preprocessing** | remove copy/paste artefacts and invisible joiners; first {meta['preprocessing']['max_words']} words |
| **Test performance** | accuracy {pct(meta['test']['accuracy'])}, ROC-AUC {meta['test']['roc_auc']:.3f}, ECE {meta['test']['ece']:.3f} (locked test split) |
| **Intended use** | a signal for teachers, editors or moderators **to weigh together with other evidence** |
| **Not for** | automatic punishment or accusation; texts under {meta['policy']['min_words']} words; languages other than Sinhala |
| **Known limitations** | formal human writing can be flagged; near-copy AI paraphrases pass; spelling changes can flip results; social media is the weakest domain (77.6%) |
| **Trained** | {meta['trained_at']} · commit {meta['git_commit']} · MLflow run `{meta['mlflow_run_id'][:8]}` |
""")
    st.markdown("**API:** `POST /predict` with `{\"text\": \"…\", \"domain\": \"news\"}` returns the same result as JSON (see `/docs`).")


tabs = st.tabs(["🔎 Detector", "📊 Dashboard", "📄 Model card"])
with tabs[0]:
    detector_tab()
with tabs[1]:
    dashboard_tab()
with tabs[2]:
    about_tab()
