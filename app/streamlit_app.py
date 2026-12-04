"""Sinhala AI-text detector: the detector, a results dashboard and the model card.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import base64
import html
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.predict import DOMAINS, get_detector

DASH = ROOT / "reports" / "dashboard"

# ---- design tokens (one light theme; see .streamlit/config.toml)
INK, INK2, INK3 = "#161616", "#6b6a65", "#9a9993"
LINE, CARD = "#e2e1dc", "#fbfbfa"
GREYS = ["#161616", "#55544f", "#8c8b85", "#b5b4ae", "#d3d2cc"]       # sequential ink ramp, dark -> light
AI_RGB, HU_RGB = "200,72,20", "24,108,190"                              # diverging pair, used only for word highlights
FONT = "Inter, 'Noto Sans Sinhala', 'Iskoola Pota', 'Sinhala MN', system-ui, sans-serif"
HATCH = dict(shape="/", fgcolor="#8f8e88", bgcolor="#d6d5cf", size=9, solidity=0.36)

st.set_page_config(page_title="Heli · Sinhala AI-Text Detector", page_icon=str(ROOT / "app" / "assets" / "favicon.png"), layout="wide")
LOGO = base64.b64encode((ROOT / "app" / "assets" / "logo_circle.png").read_bytes()).decode()

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Sinhala:wght@400;500;600&display=swap');
html, body, .stApp, button, input, textarea, select { font-family: Inter, 'Noto Sans Sinhala', system-ui, sans-serif !important; }
.stApp { background: #ecebe7; color: #161616; }
header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }
.block-container, [data-testid="stMainBlockContainer"] { max-width: 100% !important; padding: 1.6rem 2.6rem 3rem !important; }
h1, h2, h3, h4 { color: #161616; letter-spacing: -0.02em; }

/* top bar */
.topbar { display:flex; align-items:center; justify-content:space-between; height:84px; }
.brand { display:flex; align-items:center; gap:18px; }
.brand-mark { width:80px; height:80px; border-radius:50%; display:block; box-shadow:0 2px 8px rgba(0,0,0,.18); }
.brand-name { font-size:30px; font-weight:700; letter-spacing:-0.02em; line-height:1.1; }
.brand-sub { font-size:17px; color:#6b6a65; font-weight:400; letter-spacing:0; margin-top:2px; }
.pill-info { background:#fbfbfa; border-radius:999px; padding:10px 18px; font-size:14px; color:#161616; display:inline-flex; align-items:center; gap:8px; }
.dot { width:10px; height:10px; border-radius:50%; background:#161616; box-shadow: 0 0 0 3px #d6d5cf; display:inline-block; margin-right:4px; }

/* tabs as the pill navigation, pulled up into the top bar */
.stTabs [data-baseweb="tab-list"] { background:#f7f7f5; border-radius:999px; padding:6px; gap:4px; width:fit-content; margin:-69px auto 30px auto;
                                    position:relative; z-index:5; }
.stTabs [data-baseweb="tab"] { border-radius:999px; padding:10px 26px; height:auto; background:transparent; }
.stTabs [data-baseweb="tab"] p { font-size:15px; font-weight:500; color:#161616; }
.stTabs [aria-selected="true"] { background:#161616 !important; }
.stTabs [aria-selected="true"] p { color:#fff !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }

/* radio groups as segmented controls */
div[role="radiogroup"] { background:#dfdeda; border-radius:999px; padding:5px; gap:2px; width:fit-content; max-width:100%; flex-wrap:nowrap !important;
                         overflow-x:auto; scrollbar-width:none; }
div[role="radiogroup"] label { border-radius:999px; padding:7px 14px !important; margin:0 !important; cursor:pointer; white-space:nowrap; flex-shrink:0; }
/* no grey-out while Streamlit re-runs the script */
[data-stale="true"], .stale-element, [data-testid="stStatusWidget"] { opacity:1 !important; transition:none !important; }
[data-testid="stStatusWidget"] { visibility:hidden; }
@media (max-width: 900px) { .block-container, [data-testid="stMainBlockContainer"] { padding:1rem 1rem 2rem !important; }
  .stTabs [data-baseweb="tab-list"] { margin:8px auto 20px auto; } .topbar { height:auto; flex-wrap:wrap; gap:12px; } .kpi-value { font-size:34px; }
  div[role="radiogroup"] label { padding:6px 9px !important; } div[role="radiogroup"] label p { font-size:13px; }
  .stTabs [data-baseweb="tab"] { padding:9px 14px; } }
div[role="radiogroup"] label > div:first-child { display:none; }
div[role="radiogroup"] label p { font-size:14px; font-weight:500; color:#55544f; }
div[role="radiogroup"] label:has(input:checked) { background:#fbfbfa; box-shadow:0 1px 2px rgba(0,0,0,.08); }
div[role="radiogroup"] label:has(input:checked) p { color:#161616; }
[data-testid="stRadio"] > label { display:none; }

/* cards: the innermost block that contains a .card marker */
[data-testid="stVerticalBlockBorderWrapper"]:has(.card):not(:has([data-testid="stVerticalBlockBorderWrapper"] .card)) {
    background:#fbfbfa; border-radius:28px; padding:24px 28px 16px; border:none !important; }
.card { display:none; }
.card-title { font-size:19px; font-weight:600; letter-spacing:-0.01em; display:flex; align-items:center; gap:10px; margin-bottom:2px; flex-wrap:wrap; }
.card-sub { color:#6b6a65; font-size:14px; font-weight:400; letter-spacing:0; }
.note { color:#6b6a65; font-size:13.5px; line-height:1.55; }
.info { display:inline-flex; width:17px; height:17px; border:1.5px solid currentColor; border-radius:50%; font-size:11px; align-items:center;
        justify-content:center; opacity:.6; font-weight:600; font-style:normal; }

/* KPI cards */
.kpi { border-radius:28px; padding:24px 28px 18px; min-height:236px; display:flex; flex-direction:column; justify-content:space-between; }
.kpi-dark { background:#161616; color:#fff; } .kpi-white { background:#fbfbfa; } .kpi-muted { background:#e2e1dc; } .kpi-muted2 { background:#d3d2cc; }
.kpi-label { font-size:15.5px; font-weight:500; display:flex; gap:8px; align-items:center; }
.kpi-body { display:flex; justify-content:space-between; align-items:flex-end; gap:12px; margin-top:6px; }
.kpi-value { font-size:44px; font-weight:600; letter-spacing:-0.03em; line-height:1.1; }
.kpi-delta { display:flex; align-items:center; gap:10px; margin-top:8px; font-size:14.5px; flex-wrap:wrap; }
.kpi-sub { opacity:.7; }
.chip { border-radius:999px; padding:3px 10px; font-weight:600; font-size:13.5px; white-space:nowrap; }
.chip-up { background:#d6ecdd; color:#13663a; } .kpi-dark .chip-up { background:#173a26; color:#7be3a3; }
.chip-down { background:#f4dcd6; color:#9e2f19; } .kpi-dark .chip-down { background:#45201a; color:#ffa58f; }
.chip-flat { background:#e9e8e3; color:#55544f; }
.kpi-foot { border-top:1.5px dashed rgba(128,128,128,.4); padding-top:12px; margin-top:16px; font-size:14px; font-weight:500; opacity:.85; }

/* dark hero card */
.hero { background:#161616; color:#fff; border-radius:28px; padding:26px 30px 26px; min-height:500px; display:flex; flex-direction:column; }
.hero h3 { color:#fff; text-align:center; font-size:20px; margin:0; font-weight:600; display:flex; gap:10px; justify-content:center; align-items:center; }
.hero-title { font-size:20px; font-weight:600; margin-top:auto; }
.hero p { color:#bdbcb7; font-size:15px; line-height:1.55; margin:6px 0 0; }

/* heatmap */
.hm { display:grid; grid-template-columns: 116px repeat(5, 1fr); gap:9px; align-items:center; margin-top:16px; }
.hm-h { text-align:center; color:#6b6a65; font-size:13.5px; } .hm-r { color:#55544f; font-size:14px; }
.hm-c { height:54px; border-radius:14px; display:flex; align-items:center; justify-content:center; font-size:14px; font-weight:600; }
.hm-empty { border:1.5px dashed #cfcec8; color:#9a9993; font-weight:400; font-size:12.5px; }
.legend-sq { display:inline-block; width:16px; height:16px; border-radius:5px; margin:0 2px; vertical-align:middle; }

/* detector */
.verdict { font-size:30px; font-weight:700; letter-spacing:-0.02em; line-height:1.15; }
.si-text { font-family:'Noto Sans Sinhala','Iskoola Pota','Sinhala MN',sans-serif; font-size:17px; line-height:2.25; color:#161616; margin-top:8px; }
.si-text span { padding:3px 4px; border-radius:6px; }
.row-item { display:flex; justify-content:space-between; align-items:center; padding:9px 0; border-bottom:1px solid #e2e1dc; font-size:14.5px; }
.bar-track { flex:1; height:8px; background:#e4e3de; border-radius:99px; margin:0 14px; overflow:hidden; }
.bar-fill { height:100%; border-radius:99px; }
.warn { background:#f1ece2; border-radius:14px; padding:11px 14px; font-size:14px; color:#4a3b1e; margin-top:8px; }
.word-row { display:flex; justify-content:space-between; padding:7px 0; border-bottom:1px solid #e2e1dc; font-family:'Noto Sans Sinhala',Inter,sans-serif; font-size:15px; }
.stButton button[kind="primary"], .stDownloadButton button { background:#161616 !important; color:#fff !important; border:none !important;
    border-radius:999px !important; padding:10px 26px !important; font-weight:600 !important; }
.stButton button[kind="primary"] p, .stDownloadButton button p { color:#fff !important; }
.stTextArea textarea { background:#f3f2ef !important; color:#161616 !important; border-radius:18px !important;
    font-family:'Noto Sans Sinhala','Iskoola Pota',sans-serif !important; font-size:16px !important; line-height:1.8 !important; }
.stTextArea [data-baseweb="textarea"], .stTextArea [data-baseweb="base-input"] { border-radius:18px !important; border-color:#e2e1dc !important; background:#f3f2ef !important; }
[data-baseweb="select"] > div { background:#f3f2ef !important; border-radius:14px !important; border-color:#e2e1dc !important; }
table.mc { width:100%; border-collapse:collapse; font-size:15px; } table.mc td { padding:12px 8px; border-bottom:1px solid #e2e1dc; vertical-align:top; }
table.mc td:first-child { color:#6b6a65; font-weight:500; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ============================================================ data and helpers
@st.cache_resource(show_spinner="Loading the model...")
def detector():
    return get_detector()


@st.cache_data(max_entries=64, show_spinner=False)
def analyse_cached(text: str, domain):
    return detector().analyse(text, domain=domain)


@st.cache_data
def table(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(DASH / name, **kw)


@st.cache_data
def summary() -> dict:
    return json.loads((DASH / "summary.json").read_text(encoding="utf-8"))


@st.cache_data
def examples() -> list[dict]:
    return json.loads((ROOT / "data" / "demo" / "examples.json").read_text(encoding="utf-8"))["examples"]


def card(title: str = "", sub: str = "", info: bool = True, marker: bool = True):
    """Marks the current container as a card (styled by CSS) and writes its header."""
    head = ""
    if title:
        head = f'<div class="card-title">{title}{" <span class=info>i</span>" if info else ""}<span class="card-sub">{sub}</span></div>'
    st.markdown(f'{"<span class=card></span>" if marker else ""}{head}', unsafe_allow_html=True)


def fmt_pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def chip(delta: float, unit: str = "pts", good_when_up: bool = True, d: int = 1) -> str:
    if abs(delta) < 10 ** (-d) / 2:
        return f'<span class="chip chip-flat">= 0 {unit}</span>'
    up = delta > 0
    cls = "chip-up" if up == good_when_up else "chip-down"
    return f'<span class="chip {cls}">{"&#8593;" if up else "&#8595;"} {abs(delta):.{d}f} {unit}</span>'


def fig_style(fig: go.Figure, h: int = 320, legend: bool = False, **kw) -> go.Figure:
    layout = dict(height=h, margin=dict(l=4, r=8, t=34 if legend else 8, b=4), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                  font=dict(family=FONT, size=13, color=INK2), showlegend=legend, barcornerradius=12,
                  legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(color=INK, size=13), bgcolor="rgba(0,0,0,0)"),
                  hoverlabel=dict(bgcolor=INK, bordercolor=INK, font=dict(color="#fff", family=FONT, size=13)))
    fig.update_layout(**(layout | kw))
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=LINE, tickfont=dict(color=INK2), title_font=dict(color=INK2), automargin=True)
    fig.update_yaxes(gridcolor=LINE, griddash="dash", zeroline=False, tickfont=dict(color=INK2), title_font=dict(color=INK2), automargin=True)
    return fig


def show(fig):
    st.plotly_chart(fig, use_container_width=True, theme=None, config={"displayModeBar": False})


# ============================================================ small SVG charts
def svg_minibars(values, dark=False, w=96, h=74):
    n, gap = len(values), 8
    bw = (w - gap * (n - 1)) / n
    vmax = max(values) or 1
    out = []
    for i, v in enumerate(values):
        bh = max(h * v / vmax, 6)
        last = i == n - 1
        fill = ("#ffffff" if last else "#8c8b85") if dark else (INK if last else "#a5a49e")
        out.append(f'<rect x="{i * (bw + gap):.1f}" y="0" width="{bw:.1f}" height="{h}" rx="{bw / 2:.1f}" fill="{"#2a2a28" if dark else "#c9c8c2"}"/>')
        out.append(f'<rect x="{i * (bw + gap):.1f}" y="{h - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="{bw / 2:.1f}" fill="{fill}"/>')
    return f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">{"".join(out)}</svg>'


def svg_curve(xs, ys, w=140, h=70):
    pts = [(x * w, h - y * (h - 8) - 4) for x, y in zip(xs, ys)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    ex, ey = pts[-1]
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}"><defs><linearGradient id="ga" x1="0" y1="0" x2="0" y2="1">'
            f'<stop offset="0" stop-color="#161616" stop-opacity=".16"/><stop offset="1" stop-color="#161616" stop-opacity="0"/></linearGradient></defs>'
            f'<polygon points="0,{h} {line} {w},{h}" fill="url(#ga)"/><polyline points="{line}" fill="none" stroke="#161616" stroke-width="2.4" '
            f'stroke-linejoin="round"/><circle cx="{ex:.1f}" cy="{ey:.1f}" r="4.5" fill="#fbfbfa" stroke="#161616" stroke-width="2.4"/></svg>')


def svg_ring(frac, label, w=80):
    r, c = 31, w / 2
    circ = 2 * math.pi * r
    return (f'<svg width="{w}" height="{w}" viewBox="0 0 {w} {w}"><circle cx="{c}" cy="{c}" r="{r}" fill="none" stroke="#c4c3bd" stroke-width="7"/>'
            f'<circle cx="{c}" cy="{c}" r="{r}" fill="none" stroke="#161616" stroke-width="7" stroke-linecap="round" '
            f'stroke-dasharray="{circ * frac:.1f} {circ:.1f}" transform="rotate(-90 {c} {c})"/><text x="{c}" y="{c + 5}" text-anchor="middle" '
            f'font-size="14" font-weight="600" fill="#161616" font-family="Inter,sans-serif">{label}</text></svg>')


def svg_gauge(value: float, dark: bool = True, size: int = 400, sub: str = "", badge: str = "", show_value: bool = True):
    """Semicircular gauge with ticks; value in 0..1."""
    cx, cy, r = size / 2, size * 0.56, size * 0.36
    a0, sweep = 200.0, 220.0

    def pt(a, rr):
        return cx + rr * math.cos(math.radians(a)), cy - rr * math.sin(math.radians(a))

    def arc(a_from, a_to, rr):
        (x1, y1), (x2, y2) = pt(a_from, rr), pt(a_to, rr)
        return f"M {x1:.1f} {y1:.1f} A {rr} {rr} 0 {1 if (a_from - a_to) > 180 else 0} 1 {x2:.1f} {y2:.1f}"

    av = a0 - sweep * max(min(value, 1), 0.0001)
    track, txt, sub_c = ("#2b2b29", "#ffffff", "#bdbcb7") if dark else ("#e4e3de", INK, INK2)
    ticks = []
    for i in range(45):
        a = a0 - sweep * i / 44
        major = i % 4 == 0
        (x1, y1), (x2, y2) = pt(a, r + 27), pt(a, r + (41 if major else 35))
        col = ("#ffffff" if a >= av else "#55554f") if dark else (INK if a >= av else "#c9c8c2")
        ticks.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="{3 if major else 2}" stroke-linecap="round"/>')
    kx, ky = pt(av, r)
    end = "#ffffff" if dark else "#161616"
    grad = f'<linearGradient id="gg{int(dark)}" x1="0" y1="1" x2="1" y2="0"><stop offset="0" stop-color="#8c8b85"/><stop offset="1" stop-color="{end}"/></linearGradient>'
    badge_svg = ""
    if badge:
        badge_svg = (f'<rect x="{cx + 60}" y="{cy - 46}" rx="15" width="72" height="30" fill="{"#173a26" if dark else "#d6ecdd"}"/>'
                     f'<text x="{cx + 96}" y="{cy - 25}" text-anchor="middle" font-size="15" font-weight="600" fill="{"#7be3a3" if dark else "#13663a"}" '
                     f'font-family="Inter,sans-serif">{badge}</text>')
    val = (f'<text x="{cx - (10 if badge else 0)}" y="{cy - 12}" text-anchor="middle" font-size="66" font-weight="600" fill="{txt}" '
           f'font-family="Inter,sans-serif" letter-spacing="-2">{100 * value:.0f}</text>') if show_value else ""
    return (f'<svg viewBox="0 0 {size} {size * 0.74:.0f}" width="100%" style="max-height:330px"><defs>{grad}</defs>{"".join(ticks)}'
            f'<path d="{arc(a0, a0 - sweep, r)}" fill="none" stroke="{track}" stroke-width="30" stroke-linecap="round"/>'
            f'<path d="{arc(a0, av, r)}" fill="none" stroke="url(#gg{int(dark)})" stroke-width="30" stroke-linecap="round"/>'
            f'<circle cx="{kx:.1f}" cy="{ky:.1f}" r="19" fill="{"#161616" if dark else "#fbfbfa"}" stroke="{end}" stroke-width="6"/>'
            f'<circle cx="{kx:.1f}" cy="{ky:.1f}" r="6" fill="{end}"/>{val}{badge_svg}'
            f'<text x="{cx}" y="{cy + 26}" text-anchor="middle" font-size="17" fill="{sub_c}" font-family="Inter,sans-serif">{sub}</text></svg>')


# ============================================================ header
s = summary()
st.markdown(f"""
<div class="topbar">
  <div class="brand"><img class="brand-mark" src="data:image/png;base64,{LOGO}" alt="Heli logo"/>
    <div class="brand-name">Heli<div class="brand-sub">Sinhala AI-Text Detector</div></div></div>
  <div class="pill-info"><span class="dot"></span><b>{fmt_pct(s['test']['accuracy'])}</b> accuracy on 1,350 unseen test texts</div>
</div>""", unsafe_allow_html=True)


# ============================================================ detector
def highlight(words) -> str:
    vmax = max((abs(v) for _, v in words), default=1) or 1
    spans = []
    for w, v in words:
        a = min(abs(v) / vmax, 1) * 0.55
        spans.append(f'<span title="{v:+.3f} log-odds" style="background:rgba({AI_RGB if v > 0 else HU_RGB},{a:.2f})">{html.escape(w)}</span>')
    return f'<div class="si-text">{" ".join(spans)}</div>'


def detector_tab():
    ex = examples()
    left, right = st.columns([1.25, 1], gap="small")
    with left:
        with st.container():
            card("Check a text", "Sinhala, at least 50 words", info=False)
            a, b = st.columns([1, 1.1])
            pick = a.selectbox("Example", ["Paste your own text"] + [e["title"] for e in ex], label_visibility="collapsed")
            if pick != "Paste your own text":
                e = next(e for e in ex if e["title"] == pick)
                if st.session_state.get("loaded") != pick:
                    st.session_state.update(text=e["text"], domain=e["domain"], loaded=pick)
            keys = ["unknown"] + list(DOMAINS)
            with b:
                domain = st.radio("Kind of text", keys, horizontal=True,
                                  format_func=lambda k: {"unknown": "Not sure", "news": "News", "wikipedia": "Formal", "social_media": "Social"}[k],
                                  index=keys.index(st.session_state.get("domain", "unknown")))
            text = st.text_area("Text", key="text", height=262, placeholder="මෙහි සිංහල පාඨය ඇතුළත් කරන්න...", label_visibility="collapsed")
            st.button("Analyse", type="primary", disabled=not text.strip(), key="go")
            st.markdown('<div class="note">The result is evidence for a person to weigh, never proof. Texts are processed in memory and not stored.</div>',
                        unsafe_allow_html=True)
    run = text.strip() and (st.session_state.get("go") or st.session_state.get("loaded"))
    r = analyse_cached(text, None if domain == "unknown" else domain) if run else None

    with right:
        with st.container():
            card("Result", "", info=False)
            if r is None:
                st.markdown(svg_gauge(0.5, dark=False, sub="waiting for a text", show_value=False), unsafe_allow_html=True)
                st.markdown('<div class="note">Paste a text or choose an example. You get a calibrated probability, a cautious verdict and the words '
                            'that drove the decision.</div>', unsafe_allow_html=True)
            else:
                p = r["probability_ai"]
                verdict = r["verdict"][0].upper() + r["verdict"][1:]
                st.markdown(f'<div class="verdict">{verdict}</div><div class="card-sub">{r["n_words"]} words analysed</div>', unsafe_allow_html=True)
                if r["status"] == "ok":
                    st.markdown(svg_gauge(p, dark=False, sub="% chance of AI"), unsafe_allow_html=True)
                names = {"nbsvm_char": "char NB-SVM", "nbsvm_word": "word NB-SVM", "lightgbm_tuned": "LightGBM"}
                rows = "".join(f'<div class="row-item"><span style="width:110px">{names[k]}</span><div class="bar-track"><div class="bar-fill" '
                               f'style="width:{100 * v:.0f}%;background:{INK if v >= .5 else "#9a9993"}"></div></div><b>{100 * v:.0f}%</b></div>'
                               for k, v in r["members"].items())
                st.markdown(f'<div class="card-sub" style="margin-top:4px">The three member models (before calibration)</div>{rows}', unsafe_allow_html=True)
                st.markdown("".join(f'<div class="warn">{html.escape(w)}</div>' for w in r["warnings"]), unsafe_allow_html=True)

    if r is not None:
        st.markdown('<div style="height:6px"></div>', unsafe_allow_html=True)
        with st.container():
            card("Why this verdict", "orange pushes towards AI, blue towards human; hover a word for its exact contribution", info=False)
            st.markdown(highlight(r["explanation"]["words"]), unsafe_allow_html=True)
            words = pd.DataFrame(r["explanation"]["words"], columns=["w", "v"]).groupby("w").v.sum()
            c1, c2 = st.columns(2, gap="large")
            for c, title, ser in [(c1, "Strongest evidence for AI", words[words > 0].nlargest(8)),
                                  (c2, "Strongest evidence for human", words[words < 0].nsmallest(8))]:
                rows = "".join(f'<div class="word-row"><span>{html.escape(w)}</span><b>{v:+.3f}</b></div>' for w, v in ser.items()) or '<div class="note">none</div>'
                c.markdown(f'<div style="font-weight:600;margin:14px 0 4px">{title}</div>{rows}', unsafe_allow_html=True)
            st.markdown('<div class="note" style="margin-top:14px">These are the model\'s actual computations: exact NB-SVM weights and TreeSHAP for LightGBM, '
                        'averaged over the three members, in log-odds. Notebook 07 checked them: deleting the 5 most highlighted words lowers the '
                        'confidence by 29 points, against 1 point for 5 random words. AI Sinhala tends to be formal "textbook" Sinhala (මෙම, ඇත, සහ); '
                        'people write less formally and often use non-standard spellings (සදහා, තුල, වු).</div>', unsafe_allow_html=True)


# ============================================================ dashboard
DOM_LABEL = {"all": "All texts", "news": "News", "wikipedia": "Wikipedia", "social_media": "Social media"}


def kpi(cls, label, value, delta_html, sub, viz, foot):
    return (f'<div class="kpi {cls}"><div><div class="kpi-label">{label} <span class="info">i</span></div>'
            f'<div class="kpi-body"><div><div class="kpi-value">{value}</div><div class="kpi-delta">{delta_html}<span class="kpi-sub">{sub}</span></div></div>'
            f'<div>{viz}</div></div></div><div class="kpi-foot">{foot}</div></div>')


def dashboard_tab():
    tm = table("test_models.csv").set_index("model")
    sl = table("test_slices.csv")
    top_l, top_r = st.columns([3, 1.1])
    with top_l:
        st.markdown('<div style="font-size:44px;font-weight:700;letter-spacing:-0.035em;margin:0 0 10px">Dashboard</div>', unsafe_allow_html=True)
        dom = st.radio("Domain", list(DOM_LABEL), format_func=DOM_LABEL.get, horizontal=True, key="dom")
    with top_r:
        st.markdown('<div style="height:14px"></div><div style="text-align:right"><span class="pill-info">Locked test split &middot; 1,350 texts '
                    '&middot; opened once</span></div><div style="height:16px"></div>', unsafe_allow_html=True)
        st.download_button("Export test metrics", tm.round(4).to_csv(), file_name="test_metrics.csv", use_container_width=True)
    st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)

    # ---- KPI row
    allm = s["test"]
    m = allm if dom == "all" else s["test_by_domain"][dom]
    dom_row = sl[(sl.slice == "domain") & (sl.value == dom)]
    fpr = tm.loc["final ensemble", "fpr"] if dom == "all" else float(dom_row["false accusation rate"].iloc[0])
    n_txt = 1350 if dom == "all" else int(dom_row.texts.iloc[0])
    rule, nb = tm.loc["single style rule"], tm.loc["char NB-SVM"]
    if dom == "all":
        d_acc, s_acc = chip(100 * (m["accuracy"] - rule["accuracy"])), "vs best simple rule"
        d_auc, s_auc = chip(m["roc_auc"] - rule["roc_auc"], "", d=3), "vs simple rule"
        d_rec, s_rec = chip(100 * (m["recall"] - nb["recall"])), "vs NB-SVM alone"
        d_fpr, s_fpr = chip(100 * (fpr - nb["fpr"]), good_when_up=False), "vs NB-SVM alone"
    else:
        d_acc, s_acc = chip(100 * (m["accuracy"] - allm["accuracy"])), "vs all texts"
        d_auc, s_auc = chip(m["roc_auc"] - allm["roc_auc"], "", d=3), "vs all texts"
        d_rec, s_rec = chip(100 * (m["recall"] - allm["recall"])), "vs all texts"
        d_fpr, s_fpr = chip(100 * (fpr - tm.loc["final ensemble", "fpr"]), good_when_up=False), "vs all texts"
    rf = table("test_roc.csv").query("model == 'final ensemble'")
    lb = sl[sl.slice == "length band"]
    order = ["single style rule", "logistic regression", "tuned LightGBM", "char NB-SVM", "final ensemble"]
    cards = [
        kpi("kpi-dark", "Accuracy", fmt_pct(m["accuracy"]), d_acc, s_acc, svg_minibars([tm.loc[k, "accuracy"] - .5 for k in order], dark=True),
            f"{n_txt:,} test texts &middot; bars: simple rule to final model"),
        kpi("kpi-white", "ROC-AUC", f'{m["roc_auc"]:.3f}', d_auc, s_auc, svg_curve(rf.fpr.values ** .5, rf.tpr.values), "Ranking quality, any threshold"),
        kpi("kpi-muted", "AI texts caught", fmt_pct(m["recall"]), d_rec, s_rec, svg_ring(m["precision"], fmt_pct(m["precision"], 0)),
            "Ring: AI verdicts that were right"),
        kpi("kpi-muted2", "Humans wrongly flagged", fmt_pct(fpr), d_fpr, s_fpr, svg_minibars(list(lb["false accusation rate"].fillna(0))[::-1]),
            "Bars: by length, long to short texts"),
    ]
    for c, h_ in zip(st.columns(4, gap="small"), cards):
        c.markdown(h_, unsafe_allow_html=True)
    st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)

    # ---- hero row: gauge + model comparison
    g, chart = st.columns([1, 1.55], gap="small")
    by_dom = {d: v["accuracy"] for d, v in s["test_by_domain"].items()}
    gain = 100 * (m["accuracy"] - rule["accuracy"])
    g.markdown(f"""<div class="hero"><h3>Detector score <span class="info">i</span></h3>
        <div style="margin:10px 6px 0">{svg_gauge(m["accuracy"], dark=True, sub="texts in 100 judged correctly", badge=f"&#8593; {gain:.0f}")}</div>
        <div class="hero-title">Well ahead of the simple baseline</div>
        <p>News ({fmt_pct(by_dom['news'], 0)}) and Wikipedia ({fmt_pct(by_dom['wikipedia'], 0)}) are strong; social media ({fmt_pct(by_dom['social_media'], 0)})
        is the weak spot: short texts without punctuation. The badge is the gain in points over the best single style rule.</p></div>""",
               unsafe_allow_html=True)
    with chart:
        with st.container():
            card()
            h1, h2 = st.columns([1.6, 1])
            with h1:
                card("Model comparison", "accuracy, measured from the 50% chance level", marker=False)
            with h2:
                view = st.radio("view", ["Test set", "Cross-validation"], horizontal=True, key="cmpview")
            if view == "Test set":
                names, acc = order, [tm.loc[k, "accuracy"] for k in order]
                hover = [f"<b>{k}</b><br>accuracy {fmt_pct(tm.loc[k, 'accuracy'])}<br>ROC-AUC {tm.loc[k, 'roc_auc']:.3f}<br>F1 {tm.loc[k, 'f1']:.3f}" for k in names]
                yr, dt = [50, 100], 10
            else:
                cv = table("cv_10x5_summary.csv").set_index("model")
                names = ["NB-SVM (word)", "LightGBM (tuned)", "NB-SVM (char)", "vote char NB-SVM + LightGBM", "final ensemble (vote of 3)"]
                acc = [cv.loc[k, "accuracy"] for k in names]
                hover = [f"<b>{k}</b><br>accuracy {fmt_pct(cv.loc[k, 'accuracy'], 2)} &plusmn; {100 * cv.loc[k, 'sd']:.2f}<br>"
                         f"better than NB-SVM in {int(cv.loc[k, 'folds better'])} of 50 folds" for k in names]
                yr, dt = [78, 90], 2
            short = {"final ensemble (vote of 3)": "final ensemble", "vote char NB-SVM + LightGBM": "vote of 2", "single style rule": "simple rule",
                     "logistic regression": "logistic reg."}
            last = len(names) - 1
            fig = go.Figure(go.Bar(x=[short.get(n, n) for n in names], y=[100 * (a - .5) for a in acc], base=50, width=.46, hovertext=hover, hoverinfo="text",
                                   marker=dict(color=[INK if i == last else "#d6d5cf" for i in range(len(names))],
                                               pattern=dict(shape=["" if i == last else "/" for i in range(len(names))], fgcolor="#8f8e88", bgcolor="#d6d5cf", size=9, solidity=.36)),
                                   text=[fmt_pct(a) for a in acc], textposition="outside", textfont=dict(color=INK, size=13)))
            mean = sum(acc) / len(acc)
            fig.add_hline(y=100 * mean, line=dict(color=INK3, dash="dash", width=1.2),
                          annotation=dict(text=f"avg {fmt_pct(mean)}", bgcolor="#efeeea", font=dict(color=INK, size=12), xanchor="right", x=1))
            show(fig_style(fig, h=392, yaxis=dict(range=yr, ticksuffix="%", dtick=dt)))

    st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
    # ---- heatmap + outcomes donut
    hcol, dcol = st.columns([1.55, 1], gap="small")
    with hcol:
        with st.container():
            hm = table("test_heatmap.csv")
            bands = ["≤ 25", "26–50", "51–100", "101–200", "201–500"]
            ramp = [(0.95, "#161616", "#fff"), (0.90, "#55544f", "#fff"), (0.85, "#8c8b85", "#fff"), (0.80, "#b5b4ae", INK), (0.0, "#d3d2cc", INK)]
            cells = ['<div></div>'] + [f'<div class="hm-h">{b} words</div>' for b in bands]
            for d in ["news", "wikipedia", "social_media"]:
                cells.append(f'<div class="hm-r">{DOM_LABEL[d]}</div>')
                for b in bands:
                    row = hm[(hm.domain == d) & (hm["length band"] == b)].iloc[0]
                    if row.texts == 0:
                        cells.append('<div class="hm-c hm-empty">no texts</div>')
                    else:
                        bg, fg = next((c, f) for t, c, f in ramp if row.accuracy >= t)
                        cells.append(f'<div class="hm-c" style="background:{bg};color:{fg}" title="{int(row.texts)} texts">{100 * row.accuracy:.0f}%</div>')
            legend = "".join(f'<span class="legend-sq" style="background:{c}"></span>' for _, c, _ in ramp[::-1])
            st.markdown(f'<span class="card"></span><div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px">'
                        f'<div class="card-title">Accuracy by domain and length <span class="info">i</span></div>'
                        f'<div class="card-sub">&lt; 80% {legend} 95%+</div></div><div class="hm">{"".join(cells)}</div>'
                        f'<div class="note" style="margin-top:16px">Within a domain, accuracy barely changes with length: the low accuracy of short texts '
                        f'overall comes mostly from social media, where short texts are concentrated. Cutting the same long texts short does hurt '
                        f'(see Robustness), so texts under 50 words get no verdict.</div>', unsafe_allow_html=True)
    with dcol:
        with st.container():
            card("Test outcomes", "1,350 texts, threshold 0.5")
            oc = table("test_outcomes.csv", index_col=0)["texts"]
            cols3 = ["#161616", "#a5a49e", "#d3d2cc"]
            a, b = st.columns([1, 1.15])
            fig = go.Figure(go.Pie(values=oc.values, labels=oc.index, hole=.74, sort=False, direction="clockwise",
                                   marker=dict(colors=cols3, line=dict(color=CARD, width=4)),
                                   textinfo="none", hovertemplate="%{label}: %{value} texts<extra></extra>"))
            fig.add_annotation(text=f"<b>{100 * oc['correct'] / oc.sum():.1f}%</b><br><span style='font-size:13px;color:{INK2}'>correct</span>",
                               showarrow=False, font=dict(size=26, color=INK, family=FONT))
            with a:
                show(fig_style(fig, h=226, margin=dict(l=0, r=0, t=0, b=0)))
            items = "".join(f'<div class="row-item"><span><span class="legend-sq" style="background:{c}"></span>&nbsp; {k}</span><b>{v:,}</b></div>'
                            for (k, v), c in zip(oc.items(), cols3))
            b.markdown(f'<div style="margin-top:34px">{items}</div>', unsafe_allow_html=True)
            st.markdown('<div class="note">Missed AI texts are mostly paraphrases that copy the human original almost word for word; '
                        'false accusations are mostly short or very formal human texts.</div>', unsafe_allow_html=True)

    # ---- details
    st.markdown('<div style="height:24px"></div><div style="font-size:28px;font-weight:700;letter-spacing:-0.02em;margin-bottom:10px">Details</div>',
                unsafe_allow_html=True)
    sec = st.radio("section", ["Model selection", "Test results", "Robustness", "Explainability", "Data"], horizontal=True, key="sec")
    st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)
    {"Model selection": sec_models, "Test results": sec_test, "Robustness": sec_robust, "Explainability": sec_xai, "Data": sec_data}[sec]()


def sec_models():
    c1, c2 = st.columns(2, gap="small")
    sc = table("cv_screening.csv")
    with c1:
        with st.container():
            card("Screening of 13 models", "5×2 source-grouped CV, before tuning")
            fig = go.Figure()
            base = sc.model.isin(["style features + LR", "single style rule", "majority class"])
            groups = [("lecture model (comparison)", sc["lecture model"], dict(color="#d6d5cf", pattern=HATCH)),
                      ("NB-SVM (main model, not in lectures)", ~sc["lecture model"] & ~base, dict(color=INK)),
                      ("simple baseline", base, dict(color="#8c8b85"))]
            for name, mask, marker in groups:
                d = sc[mask]
                fig.add_trace(go.Bar(x=100 * d.accuracy, y=d.model, orientation="h", name=name, marker=marker,
                                     error_x=dict(array=100 * d["accuracy sd"], color=INK3, thickness=1.2),
                                     hovertemplate="%{y}: %{x:.2f}%<extra></extra>"))
            fig.update_yaxes(categoryorder="array", categoryarray=sc.model.tolist()[::-1], tickfont=dict(color=INK))
            show(fig_style(fig, h=470, legend=True, bargap=.35, xaxis=dict(range=[45, 92], title="accuracy %")))
    with c2:
        with st.container():
            card("Ensemble test", "10×5 grouped CV, 50 folds per model")
            f = table("cv_10x5_folds.csv")
            cols = ["NB-SVM (word)", "LightGBM (tuned)", "NB-SVM (char)", "vote char NB-SVM + LightGBM", "final ensemble (vote of 3)"]
            fig = go.Figure()
            for i, col in enumerate(cols):
                last = i == len(cols) - 1
                c = INK if last else "#6b6a65"
                fig.add_trace(go.Box(x=100 * f[col], name=col.replace("final ensemble (vote of 3)", "final ensemble").replace("vote char NB-SVM + LightGBM", "vote of 2"),
                                     marker=dict(color=c, size=5), line=dict(color=c, width=1.5), fillcolor="rgba(22,22,22,.10)" if last else "rgba(140,139,133,.12)",
                                     boxpoints="all", jitter=.5, pointpos=0, hovertemplate="%{x:.2f}%<extra></extra>"))
            fig.update_yaxes(tickfont=dict(color=INK))
            show(fig_style(fig, h=470, xaxis=dict(title="accuracy % per fold")))
    with st.container():
        card("What was decided", "", info=False)
        sm = table("cv_10x5_summary.csv")
        rows = "".join(f'<tr><td>{r.model}</td><td>{100 * r.accuracy:.2f}%</td><td>{100 * r.sd:.2f}</td><td>{r._4:+.2f}</td><td>{int(r._5)} / 50</td>'
                       f'<td>{"" if pd.isna(r._6) else f"{r._6:.3g}"}</td></tr>' for r in sm.itertuples())
        st.markdown(f'<table class="mc"><tr><td><b>model</b></td><td><b>accuracy</b></td><td><b>sd</b></td><td><b>gain vs NB-SVM (pts)</b></td>'
                    f'<td><b>folds better</b></td><td><b>p, corrected t (unadjusted)</b></td></tr>{rows}</table>'
                    '<div class="note" style="margin-top:12px"><b>Main model, not from the lectures:</b> NB-SVM (Wang &amp; Manning, 2012), tuned with Optuna; '
                    'best single model. <b>Final model:</b> soft vote of char NB-SVM + word NB-SVM + tuned LightGBM: +1.0 point, better in 47 of 50 folds, '
                    'Holm-adjusted p = 0.012 (notebook 05). The design was fixed before this test ran. Lecture models (LightGBM, XGBoost, random forest, decision tree, logistic regression, linear SVM, k-NN, naive Bayes) are the comparisons.</div>',
                    unsafe_allow_html=True)


def sec_test():
    tm = table("test_models.csv").set_index("model")
    c1, c2 = st.columns(2, gap="small")
    with c1:
        with st.container():
            card("ROC curves", "test set; area in brackets")
            roc = table("test_roc.csv"); fig = go.Figure()
            styles = {"final ensemble": (INK, 3.2, "solid"), "char NB-SVM": ("#5f5e59", 2.4, "solid"), "tuned LightGBM": ("#5f5e59", 2.6, "dot"),
                      "logistic regression": ("#8c8b85", 2.4, "dash"), "single style rule": ("#8c8b85", 2.4, "dashdot")}
            for n, (c, w, d) in styles.items():
                gg = roc[roc.model == n]
                fig.add_trace(go.Scatter(x=gg.fpr, y=gg.tpr, name=f"{n} ({tm.loc[n, 'roc_auc']:.3f})", line=dict(color=c, width=w, dash=d)))
            show(fig_style(fig, h=430, legend=True, xaxis=dict(title="humans flagged as AI"), yaxis=dict(title="AI texts caught"),
                           legend_orientation="v", legend_x=.42, legend_y=.04, legend_yanchor="bottom", legend_bgcolor="rgba(251,251,250,.85)",
                           margin=dict(l=4, r=8, t=8, b=4)))
    with c2:
        with st.container():
            card("Calibration", "does 80% mean 80%?")
            cb = table("test_calibration.csv"); fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="perfect", line=dict(color="#8c8b85", dash="dot", width=1.6)))
            for v, (c, d) in {"before calibration": ("#77766f", "dash"), "after Platt scaling": (INK, "solid")}.items():
                gg = cb[cb.version == v]
                fig.add_trace(go.Scatter(x=gg["mean predicted"], y=gg["observed AI share"], name=v, mode="lines+markers",
                                         marker=dict(size=9, color=c, line=dict(color=CARD, width=2)), line=dict(color=c, dash=d, width=2.5)))
            show(fig_style(fig, h=430, legend=True, xaxis=dict(title="predicted probability of AI"), yaxis=dict(title="observed share of AI texts")))
    sl = table("test_slices.csv")
    for c, (key, lab) in zip(st.columns(4, gap="small"), {"domain": "By domain", "generator": "By generator", "generation_mode": "By generation mode",
                                                          "length band": "By length (words)"}.items()):
        gg = sl[sl.slice == key]
        with c:
            with st.container():
                card(lab, "accuracy", info=False)
                best = gg.accuracy.idxmax()
                x = gg.value.str.replace("_", " ").str.replace("mode a", "from title").str.replace("mode b", "paraphrase")
                fig = go.Figure(go.Bar(x=x, y=100 * gg.accuracy, width=.55, customdata=gg.texts,
                                       marker=dict(color=[INK if i == best else "#d6d5cf" for i in gg.index],
                                                   pattern=dict(shape=["" if i == best else "/" for i in gg.index], fgcolor="#8f8e88", bgcolor="#d6d5cf", size=8, solidity=.36)),
                                       text=[f"{100 * v:.0f}" for v in gg.accuracy], textposition="outside", textfont=dict(color=INK),
                                       hovertemplate="%{x}: %{y:.1f}% of %{customdata} texts<extra></extra>"))
                show(fig_style(fig, h=280, barcornerradius=9, yaxis=dict(range=[0, 115], showticklabels=False), xaxis=dict(tickangle=0)))
    with st.container():
        card("Confident answers are very accurate", "share of texts above a confidence level, and accuracy on them")
        cf = table("test_confidence.csv")
        fig = go.Figure([go.Bar(name="share of texts", x=cf.band, y=100 * cf["share of texts"], marker=dict(color="#d6d5cf", pattern=HATCH), width=.3),
                         go.Bar(name="accuracy on them", x=cf.band, y=100 * cf.accuracy, marker_color=INK, width=.3)])
        show(fig_style(fig, h=300, legend=True, barmode="group", yaxis=dict(range=[0, 105], ticksuffix="%")))
        st.markdown('<div class="note">On the test set the ensemble and NB-SVM have equal accuracy (difference −0.15 points, 95% CI −1.3 to +1.0) and the '
                    'ensemble has slightly better probabilities. It was fixed before the test, so it was not switched afterwards.</div>', unsafe_allow_html=True)


def sec_robust():
    r = table("robustness_unseen.csv")
    for c, test, ycol, title, sub in zip(st.columns(2, gap="small"), ["unseen generator", "unseen domain"],
                                         ["AI caught (held-out generator)", "accuracy (held-out domain)"],
                                         ["A generator never seen in training", "A domain never seen in training"], ["AI texts caught", "accuracy"]):
        gg = r[r.test == test]
        with c:
            with st.container():
                card(title, sub)
                x = gg["held out"].str.replace("_", " ")
                fig = go.Figure([go.Bar(name="seen in training", x=x, y=100 * gg["in-distribution reference"], marker=dict(color="#d6d5cf", pattern=HATCH), width=.3),
                                 go.Bar(name="left out of training", x=x, y=100 * gg[ycol], marker_color=INK, width=.3)])
                if test == "unseen domain":
                    fig.add_hline(y=50, line=dict(color=INK3, dash="dot"), annotation=dict(text="chance", font=dict(color=INK2)))
                show(fig_style(fig, h=330, legend=True, barmode="group", yaxis=dict(range=[0, 100], ticksuffix="%")))
    c1, c2 = st.columns(2, gap="small")
    with c1:
        with st.container():
            card("Same long texts, cut short", "644 test texts of 101–500 words")
            tr = table("robustness_truncation.csv"); fig = go.Figure()
            for col, c, d in [("accuracy", INK, "solid"), ("AI caught", "#5f5e59", "dash"), ("humans falsely accused", "#5f5e59", "dot")]:
                fig.add_trace(go.Scatter(x=tr["first N words"], y=100 * tr[col], name=col, mode="lines+markers", line=dict(color=c, dash=d, width=2.5),
                                         marker=dict(size=9, color=c, line=dict(color=CARD, width=2))))
            show(fig_style(fig, h=330, legend=True, xaxis=dict(type="category", title="words kept"), yaxis=dict(range=[0, 100], ticksuffix="%")))
    with c2:
        with st.container():
            card("Spelling attack", "changing 2–3 spellings per text")
            sp = table("robustness_spelling.csv")
            fig = go.Figure([go.Bar(name="before", x=sp.measured, y=100 * sp["rate before"], marker=dict(color="#d6d5cf", pattern=HATCH), width=.3),
                             go.Bar(name="after", x=sp.measured, y=100 * sp["rate after"], marker_color=INK, width=.3)])
            show(fig_style(fig, h=330, legend=True, barmode="group", yaxis=dict(range=[0, 100], ticksuffix="%")))
    with st.container():
        card("What this means", "", info=False)
        st.markdown('<div class="note" style="font-size:14.5px;line-height:1.7">It learned a <b>general AI style</b>: 74–85% of texts from a generator it never '
                    'saw are still caught. It <b>must be trained on the kind of text it is used on</b>: an unseen domain can fall to chance (social media 52%). '
                    '<b>Short texts raise false accusations</b> (8% to 35%), hence the 50-word rule. <b>Spelling is a weak point</b>: a few changed spellings '
                    'hide AI text (91% to 62% caught) or expose humans (0.7% to 10.7% accused).</div>', unsafe_allow_html=True)


def sec_xai():
    g = table("xai_global.csv")
    member = st.radio("member", ["word NB-SVM", "char NB-SVM"], horizontal=True, key="xaimember")
    for c, side in zip(st.columns(2, gap="small"), ["AI", "human"]):
        d = g[(g.member == member) & (g.side == side)].head(14).iloc[::-1]
        with c:
            with st.container():
                card(f"Most influential evidence for {side}", "weight × texts containing it")
                fig = go.Figure(go.Bar(x=d.impact.abs(), y=d.pattern.str.replace(" ", "␣"), orientation="h", width=.6,
                                       marker=dict(color=INK) if side == "AI" else dict(color="#d6d5cf", pattern=HATCH),
                                       customdata=d[["weight", "texts"]],
                                       hovertemplate="%{y}<br>weight %{customdata[0]:+.2f} log-odds<br>in %{customdata[1]} texts<extra></extra>"))
                show(fig_style(fig, h=470, barcornerradius=8, yaxis=dict(tickfont=dict(size=14, color=INK, family=FONT))))
    c1, c2 = st.columns([1.3, 1], gap="small")
    with c1:
        with st.container():
            card("Are the explanations faithful?", "drop in confidence after deleting words, 200 test texts")
            dl = table("xai_deletion.csv")
            fig = go.Figure([go.Bar(name=kind, x=gg.k.astype(str) + " words", y=100 * gg["drop"], width=.3,
                                    marker=dict(color=INK) if kind.startswith("expl") else dict(color="#d6d5cf", pattern=HATCH))
                             for kind, gg in dl.groupby("kind")])
            show(fig_style(fig, h=320, legend=True, barmode="group", yaxis=dict(title="points")))
    with c2:
        with st.container():
            card("Findings", "", info=False)
            st.markdown('<div class="note" style="font-size:14.5px;line-height:1.7"><b>AI</b> is recognised by formal "textbook" Sinhala (මෙම, ඇත, සහ, පිළිබඳව); '
                        '<b>human</b> writing by non-standard spelling (වු, සදහා, තුල, කල) and typing habits.<br><br>78% of the marker words from the EDA '
                        'hypothesis tests get a model weight pointing the same way (p = 6 × 10⁻⁹). LightGBM (TreeSHAP) shares 72 of its top 100 n-grams with '
                        'the NB-SVM.<br><br>Deleting the 5 highlighted words lowers confidence by 29 points, against 1 point for random words; LIME agrees '
                        '(ρ = 0.71).</div>', unsafe_allow_html=True)


def sec_data():
    d = table("dataset_overview.csv")
    c1, c2 = st.columns([1.4, 1], gap="small")
    with c1:
        with st.container():
            card("SAID-HAT", "8,994 texts: one human text and its AI twin per source")
            gq = d.groupby(["domain", "cls"]).texts.sum().unstack()
            fig = go.Figure([go.Bar(name="human", x=gq.index.str.replace("_", " "), y=gq["human"], marker=dict(color="#d6d5cf", pattern=HATCH), width=.3),
                             go.Bar(name="AI", x=gq.index.str.replace("_", " "), y=gq["AI"], marker_color=INK, width=.3)])
            show(fig_style(fig, h=330, legend=True, barmode="group"))
    with c2:
        with st.container():
            card("AI texts by generator", "")
            gen = table("dataset_generators.csv").groupby("generator").texts.sum()
            fig = go.Figure(go.Pie(values=gen.values, labels=gen.index, hole=.62, sort=False, marker=dict(colors=GREYS[:3], line=dict(color=CARD, width=4)),
                                   textinfo="percent", textfont=dict(color=["#fff", "#fff", "#fff"], size=13),
                                   hovertemplate="%{label}: %{value} texts<extra></extra>"))
            show(fig_style(fig, h=330, legend=True, legend_x=0, legend_y=-0.08, legend_yanchor="top", margin=dict(l=4, r=4, t=8, b=40)))
    with st.container():
        card("How the data was split", "", info=False)
        st.markdown('<div class="note" style="font-size:14.5px;line-height:1.7"><b>Development:</b> official train + validation, 7,644 texts, used for every '
                    'choice (source-grouped cross-validation). <b>Test:</b> official test split, 1,350 texts, opened once at the end. A human text and its AI twin '
                    'share a source, so they always stay on the same side: 0 source groups are shared between development and test. Social-media texts have no '
                    'punctuation in either class (removed by the dataset authors), which makes that domain the hardest.</div>', unsafe_allow_html=True)


# ============================================================ model card
def model_card_tab():
    meta = detector().meta
    rows = [
        ("Task", "Binary classification of Sinhala text: human-written (0) or AI-generated (1)"),
        ("Data", "SAID-HAT (CC BY-SA 4.0): 8,994 texts from news, Wikipedia and social media; AI texts by GPT-4o, Gemini 2.5 Pro and DeepSeek-V3"),
        ("Model", "Soft vote of char NB-SVM (2–5 character n-grams) + word NB-SVM (1–2 word n-grams, Sinhala tokeniser) + tuned LightGBM; Platt-calibrated"),
        ("Main (non-lecture) model", "NB-SVM, Wang &amp; Manning (2012)"),
        ("Preprocessing", f"remove copy/paste artefacts and invisible joiners; first {meta['preprocessing']['max_words']} words"),
        ("Test performance", f"accuracy {fmt_pct(meta['test']['accuracy'])} (95% CI 86.0–89.3), ROC-AUC {meta['test']['roc_auc']:.3f}, ECE {meta['test']['ece']:.3f}"),
        ("Intended use", "A signal for teachers, editors or moderators, <b>to weigh together with other evidence</b>"),
        ("Not for", f"automatic punishment or accusation; texts under {meta['policy']['min_words']} words; languages other than Sinhala"),
        ("Known limitations", "formal human writing can be flagged; near-copy AI paraphrases pass; changing a few spellings can flip results; "
                              "social media is the weakest domain (78%)"),
        ("Version", f"trained {meta['trained_at'][:10]} &middot; code version (git commit) {meta['git_commit']} &middot; "
                    f"MLflow run {meta['mlflow_run_id'][:8]}: these IDs link the deployed model to the exact code and training run"),
        ("API", "<code>POST /predict</code> with <code>{\"text\": \"...\", \"domain\": \"news\"}</code> returns the same result as JSON; docs at <code>/docs</code>"),
    ]
    with st.container():
        card("Model card", "", info=False)
        st.markdown('<table class="mc">' + "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows) + "</table>", unsafe_allow_html=True)


tabs = st.tabs(["Detector", "Dashboard", "Model card"])
with tabs[0]:
    detector_tab()
with tabs[1]:
    dashboard_tab()
with tabs[2]:
    model_card_tab()
