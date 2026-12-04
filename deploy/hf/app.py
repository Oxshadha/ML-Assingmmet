"""Heli on Hugging Face Spaces (Gradio SDK, free hardware): the same model, verdict policy and exact
explanations as the main Streamlit app, with the same look (light theme, cards, gauge, highlighted words)."""
import base64
import html
import json
import math
from pathlib import Path

import gradio as gr

try:  # the Space runs on ZeroGPU hardware, which needs one @spaces.GPU function; the model itself runs on CPU
    import spaces

    @spaces.GPU
    def _gpu_placeholder():
        return None
except ImportError:
    pass

from src.predict import DOMAINS, get_detector

ROOT = Path(__file__).resolve().parent
EXAMPLES = json.loads((ROOT / "data" / "demo" / "examples.json").read_text(encoding="utf-8"))["examples"]
META = json.loads((ROOT / "models" / "metadata.json").read_text(encoding="utf-8"))
LOGO = base64.b64encode((ROOT / "app" / "assets" / "logo_circle.png").read_bytes()).decode()
INK, INK2 = "#161616", "#6b6a65"
NAMES = {"nbsvm_char": "char NB-SVM", "nbsvm_word": "word NB-SVM", "lightgbm_tuned": "LightGBM"}
KINDS = {"Not sure": None, "News": "news", "Formal / Wikipedia": "wikipedia", "Social media": "social_media"}
det = get_detector()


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



def result_card(r=None) -> str:
    if r is None:
        return (f'<div class="card"><div class="card-title">Result</div>{svg_gauge(0.5, dark=False, sub="waiting for a text", show_value=False)}'
                '<p class="note">Paste a text or choose an example. You get a calibrated probability, a cautious verdict and the words that '
                'drove the decision.</p></div>')
    verdict = r["verdict"][0].upper() + r["verdict"][1:]
    out = f'<div class="card"><div class="card-title">Result</div><div class="verdict">{verdict}</div><div class="sub">{r["n_words"]} words analysed</div>'
    if r["status"] == "ok":
        out += svg_gauge(r["probability_ai"], dark=False, sub="% chance of AI")
    out += '<div class="sub" style="margin-top:6px">The three member models (before calibration)</div>'
    for k, v in r["members"].items():
        out += (f'<div class="row-item"><span style="width:118px">{NAMES[k]}</span><div class="bar-track"><div class="bar-fill" '
                f'style="width:{100 * v:.0f}%;background:{INK if v >= .5 else "#9a9993"}"></div></div><b>{100 * v:.0f}%</b></div>')
    out += "".join(f'<div class="warn">{html.escape(w)}</div>' for w in r["warnings"])
    return out + "</div>"


def explain_card(r=None) -> str:
    if r is None:
        return ""
    words = r["explanation"]["words"]
    vmax = max((abs(v) for _, v in words), default=1) or 1
    spans = " ".join(f'<span title="{v:+.3f}" style="background:rgba({"200,72,20" if v > 0 else "24,108,190"},{min(abs(v) / vmax, 1) * .55:.2f})">'
                     f"{html.escape(w)}</span>" for w, v in words)
    agg = {}
    for w, v in words:
        agg[w] = agg.get(w, 0) + v
    top = sorted(agg.items(), key=lambda x: -x[1])
    ai = "".join(f'<div class="word-row"><span>{html.escape(w)}</span><b>{v:+.3f}</b></div>' for w, v in top[:8] if v > 0)
    hu = "".join(f'<div class="word-row"><span>{html.escape(w)}</span><b>{v:+.3f}</b></div>' for w, v in top[::-1][:8] if v < 0)
    return (f'<div class="card"><div class="card-title">Why this verdict <span class="sub">orange pushes towards AI, blue towards human; '
            f'hover a word for its exact contribution</span></div><div class="si-text">{spans}</div><div class="cols">'
            f'<div><div class="col-title">Strongest evidence for AI</div>{ai or "<p class=note>none</p>"}</div>'
            f'<div><div class="col-title">Strongest evidence for human</div>{hu or "<p class=note>none</p>"}</div></div>'
            '<p class="note">Exact NB-SVM weights and TreeSHAP for LightGBM, averaged over the three members, in log-odds.</p></div>')


def analyse(text, kind):
    if not text or not text.strip():
        return result_card(), ""
    r = det.analyse(text, domain=KINDS.get(kind))
    return result_card(r), explain_card(r)


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Sinhala:wght@400;600&display=swap');
.gradio-container, .gradio-container * { font-family: Inter, 'Noto Sans Sinhala', system-ui, sans-serif !important; }
body, .gradio-container, .main, .wrap, .contain { background: #ecebe7 !important; color: #161616; }
.gradio-container { max-width: 100% !important; padding: 24px 40px !important; }
footer { display: none !important; }
.topbar { display:flex; align-items:center; justify-content:space-between; margin-bottom:8px; }
.brand { display:flex; align-items:center; gap:18px; } .brand img { width:80px; height:80px; border-radius:50%; }
.brand-name { font-size:30px; font-weight:700; letter-spacing:-0.02em; line-height:1.1; color:#161616; }
.brand-sub { font-size:17px; color:#6b6a65; }
.pill { background:#fbfbfa; border-radius:999px; padding:10px 18px; font-size:14px; color:#161616; }
.card { background:#fbfbfa; border-radius:28px; padding:24px 28px; color:#161616; }
.card-title { font-size:19px; font-weight:600; margin-bottom:6px; }
.sub, .note { color:#6b6a65; font-size:14px; font-weight:400; line-height:1.55; }
.verdict { font-size:30px; font-weight:700; letter-spacing:-0.02em; }
.row-item { display:flex; justify-content:space-between; align-items:center; padding:9px 0; border-bottom:1px solid #e2e1dc; font-size:14.5px; }
.bar-track { flex:1; height:8px; background:#e4e3de; border-radius:99px; margin:0 14px; overflow:hidden; } .bar-fill { height:100%; border-radius:99px; }
.warn { background:#f1ece2; border-radius:14px; padding:11px 14px; font-size:14px; color:#4a3b1e; margin-top:8px; }
.si-text { font-family:'Noto Sans Sinhala',sans-serif !important; font-size:17px; line-height:2.25; margin-top:8px; }
.si-text span { padding:3px 4px; border-radius:6px; font-family:'Noto Sans Sinhala',sans-serif !important; }
.cols { display:grid; grid-template-columns:1fr 1fr; gap:40px; margin:14px 0; } .col-title { font-weight:600; margin-bottom:4px; }
.word-row { display:flex; justify-content:space-between; padding:7px 0; border-bottom:1px solid #e2e1dc; font-size:15px; }
#input-card { background:#fbfbfa !important; border-radius:28px !important; padding:24px 28px !important; border:none !important; }
#input-card textarea { background:#f3f2ef !important; border-radius:18px !important; font-family:'Noto Sans Sinhala',sans-serif !important;
                       font-size:16px !important; line-height:1.8 !important; color:#161616 !important; }
#analyse { background:#161616 !important; color:#fff !important; border-radius:999px !important; font-weight:600 !important; }
.block, .form { background:transparent !important; border:none !important; box-shadow:none !important; }
label span, .label-wrap span { color:#55544f !important; background:transparent !important; }
"""

THEME = gr.themes.Base(primary_hue="neutral", neutral_hue="stone", radius_size="lg").set(
    body_background_fill="#ecebe7", block_background_fill="#fbfbfa", input_background_fill="#f3f2ef",
    button_primary_background_fill="#161616", button_primary_text_color="#ffffff")
FORCE_LIGHT = "() => { const u = new URL(window.location); if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u); } }"

with gr.Blocks(title="Heli · Sinhala AI-Text Detector", css=CSS, theme=THEME, js=FORCE_LIGHT) as demo:
    gr.HTML(f'<div class="topbar"><div class="brand"><img src="data:image/png;base64,{LOGO}" alt="Heli logo"/><div><div class="brand-name">Heli</div>'
            f'<div class="brand-sub">Sinhala AI-Text Detector</div></div></div><div class="pill"><b>{100 * META["test"]["accuracy"]:.1f}%</b> '
            f'accuracy on 1,350 unseen test texts</div></div>')
    with gr.Row(equal_height=False):
        with gr.Column(scale=5, elem_id="input-card"):
            gr.HTML('<div class="card-title" style="color:#161616">Check a text <span class="sub">Sinhala, at least 50 words</span></div>')
            text = gr.Textbox(show_label=False, lines=11, placeholder="මෙහි සිංහල පාඨය ඇතුළත් කරන්න...")
            kind = gr.Radio(list(KINDS), value="Not sure", label="Kind of text")
            btn = gr.Button("Analyse", elem_id="analyse")
            gr.Examples([[e["text"], {"news": "News", "wikipedia": "Formal / Wikipedia", "social_media": "Social media"}[e["domain"]]] for e in EXAMPLES],
                        inputs=[text, kind], example_labels=[e["title"] for e in EXAMPLES], label="Examples from the SAID-HAT test split")
            gr.HTML('<p class="note">The result is evidence for a person to weigh, never proof. Texts are processed in memory and not stored.</p>')
        with gr.Column(scale=4):
            result = gr.HTML(result_card())
    explanation = gr.HTML()
    btn.click(analyse, [text, kind], [result, explanation])
    gr.HTML('<p class="note" style="margin-top:16px">Model: soft vote of char NB-SVM + word NB-SVM + tuned LightGBM, Platt-calibrated · '
            'full dashboard: <a href="https://heli.oshadhakariyawasam.me">heli.oshadhakariyawasam.me</a></p>')

if __name__ == "__main__":
    demo.launch()
