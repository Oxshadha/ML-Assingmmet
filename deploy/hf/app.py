"""Heli on Hugging Face Spaces (Gradio SDK, free CPU): the same model, policy and exact explanations as the main app."""
import json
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
det = get_detector()
NAMES = {"nbsvm_char": "char NB-SVM", "nbsvm_word": "word NB-SVM", "lightgbm_tuned": "LightGBM"}


def analyse(text: str, kind: str):
    if not text or not text.strip():
        return "Paste a Sinhala text first.", None, {}, ""
    dom = {v: k for k, v in DOMAINS.items()}.get(kind)
    r = det.analyse(text, domain=dom)
    p = r["probability_ai"]
    verdict = f"## {r['verdict'][0].upper() + r['verdict'][1:]}\n"
    if r["status"] == "ok":
        verdict += f"**{100 * p:.0f}%** calibrated probability that the text is AI-generated · {r['n_words']} words"
    warnings = "\n".join(f"- {w}" for w in r["warnings"])
    words = r["explanation"]["words"]
    vmax = max((abs(v) for _, v in words), default=1) or 1
    highlighted = [(w + " ", ("AI" if v > 0 else "human") if abs(v) > 0.08 * vmax else None) for w, v in words]
    members = {NAMES[k]: v for k, v in r["members"].items()}
    return verdict, highlighted, members, warnings


with gr.Blocks(title="Heli · Sinhala AI-Text Detector", theme=gr.themes.Soft(primary_hue="orange", neutral_hue="stone")) as demo:
    gr.Image(str(ROOT / "app" / "assets" / "logo_circle.png"), show_label=False, height=110, width=110, container=False,
             show_download_button=False, show_fullscreen_button=False)
    gr.Markdown(f"# Heli: Sinhala AI-Text Detector\nIs a Sinhala text written by a person or by AI? "
                f"Test accuracy **{100 * META['test']['accuracy']:.1f}%** on 1,350 unseen texts (ROC-AUC {META['test']['roc_auc']:.3f}). "
                "The result is evidence for a person to weigh, never proof.")
    with gr.Row():
        with gr.Column(scale=3):
            text = gr.Textbox(label="Sinhala text (at least 50 words)", lines=12, placeholder="මෙහි සිංහල පාඨය ඇතුළත් කරන්න...")
            kind = gr.Radio(["Not sure"] + list(DOMAINS.values()), value="Not sure", label="Kind of text")
            btn = gr.Button("Analyse", variant="primary")
        with gr.Column(scale=2):
            verdict = gr.Markdown()
            members = gr.Label(label="The three member models (before calibration)", num_top_classes=3)
            warn = gr.Markdown()
    expl = gr.HighlightedText(label="Why: orange pushes towards AI, blue towards human (exact NB-SVM weights + TreeSHAP)",
                              color_map={"AI": "#f29a1f", "human": "#5b9bd5"}, combine_adjacent=False)
    gr.Examples([[e["text"], DOMAINS[e["domain"]]] for e in EXAMPLES], inputs=[text, kind],
                example_labels=[e["title"] for e in EXAMPLES], label="Examples from the SAID-HAT test split")
    btn.click(analyse, [text, kind], [verdict, expl, members, warn])
    gr.Markdown("Model: soft vote of char NB-SVM + word NB-SVM + tuned LightGBM, Platt-calibrated. "
                "Code and full dashboard: [github.com/Oxshadha/ML-Assingmmet](https://github.com/Oxshadha/ML-Assingmmet)")

if __name__ == "__main__":
    demo.launch()
