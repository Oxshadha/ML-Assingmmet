"""Build (and optionally publish) the derived dataset of this project: SAID-HAT plus analysis columns.

The original texts, labels and official splits are kept unchanged. Added per text:
* text_clean               the exact model input (artefacts and invisible joiners removed, first 500 words)
* 9 style features         the hypotheses tested in notebook 02 (burstiness, non-standard spelling, ...)
* twin_word_jaccard        AI texts: word overlap with the paired human text (notebook 01); near_copy if >= 0.8
* cv_fold                  development texts: the source-grouped fold (seed 200) used for calibration in src.train
* p_ai_final, pred_final   test texts: calibrated probability and decision of the final model (notebook 06)

Licence: CC BY-SA 4.0, like SAID-HAT and its sources (share-alike).

Usage:  python -m src.publish_dataset                              # build into data/processed/said_hat_plus/
        python -m src.publish_dataset --publish USER/REPO_NAME     # build and upload (needs `huggingface-cli login`
                                                                   #  or the HF_TOKEN environment variable)
"""
from __future__ import annotations

import argparse
import json
import shutil

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import MODELS_DIR, PROCESSED_DIR, RAW_DIR
from src.download import load_raw
from src.style import FEATURES, style_features
from src.text import clean

OUT = PROCESSED_DIR / "said_hat_plus"


def jaccard(a: str, b: str) -> float:
    x, y = set(a.split()), set(b.split())
    return len(x & y) / max(len(x | y), 1)


def build() -> pd.DataFrame:
    df = load_raw()
    df["text_clean"] = df.text.map(clean)
    df["word_count_clean"] = df.text_clean.str.split().str.len()
    sf = pd.DataFrame([style_features(t) for t in df.text_clean])[FEATURES]
    df = pd.concat([df, sf.add_prefix("style_")], axis=1)

    human = df[df.label == 0].set_index("group").text
    df["twin_word_jaccard"] = [jaccard(t, human[g]) if (l == 1 and g in human.index) else np.nan for t, l, g in zip(df.text, df.label, df.group)]
    df["near_copy"] = df.twin_word_jaccard >= 0.8

    dev = df.split != "test"
    folds = np.full(len(df), -1)
    d = df[dev].reset_index()
    for k, (_, va) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=200).split(d.text_clean, d.label, d.domain + "|" + d.source_id)):
        folds[d.loc[va, "index"].values] = k
    df["cv_fold"] = folds

    meta = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))
    a, b = meta["calibration"]["a"], meta["calibration"]["b"]
    model = joblib.load(MODELS_DIR / "final_model.joblib")
    t = ~dev
    p = np.clip(model.predict_proba(df.loc[t, "text_clean"])[:, 1], 1e-6, 1 - 1e-6)
    df["p_ai_final"] = np.nan
    df.loc[t, "p_ai_final"] = 1 / (1 + np.exp(-(a * np.log(p / (1 - p)) + b)))
    df["pred_final"] = pd.array([pd.NA] * len(df), dtype="Int8")
    df.loc[t, "pred_final"] = (df.loc[t, "p_ai_final"] >= 0.5).astype("int8").values
    return df


def write(df: pd.DataFrame) -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "data").mkdir(parents=True)
    for split, g in df.groupby("split"):
        g.reset_index(drop=True).to_parquet(OUT / "data" / f"{split}.parquet", index=False)
    shutil.copy(RAW_DIR / "LICENSE", OUT / "LICENSE")
    t = df[df.split == "test"]
    acc = float((t.pred_final == t.label).mean())
    card = (PROCESSED_DIR.parent / "DATA_CARD.md").read_text(encoding="utf-8")
    (OUT / "README.md").write_text(card.replace("{{TEST_ACCURACY}}", f"{100 * acc:.1f}%"), encoding="utf-8")
    print(f"wrote {OUT} | rows: {df.split.value_counts().to_dict()} | test accuracy check {acc:.4f}")


def publish(repo_id: str) -> None:
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
    api.upload_folder(folder_path=str(OUT), repo_id=repo_id, repo_type="dataset", commit_message="SAID-HAT plus analysis columns")
    print(f"published: https://huggingface.co/datasets/{repo_id}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--publish", metavar="USER/REPO", help="upload to this Hugging Face dataset repo after building")
    args = ap.parse_args()
    write(build())
    if args.publish:
        publish(args.publish)


if __name__ == "__main__":
    main()
