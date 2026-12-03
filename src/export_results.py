"""Collect the results of notebooks 01-07 into small tables for the dashboard (reports/dashboard/).

The notebooks cache their raw results in reports/cache/ (not committed: it is large and can be
recomputed). This script turns them into the compact, committed tables the web app reads, so the
deployed app needs neither the raw data nor the caches.

Usage:  python -m src.export_results     (after running notebooks 05-07 and src.train)
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn import metrics as skm

from src.config import MODELS_DIR, REPORTS_DIR
from src.download import load_raw
from src.evaluation import corrected_ttest
from src.text import clean

CACHE, OUT = REPORTS_DIR / "cache", REPORTS_DIR / "dashboard"
SCREEN_NAMES = {"lightgbm": "LightGBM", "logreg": "logistic regression", "xgboost": "XGBoost", "linear_svm": "linear SVM",
                "nbsvm": "NB-SVM (char)", "random_forest": "random forest", "multinomial_nb": "multinomial NB",
                "complement_nb": "complement NB", "decision_tree": "decision tree", "knn": "k-nearest neighbours",
                "style_logreg": "style features + LR", "single_rule": "single style rule", "majority": "majority class"}
LECTURE = {"LightGBM", "logistic regression", "XGBoost", "random forest", "decision tree", "linear SVM", "k-nearest neighbours",
           "multinomial NB", "complement NB"}   # notebook 05 candidate table: covered (or partly covered) in the lectures


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def metrics(y, p):
    yh = (p >= .5).astype(int)
    return {"accuracy": skm.accuracy_score(y, yh), "precision": skm.precision_score(y, yh, zero_division=0),
            "recall": skm.recall_score(y, yh), "f1": skm.f1_score(y, yh), "mcc": skm.matthews_corrcoef(y, yh),
            "roc_auc": skm.roc_auc_score(y, p), "pr_auc": skm.average_precision_score(y, p),
            "brier": skm.brier_score_loss(y, p), "ece": ece(y, p), "fpr": float(((yh == 1) & (y == 0)).sum() / max((y == 0).sum(), 1))}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))
    a, b = meta["calibration"]["a"], meta["calibration"]["b"]
    cal = lambda p: 1 / (1 + np.exp(-(a * np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))) + b)))

    # ---- dataset overview (NB01)
    df = load_raw(); df["words"] = df.text.str.split().str.len()
    df["set"] = np.where(df.split == "test", "test (locked)", "development")
    ds = df.assign(cls=df.label.map({0: "human", 1: "AI"})).groupby(["set", "domain", "cls"]).agg(texts=("text", "size"), median_words=("words", "median")).reset_index()
    ds.to_csv(OUT / "dataset_overview.csv", index=False)
    df[df.label == 1].groupby(["domain", "generator", "generation_mode"]).size().rename("texts").reset_index().to_csv(OUT / "dataset_generators.csv", index=False)

    # ---- model screening (NB05, 5 x 2 grouped CV)
    rows = []
    for k, name in SCREEN_NAMES.items():
        r = pd.read_csv(CACHE / f"05_screen_{k}.csv")
        rows.append({"model": name, "lecture model": name in LECTURE, "accuracy": r.accuracy.mean(), "accuracy sd": r.accuracy.std(),
                     "roc_auc": r.ROC_AUC.mean(), "news": r.acc_news.mean(), "social media": r.acc_social_media.mean(),
                     "wikipedia": r.acc_wikipedia.mean(), "seconds per fit": r.sec_per_fit.mean()})
    pd.DataFrame(rows).sort_values("accuracy", ascending=False).to_csv(OUT / "cv_screening.csv", index=False)

    # ---- ensemble test (NB05, 10 x 5 grouped CV, corrected t-test vs char NB-SVM)
    rep = pd.concat([pd.read_csv(f).assign(file=f.stem) for f in sorted((CACHE / "05_rep10").glob("r*_k*.csv"))])
    rep["final ensemble (vote of 3)"] = rep[["nbsvm", "lightgbm_tuned", "word_nbsvm"]].mean(1)
    rep["vote char NB-SVM + LightGBM"] = rep[["nbsvm", "lightgbm_tuned"]].mean(1)
    cols = {"final ensemble (vote of 3)": "final ensemble (vote of 3)", "vote char NB-SVM + LightGBM": "vote char NB-SVM + LightGBM",
            "nbsvm": "NB-SVM (char)", "lightgbm_tuned": "LightGBM (tuned)", "word_nbsvm": "NB-SVM (word)"}
    fold = rep.groupby(["repeat", "fold"])[["y", *cols]].apply(lambda g: pd.Series({v: ((g[k] >= .5) == g.y).mean() for k, v in cols.items()}))
    fold.reset_index().to_csv(OUT / "cv_10x5_folds.csv", index=False)
    n_te = len(rep) / len(fold); n_tr = n_te * 4
    res = []
    for v in cols.values():
        t, p = corrected_ttest(fold[v].values, fold["NB-SVM (char)"].values, n_tr, n_te) if v != "NB-SVM (char)" else (np.nan, np.nan)
        res.append({"model": v, "accuracy": fold[v].mean(), "sd": fold[v].std(), "gain vs NB-SVM (points)": 100 * (fold[v] - fold["NB-SVM (char)"]).mean(),
                    "folds better": int((fold[v] > fold["NB-SVM (char)"]).sum()), "p (corrected t, unadjusted)": p})
    pd.DataFrame(res).to_csv(OUT / "cv_10x5_summary.csv", index=False)

    # ---- locked test set (NB06)
    tp = pd.read_csv(CACHE / "06_test_probs.csv")
    tp["final ensemble"] = cal(tp["final ensemble"].values)
    names = ["final ensemble", "char NB-SVM", "tuned LightGBM", "logistic regression", "single style rule"]
    y = tp.label.values
    pd.DataFrame([{"model": n, **metrics(y, tp[n].values)} for n in names]).to_csv(OUT / "test_models.csv", index=False)
    raw = pd.read_csv(CACHE / "06_test_probs.csv")["final ensemble"].values
    roc = []
    for n in names:
        fpr, tpr, _ = skm.roc_curve(y, tp[n]); keep = np.unique(np.linspace(0, len(fpr) - 1, 200).astype(int))
        roc += [{"model": n, "fpr": f, "tpr": t} for f, t in zip(fpr[keep], tpr[keep])]
    pd.DataFrame(roc).to_csv(OUT / "test_roc.csv", index=False)
    texts = df[df.split == "test"].set_index("text_id").text
    tp["words"] = tp.text_id.map(texts).str.split().str.len().clip(upper=500)
    tp["length band"] = pd.cut(tp.words, [0, 25, 50, 100, 200, 500], labels=["≤ 25", "26–50", "51–100", "101–200", "201–500"])
    sl = []
    for col in ["domain", "generator", "generation_mode", "length band"]:
        for v, g in tp.groupby(col, observed=True):
            yh = (g["final ensemble"] >= .5).astype(int)
            d = {"slice": col, "value": str(v), "texts": len(g), "accuracy": (yh == g.label).mean()}
            if g.label.nunique() == 2: d |= {"recall (AI caught)": yh[g.label == 1].mean(), "false accusation rate": yh[g.label == 0].mean()}
            elif g.label.iloc[0] == 1: d |= {"recall (AI caught)": yh.mean()}
            else: d |= {"false accusation rate": yh.mean()}
            sl.append(d)
    pd.DataFrame(sl).to_csv(OUT / "test_slices.csv", index=False)
    hm = tp.assign(correct=(tp["final ensemble"] >= .5) == tp.label).groupby(["domain", "length band"], observed=False).correct.agg(["mean", "size"])
    hm.rename(columns={"mean": "accuracy", "size": "texts"}).reset_index().to_csv(OUT / "test_heatmap.csv", index=False)
    err = pd.Series({"correct": int(((tp["final ensemble"] >= .5) == tp.label).sum()),
                     "false accusations": int(((tp["final ensemble"] >= .5) & (tp.label == 0)).sum()),
                     "missed AI texts": int(((tp["final ensemble"] < .5) & (tp.label == 1)).sum())})
    err.rename("texts").to_csv(OUT / "test_outcomes.csv")
    bins = np.linspace(0, 1, 11); cb = []
    for lab, p in [("before calibration", raw), ("after Platt scaling", tp["final ensemble"].values)]:
        idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
        cb += [{"version": lab, "bin": i, "mean predicted": p[idx == i].mean(), "observed AI share": y[idx == i].mean(), "texts": int((idx == i).sum())} for i in range(10) if (idx == i).any()]
    pd.DataFrame(cb).to_csv(OUT / "test_calibration.csv", index=False)
    p = tp["final ensemble"].values; conf = np.maximum(p, 1 - p)
    bands = [{"band": f"confidence ≥ {c}", "share of texts": (conf >= c).mean(), "accuracy": ((p >= .5) == y)[conf >= c].mean()} for c in (.5, .7, .8, .9, .95)]
    pd.DataFrame(bands).to_csv(OUT / "test_confidence.csv", index=False)
    cm = skm.confusion_matrix(y, (p >= .5).astype(int))
    pd.DataFrame(cm, index=["human", "AI"], columns=["predicted human", "predicted AI"]).to_csv(OUT / "test_confusion.csv")

    # ---- robustness (NB06 step 5)
    pd.read_csv(CACHE / "06_robustness.csv").to_csv(OUT / "robustness_unseen.csv", index=False)
    # NB06 step 5c/5d results (from the executed notebook 06, cells "controlled truncation" and "spelling attack")
    pd.DataFrame({"first N words": ["25", "50", "100", "full (101–500)"], "accuracy": [.722, .780, .837, .913],
                  "AI caught": [.822, .932, .949, .908], "humans falsely accused": [.361, .347, .256, .082]}).to_csv(OUT / "robustness_truncation.csv", index=False)
    pd.DataFrame({"attack": ["AI texts: standard → non-standard spelling", "human texts: non-standard → standard spelling"],
                  "texts changed": [456, 150], "rate before": [.910, .007], "rate after": [.618, .107],
                  "measured": ["AI caught", "humans falsely accused"]}).to_csv(OUT / "robustness_spelling.csv", index=False)

    # ---- explainability (NB07)
    final = joblib.load(MODELS_DIR / "final_model.joblib"); m = final.named_estimators_
    dev_clean = df[df.split != "test"].text.map(clean)
    glob = []
    for key, label in [("nbsvm_char", "char NB-SVM"), ("nbsvm_word", "word NB-SVM")]:
        vec, nb = m[key].steps[0][1], m[key].steps[-1][1]
        n_texts = np.asarray((vec.transform(dev_clean) > 0).sum(0)).ravel()
        t = pd.DataFrame({"pattern": vec.get_feature_names_out(), "weight": nb.r_ * nb.clf_.coef_[0], "texts": n_texts})
        t["impact"] = t.weight * t.texts            # NB07: total impact = weight x development texts containing it
        for side, s in [("AI", t.nlargest(25, "impact")), ("human", t.nsmallest(25, "impact"))]:
            glob += [{"member": label, "side": side, "pattern": r.pattern.replace("\n", "↵").replace("\xa0", "⍽"),
                      "weight": r.weight, "texts": int(r.texts), "impact": r.impact} for r in s.itertuples()]
    pd.DataFrame(glob).to_csv(OUT / "xai_global.csv", index=False)
    if (CACHE / "07_deletion.csv").exists():
        d = pd.read_csv(CACHE / "07_deletion.csv"); d["kind"] = np.where(d.how == "explanation", "explanation's top words", "random words")
        conf_ = lambda q, ai: np.where(ai, q, 1 - q)
        d["drop"] = conf_(d.p0, d.pred_ai) - conf_(d.p, d.pred_ai); d["flip"] = (d.p >= .5) != d.pred_ai
        d.groupby(["k", "kind"])[["drop", "flip"]].mean().reset_index().to_csv(OUT / "xai_deletion.csv", index=False)

    summary = {"test": meta["test"], "test_by_domain": meta["test_by_domain"], "dev_oof": meta["dev_oof"],
               "trained_at": meta["trained_at"], "git_commit": meta["git_commit"], "calibration": meta["calibration"]}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("dashboard tables:", sorted(f.name for f in OUT.iterdir()))


if __name__ == "__main__":
    main()
