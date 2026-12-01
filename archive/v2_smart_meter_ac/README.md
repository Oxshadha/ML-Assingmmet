# Version 2 (archived): detecting air-conditioner use from smart-meter data

This folder holds the project's **second iteration**. It is kept for transparency, because its final finding shaped the choice of the current problem.

## What v2 did
* **Task:** detect whether a home runs an AC from 15-minute LECO smart-meter readings (RECON-SL, 45.6 M readings, 2,938 meters, 1,431 surveyed homes), explain why, and estimate the AC's energy and bill cost.
* **Model:** Explainable Boosting Machine on 22 solar-robust load-signature features, compared with logistic regression, a decision tree, SVM, k-NN, Random Forest, XGBoost, voting and stacking.
* **Notebooks 01–08:** data understanding, EDA and hypothesis tests, preprocessing and feature experiments (including a solar-shortcut test), model selection, test evaluation, explainable AI and real-world value. An app, an API, Docker and CI/CD were also built.

## Results on 282 unseen homes
* EBM: ROC-AUC 0.907, PR-AUC 0.750, best calibrated (Brier 0.074). Far better than average-consumption alone (PR-AUC 0.523).
* The #1 signal: the share of nights with at least 1 hour of continuous load above 0.8 kW (the AC compressor fingerprint).

## Why it was superseded
A final honesty check compared the model against the **strongest simple rule**: "at least 2% of nights contain a ≥ 1 h run above 0.8 kW".
* That single rule reached **F1 0.708 vs EBM's 0.667**. The difference is not significant, and when both flag the same number of homes their F1 is identical.
* EBM was better only at ranking homes (PR-AUC +0.06, significant).
* Most of the value came from *discovering* the signal, not from the model. The business case (a utility wanting AC detection) also could not be confirmed.

A new problem was therefore chosen with a stricter feasibility gate: **ML must clearly beat the strongest simple method before anything is built**. Of 12 candidates screened, detecting AI-generated Sinhala text passed (ML ROC-AUC 0.95 vs ≤ 0.59 for the best single rule).

The original README is in [README_v2.md](README_v2.md). The code in this folder is not maintained, and its import paths assume the old layout.
