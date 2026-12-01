# Version 1 (archived): predicting the monthly bill from a household survey

This folder holds the project's **first iteration**. It is kept for transparency, because the evidence it produced is what led to the current problem.

## What v1 did
* **Task:** predict a household's monthly electricity use (kWh) and PUCSL bill from survey answers: house, people, appliances, AC/fan/light use. Data: RECON-SL monthly bills (Jan–Oct 2024) linked to the wave-1 survey.
* **Model:** Explainable Boosting Machine, tuned with Optuna, plus NGBoost with conformal-calibrated 80% ranges. Compared against Ridge, a Decision Tree, Random Forest, XGBoost, voting and stacking.
* **Notebooks 01–09:** data understanding, EDA and hypothesis tests, preprocessing experiments, model selection with corrected statistical tests, test-set evaluation, explainable AI, complete metrics and change validation.

## Results on 805 unseen households
* EBM: MAE 50.2 kWh (95% CI 45–57), R² 0.38, MASE 0.70. This is typical of published survey-based models (R² ≈ 0.3–0.5).
* Detecting months above 180 kWh: ROC-AUC 0.87.

## Why it was superseded (notebook 09)
1. **With bill history, a simple rule wins.** Repeating last month's bill gives MAE **18 kWh** (R² 0.88). No survey model added anything on top of it.
2. **Its "what-if" effects were not reliable.** In a natural experiment, homes that really added an AC saw their bills rise by +34 kWh, but the model predicted +70. It learned partly from correlations between homes, not from cause and effect.
3. **Feasibility tests of alternative problems** on the same dataset's 15-minute smart-meter data found a problem where ML is clearly needed. Detecting AC use from load profiles reached ROC-AUC 0.89, against 0.76 for a simple baseline.

These findings are reported honestly and motivated the move to the current problem in the repository root.

The original README is in [README_v1.md](README_v1.md). The code in this folder is not maintained, and its import paths assume the old layout.
