# ⚡ Sri Lanka Household Electricity & Bill Predictor

Predicts a Sri Lankan household's **monthly electricity use (kWh)** and its **PUCSL domestic bill (LKR)** from simple questions about the home: its people, appliances, cooling, lighting and location. It also gives a **calibrated 80% likely range** and an **exact explanation** of each prediction.

Built on real data from about 4,000 LECO-area households (RECON-SL) with an **Explainable Boosting Machine (EBM)**, a glass-box model not covered in the lectures, plus **NGBoost** with conformal calibration for the uncertainty range.

| | Link |
|---|---|
| 🌐 **Live app** | _add the deployed URL here_ |
| 🔌 **API docs** | _add `<deployed URL>/api/docs` here_ |
| 📊 **Dataset** | [`data/processed/recon_sl_household_month.csv`](data/processed/recon_sl_household_month.csv) · [data card](data/DATA_CARD.md) |
| 📓 **Analysis** | [`notebooks/`](notebooks/) (7 notebooks, see below) |

---

## 1. Problem and relevance to Sri Lanka
Electricity tariffs in Sri Lanka rose sharply in 2022–2023 and have been revised several times since (most recently by PUCSL in May 2026). Households need to know **what their bill will be and which appliances and habits drive it**. Utilities can use the same model for demand planning and to spot unusual bills.

**Task:** regression. Predict billed kWh for one household-month from survey-style household features, then convert kWh to an LKR bill with the official tariff blocks.

## 2. Data
* **Source:** *Residential Electricity Consumption Dataset for Sri Lanka (RECON-SL)*: Algama, Fernando, Chandana, Dissanayake, Habaragamuwa, Ranage, Ramos & Amarasinghe (LIRNEasia et al.), IEEE DataPort, 2025. DOI [10.21227/n1dk-q860](https://dx.doi.org/10.21227/n1dk-q860). Licence CC BY 4.0.
* **Published processed dataset:** 39,497 household-months × 31 features, from 4,024 households (Jan–Oct 2024). See the [data card](data/DATA_CARD.md) for columns, cleaning steps and limitations.
* The raw 5 GB download is not stored in this repository. To rebuild from it, download from IEEE DataPort into `data/raw/` and run `python -m src.data_prep`.

## 3. Method: every decision is backed by an experiment
The analysis is a sequence of notebooks. Each step ends with an **Observation** (what the data showed) and a **Decision** (what we do next and why).

| Notebook | What it decides | Key evidence |
|---|---|---|
| [01 Data understanding](notebooks/01_data_understanding.ipynb) | target, months used, zero bills | Friedman test (seasonality), χ² (zeros ≠ solar), survey-relevance by month |
| [02 EDA & hypothesis tests](notebooks/02_eda_hypothesis_tests.ipynb) | which features matter, multicollinearity | Spearman + MI with Holm correction, Kruskal–Wallis ε², 6 domain hypotheses, VIF |
| [03 Preprocessing I: cleaning](notebooks/03_preprocessing_experiments.ipynb) | target transform, outliers, imputation, feature removal | repeated grouped CV + Nadeau–Bengio corrected t-tests |
| [04 Preprocessing II: features](notebooks/04_feature_engineering_encoding.ipynb) | engineered features, encoding, scaling | same protocol; trees shown to be scale-invariant |
| [05 Model selection](notebooks/05_model_selection.ipynb) | architecture: single, bagging, boosting, voting, stacking, EBM | Optuna tuning, Friedman + Holm tests, learning curves |
| [05b Interval calibration](notebooks/05b_interval_calibration.ipynb) | trustworthy ranges | split-conformal calibration of NGBoost |
| [06 Test evaluation](notebooks/06_test_evaluation_residuals.ipynb) | final performance, residuals, fairness | household-bootstrap CIs, Breusch–Pagan, per-group WAPE |
| [07 Explainable AI](notebooks/07_explainable_ai.ipynb) | is the model trustworthy? | EBM shapes, SHAP, LIME, permutation importance, physics checks |

**Main choices:**
* Train on **√kWh** (better than raw or log; p ≤ 0.002).
* Keep all bills (no outlier rule helped).
* Median imputation.
* One-hot encoding.
* A household-grouped 80/20 split, so no home is in both train and test.

### Why EBM?
After Optuna tuning, EBM is **statistically tied** with XGBoost, Random Forest and voting/stacking ensembles (no significant difference after Holm correction, also on the test set). Unlike them it is a **glass box**: the prediction is a sum of one learned curve per feature plus 3 pairwise interactions, so every explanation is **exact**. LIME recovered only about 65% of EBM's true top features, which shows why post-hoc approximations alone are not enough.

## 4. Results (805 unseen test households, 7,928 household-months)
| Model | MAE (kWh) | 95% CI | R² | Median abs. error |
|---|---|---|---|---|
| **EBM (main)** | **50.2** | 45.1 – 56.5 | **0.378** | 28.1 |
| XGBoost (tuned) | 50.1 | 45.0 – 56.5 | 0.359 | 28.5 |
| Ridge (log-scaled features) | 49.7 | 44.4 – 56.0 | 0.378 | 27.7 |
| NGBoost (median) | 51.4 | 46.0 – 57.6 | 0.345 | 29.2 |
| Mean baseline (CV) | 77.7 | | 0.00 | |

* **Calibrated 80% range:** covers **84%** of real test bills (uncalibrated NGBoost covered 71%).
* **Tariff block:** exact 38%, within one neighbouring block 81%.
* **Top drivers:** AC hours, household size, fan hours, refrigerators, washing machine, number of ACs, water heating. EBM and SHAP-on-XGBoost rankings agree (ρ = 0.93).
* **Limitations:**
  * **90% of the remaining error is a stable household effect**: habits and appliance details the survey does not record.
  * Accuracy is lower for large, AC-owning and solar homes.
  * The data covers the LECO area only.
  * Using past bills as an input is the most promising next step.

## 5. Application
**Streamlit web app** ([`app/streamlit_app.py`](app/streamlit_app.py)):
* everyday-language inputs
* predicted kWh, the bill and its calibrated range
* a bar chart of *why*
* what-if scenarios (e.g. "use the AC half as much")
* the model's learned curves
* test-set performance

**REST API** ([`api/main.py`](api/main.py), FastAPI):

| Endpoint | Purpose |
|---|---|
| `POST /predict` | prediction, bill, range and explanation |
| `GET /health` | service check |
| `GET /model-info` | model metadata |
| `GET /categories` | allowed values for categorical inputs |
| `GET /global-importance` | overall feature importance |

Input validation rejects unknown categories and out-of-range numbers.

## 6. MLOps
| Piece | Where |
|---|---|
| Experiment tracking & model registry | MLflow (`src/train.py`, run `mlflow ui --backend-store-uri sqlite:///mlflow.db`) |
| Reproducible pipeline | `src/data_prep.py` → notebooks → `src/train.py`; settings in `src/config.py`, tuned parameters in `models/best_params.json` |
| Tests | `tests/` (bill calculator vs hand calculations, API contract, exact-explanation check, AC sanity check) |
| Container | `Dockerfile` (non-root), `docker-compose.yml` (FastAPI + Streamlit + Nginx reverse proxy) |
| CI/CD | `.github/workflows/ci-cd.yml`: tests → Docker build + smoke test → deploy to AWS EC2 and a Hugging Face Space on every push to `main` |

## 7. Run it yourself
```bash
git clone https://github.com/Oxshadha/ML-Assingmmet.git && cd ML-Assingmmet
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# web app (uses the trained models in models/)
streamlit run app/streamlit_app.py            # http://localhost:8501
# API
uvicorn api.main:app --reload                  # http://localhost:8000/docs
# tests
python -m pytest -q tests

# full pipeline (needs the raw RECON-SL download in data/raw/)
python -m src.data_prep
jupyter nbconvert --execute --inplace notebooks/0*.ipynb
python -m src.train
```

**With Docker:**
```bash
docker compose up -d --build                  # app at http://localhost, API at http://localhost/api/docs
```

## 8. Project structure
```
src/        config, data preparation, features, models, evaluation, training, inference, tariff
notebooks/  01–07 analysis (paired .py files for clean diffs)
api/        FastAPI service
app/        Streamlit app
models/     trained models, tuned parameters, interval calibration, metadata
reports/    figures and result tables produced by the notebooks
deploy/     Nginx config, Hugging Face Space files
tests/      pytest suite
```

## 9. References
* Algama C. et al. (2025). *Residential Electricity Consumption Dataset for Sri Lanka (RECON-SL)*. IEEE DataPort. doi:10.21227/n1dk-q860
* Public Utilities Commission of Sri Lanka. *Decision on Electricity Tariffs*, May 2026 (domestic tariff schedule) and November 2026 (continuation).
* Lou Y., Caruana R., Gehrke J., Hooker G. (2013). *Accurate intelligible models with pairwise interactions* (GA²M / EBM). KDD. Nori H. et al. (2019). *InterpretML: A Unified Framework for Machine Learning Interpretability*.
* Duan T. et al. (2020). *NGBoost: Natural Gradient Boosting for Probabilistic Prediction*. ICML.
* Angelopoulos A., Bates S. (2023). *Conformal Prediction: A Gentle Introduction*. Foundations and Trends in ML.
* Nadeau C., Bengio Y. (2003). *Inference for the Generalization Error*. Machine Learning 52.
* Demšar J. (2006). *Statistical Comparisons of Classifiers over Multiple Data Sets*. JMLR 7.
* Lundberg S., Lee S.-I. (2017). *A Unified Approach to Interpreting Model Predictions* (SHAP). NeurIPS. Ribeiro M. et al. (2016). *"Why Should I Trust You?"* (LIME). KDD.
* Akiba T. et al. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework*. KDD.
* Libraries: scikit-learn, interpret, ngboost, xgboost, optuna, shap, lime, mlflow, fastapi, streamlit, statsmodels.
