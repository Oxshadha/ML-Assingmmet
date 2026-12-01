# ❄️ Smart-Meter AC Detector for Sri Lankan Homes

Detects whether a home **runs an air conditioner** from its 15-minute smart-meter readings, **explains exactly why**, and estimates **what the AC costs** under the PUCSL domestic tariff. It uses an **Explainable Boosting Machine (EBM)**, a glass-box model not covered in the lectures, trained on real LECO smart-meter data (RECON-SL).

| | Link |
|---|---|
| 🌐 **Live app** | _add the deployed URL here_ |
| 🔌 **API docs** | _add `<deployed URL>/api/docs` here_ |
| 📊 **Dataset** | [`data/processed/smart_meter_ac_features.csv`](data/processed/smart_meter_ac_features.csv) · [data card](data/DATA_CARD.md) |
| 📓 **Analysis** | [`notebooks/`](notebooks/), 8 notebooks (see below) |

---

## 1. Problem and relevance to Sri Lanka
Air conditioners are a major and fast-growing driver of Sri Lanka's **evening and night electricity peak**. Utilities (LECO, CEB) and the regulator (PUCSL) want to know **which homes run ACs**, to plan network capacity and to target time-of-use tariffs, demand response and inverter-AC upgrades. Today that needs expensive household surveys. LECO is already rolling out **smart meters**, so the question is:

> **Can we detect AC use from smart-meter data alone, explain each decision, and quantify what it costs the household and the grid?**

## 2. Data
* **RECON-SL** (LIRNEasia et al., IEEE DataPort 2025, CC BY 4.0, DOI [10.21227/n1dk-q860](https://dx.doi.org/10.21227/n1dk-q860)).
* **45.6 M** 15-minute readings from **2,938** LECO meters (Oct 2023 – Dec 2024), with AC ownership from the household survey for **1,431** homes.
* Published derived dataset: one row of load-signature features per meter. See the [data card](data/DATA_CARD.md).

## 3. Method: every decision backed by an experiment
| Notebook | What it decides | Key evidence |
|---|---|---|
| [01 Data understanding](notebooks/01_data_understanding.ipynb) | data quality, label definition | kW validated against the energy register (ρ = 0.992); labels stable across survey waves (κ = 0.80) |
| [02 EDA & hypothesis tests](notebooks/02_eda_hypothesis_tests.ipynb) | what an AC looks like | AC homes draw 0.5–0.75 kW all night in hot months; **solar is a confounder** (54% of AC homes vs 6% of others) |
| [03 Preprocessing experiments](notebooks/03_preprocessing_experiments.ipynb) | cleaning rules, history needed | repeated CV + corrected t-tests; 14 days of data already gives AUC 0.80–0.84 |
| [04 Feature engineering](notebooks/04_feature_engineering.ipynb) | 22 solar-robust features | features beat the mean-power baseline (AUC 0.886 vs 0.796, p = 0.001); solar features dropped as a shortcut |
| [05 Model selection](notebooks/05_model_selection.ipynb) | architecture | 9 models + voting + stacking; Optuna; Friedman + Holm tests; calibration |
| [06 Test evaluation](notebooks/06_test_evaluation.ipynb) | final performance | all classification metrics with bootstrap CIs; subgroups; error analysis |
| [07 Explainable AI](notebooks/07_explainable_ai.ipynb) | is it trustworthy? | EBM shapes, physics checks, SHAP, LIME, permutation importance |
| [08 Real-world value](notebooks/08_real_world_value.ipynb) | kWh, rupees, peak | AC energy validated against survey hours; bill and peak impact |

The first iteration of this project (predicting the monthly bill from survey answers) is archived in [`archive/v1_survey_to_bill/`](archive/v1_survey_to_bill/README.md), with the evidence that led to the change of problem.

### Why EBM?
* After tuning, EBM (ROC-AUC 0.908) is **statistically tied** with XGBoost, soft voting and stacking (Holm p = 1.0), and **significantly better** than the mean-power baseline, a decision tree and an SVM.
* It is also the **best-calibrated** model (Brier 0.075), so its "x% likely" can be shown directly.
* Every prediction is an **exact** sum of per-signal effects. LIME recovered only about half of EBM's true top signals.

## 4. Results (282 locked test homes, 46 with an AC)
| Model | ROC-AUC | PR-AUC | F1 | MCC | Brier |
|---|---|---|---|---|---|
| **EBM (main)** | **0.907** [0.84, 0.96] | **0.750** | 0.667 | 0.604 | **0.074** |
| XGBoost (tuned) | 0.916 | 0.755 | 0.688 | 0.624 | 0.100 |
| Logistic regression | 0.862 | 0.714 | 0.727 | 0.672 | 0.113 |
| Baseline: mean power only | 0.835 | 0.523 | 0.533 | 0.445 | 0.163 |
| Always "no AC" | – | – | 0 | 0 | 0.163 |

* **Without the solar shortcut** (non-solar homes): ROC-AUC 0.883.
* At the balanced threshold (chosen on training data): precision 0.68, recall 0.65, specificity 0.94.
* **What the model learned:** the #1 signal is the **share of nights with at least 1 hour of continuous load above 0.8 kW**, an AC compressor cooling a bedroom. A lower power factor and a hot-season rise in night load also point to an AC, as physics predicts.
* **Errors:** missed ACs are mostly **barely used** (median 1 h/week). 21% of "false alarms" reported an AC in a later survey wave.
* **Real-world value:**
  * An AC costs a flagged home about **Rs 6,300/month (≈ 35% of the bill)**, and pushes **15%** of them over the **180 kWh tariff cliff**.
  * Flagged homes (21% of meters) draw **58% of the 18:30–22:30 peak**.

## 5. Application
**Streamlit app** ([`app/streamlit_app.py`](app/streamlit_app.py)):
* **Check a home:** pick a demo meter or upload a CSV. The app shows the average day, P(AC), an exact explanation, and the AC's kWh and rupee cost with a tariff-cliff warning.
* **Utility view:** flag homes across all 2,895 meters with a threshold slider, see their peak share, and download the list.
* **Project dashboard:** the evidence behind every step: metrics, decisions and key charts.

**REST API** ([`api/main.py`](api/main.py)):
* `POST /predict/readings` (CSV upload)
* `POST /predict/features`
* `GET /demo-homes/{name}`
* `GET /model-info`
* `GET /health`

## 6. MLOps
| Piece | Where |
|---|---|
| Reproducible pipeline | `src/ingest.py` → `src/build_dataset.py` → notebooks → `src/train.py` |
| Experiment tracking & model registry | MLflow (`mlflow ui --backend-store-uri sqlite:///mlflow.db`); EBM registered as `smart-meter-ac-ebm` |
| Tests | `tests/`: tariff maths, exact explanations, physics sanity, API contract |
| Container | `Dockerfile` (non-root); `docker-compose.yml` runs FastAPI + Streamlit + an Nginx reverse proxy |
| CI/CD | `.github/workflows/ci-cd.yml`: tests → Docker build + smoke test → deploy to AWS EC2 and a Hugging Face Space |

## 7. Run it
```bash
git clone https://github.com/Oxshadha/ML-Assingmmet.git && cd ML-Assingmmet
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py            # web app: http://localhost:8501
uvicorn api.main:app --reload                  # API: http://localhost:8000/docs
python -m pytest -q tests

# full pipeline (needs the RECON-SL download in data/raw/)
python -m src.ingest && python -m src.build_dataset
jupyter nbconvert --execute --inplace notebooks/0*.ipynb
python -m src.train
```
With Docker: `docker compose up -d --build` (app at `http://localhost`, API at `http://localhost/api/docs`).

## 8. Limitations and future work
* Trained and tested on LECO smart-meter homes, which are richer and more often have solar. Results may differ in other areas.
* It detects AC **use**: rarely used ACs are missed. Middle-income homes have few AC examples.
* The AC energy estimate is approximate (it correlates with survey-reported hours at ρ = 0.46).
* **Next steps:**
  * add temperature data to sharpen the seasonal signal
  * use group-wise calibration
  * detect other loads (water heaters, EV charging)
  * a mid-month tariff-cliff alert

## 9. References
* Algama C. et al. (2025). *Residential Electricity Consumption Dataset for Sri Lanka (RECON-SL)*. IEEE DataPort. doi:10.21227/n1dk-q860
* Lou Y., Caruana R., Gehrke J., Hooker G. (2013). *Accurate intelligible models with pairwise interactions*. KDD.
* Nori H. et al. (2019). *InterpretML: A Unified Framework for Machine Learning Interpretability*.
* Hart G. W. (1992). *Nonintrusive appliance load monitoring*. Proceedings of the IEEE 80(12).
* Nadeau C., Bengio Y. (2003). *Inference for the Generalization Error*. Machine Learning 52.
* Demšar J. (2006). *Statistical Comparisons of Classifiers over Multiple Data Sets*. JMLR 7.
* Lundberg S., Lee S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS.
* Ribeiro M. et al. (2016). *"Why Should I Trust You?"*. KDD.
* Akiba T. et al. (2019). *Optuna*. KDD.
* Public Utilities Commission of Sri Lanka (2026). *Decision on Electricity Tariffs* (domestic tariff effective 11 May 2026).
* Libraries: scikit-learn, interpret, xgboost, optuna, shap, lime, mlflow, fastapi, streamlit, statsmodels, pyarrow.
