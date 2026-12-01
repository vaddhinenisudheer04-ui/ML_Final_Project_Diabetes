# Predicting diabetes risk for screening prioritisation

**Machine Learning for Data Science — group project, MSc Data Science & Business Analysis, EDC Paris Business School**
Sudheer Vaddhineni & VishnuTeja Kalasikam

> *Which lifestyle and health factors, including heavy alcohol consumption, predict diabetes or prediabetes, so that a prevention programme can decide whom to invite for screening first?*

* **Task:** supervised binary classification, target `Diabetes_binary` (0 = no diabetes, 1 = prediabetes/diabetes), one row = one survey respondent.
* **Main metric:** recall at precision ≥ 0.30 (find as many cases as possible while at least ~1 in 3 invitations is a true case); secondary PR-AUC, ROC-AUC, F2, expected cost (FN = 10 × FP).
* **Selected model:** tuned LightGBM inside a leakage-free scikit-learn pipeline, decision threshold tuned on out-of-fold training predictions, evaluated once on a held-out 20 % test set.

## Key results
| | Value |
|---|---|
| Families compared (5-fold CV, same folds) | baselines, logistic regression (L1/L2), LDA, Naive Bayes, linear & RBF SVM, k-NN, decision tree, random forest, LightGBM, HistGradientBoosting, stacking |
| Selected model (CV, 40k sample) | tuned LightGBM — recall@P30 0.804 ± 0.013, PR-AUC 0.431 ± 0.016 |
| Nested CV (outer 5 × inner 3) | PR-AUC 0.429 ± 0.016, recall@P30 0.806 ± 0.015 |
| Decision threshold (out-of-fold, full train) | 0.49 → recall 0.809, precision 0.300 |
| **Test set (used once, 50,736 rows)** | **recall 0.807 [0.798–0.816], precision 0.298 [0.292–0.305], PR-AUC 0.420, ROC-AUC 0.826** |
| Business reading | invite 37.7 % of respondents, find 81 % of (pre)diabetes cases, ~1 true case per 3.4 invitations |
| Main fairness issue | recall only 0.47 for adults 18–44 (vs 0.86 for 65+) |

## Data
CDC Diabetes Health Indicators — UCI Machine Learning Repository, dataset #891 (<https://archive.ics.uci.edu/dataset/891>), derived from the CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015. 253,680 respondents × 21 features + target. Public US-government survey data, anonymised (no identifiers); the CDC is acknowledged as the original source. Check the licence shown on the UCI page and quote it in the report.

The data is **not committed** to the repository. Put the file `diabetes_binary_health_indicators_BRFSS2015.csv` in `data/raw/` (download it from the UCI page above or from the Kaggle mirror "Diabetes Health Indicators Dataset" by A. Teboul — same table).

## Repository layout
```
ML_Final_Project_Diabetes/
├── notebooks/                  # one notebook per milestone, run in order
│   ├── 01_scoping_eda.ipynb                     M1 business question, EDA, statistical tests, frozen split
│   ├── 02_data_preparation.ipynb                M2 missing data, outliers, encoding, features, pipeline, selection
│   ├── 03_baseline_interpretable_models.ipynb   M3 baselines, logistic/LDA/NB, SVM, k-NN, maths section
│   ├── 04_trees_ensembles.ipynb                 M4 pruned tree, random forest (OOB, MDI vs permutation), boosting, stacking
│   ├── 05_evaluation_model_selection.ipynb      M5 tuning, nested CV, imbalance, threshold & cost, final comparison
│   ├── 06_complementary_analyses.ipynb          M6 PCA, k-means/GMM segments, Isolation Forest
│   └── 07_interpretation_ethics_deployment.ipynb M7 single test evaluation, SHAP, fairness, deployment, monitoring
├── src/                        # reusable Python modules imported by the notebooks
│   ├── config.py               paths (relative), seed, column groups, business constants
│   ├── data.py                 loading + frozen stratified train/test split
│   ├── features.py             Winsorizer, feature engineering, ColumnTransformer pipeline
│   └── evaluation.py           recall@precision metric, scorers, CV helpers, threshold tuning
├── api/main.py                 FastAPI prediction service
├── Dockerfile                  container for the API (bonus)
├── models/                     saved pipeline + selected hyper-parameters, threshold, metadata
├── reports/figures, tables     every figure and table used in the report
├── docs/project_log.md         milestone log, contributions, generative-AI declaration
├── run_all.py                  reproduce everything with one command
└── requirements.txt            pinned versions (Python 3.13)
```

## How to reproduce
```powershell
python -m venv .venv
.\.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run_all.py                  # runs the 7 notebooks in order (~45 min on a 12-core laptop)
```
Or open the notebooks in Jupyter / VS Code and run them in order 01 → 07. Every random operation uses `SEED = 42` (`src/config.py`), all paths are relative to the project root, and the test set (`data/processed/test.csv`, created in notebook 01) is only read in notebook 07.

## Prediction API (Docker)
After running the notebooks (they create `models/diabetes_pipeline.joblib`):
```powershell
docker build -t diabetes-api .
docker run -p 8000:8000 diabetes-api
```
Open <http://localhost:8000/docs>, or call it directly:
```powershell
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"HighBP":1,"HighChol":1,"CholCheck":1,"BMI":34,"Smoker":0,"Stroke":0,"HeartDiseaseorAttack":0,"PhysActivity":0,"Fruits":1,"Veggies":1,"HvyAlcoholConsump":0,"AnyHealthcare":1,"NoDocbcCost":0,"GenHlth":4,"MentHlth":0,"PhysHlth":10,"DiffWalk":1,"Sex":1,"Age":10,"Education":4,"Income":5}'
```
Without Docker: `uvicorn api.main:app --reload` from the project root.

## Leakage prevention (summary)
1. Stratified 80/20 split frozen first (notebook 01, seed 42); EDA and tests on the training set only.
2. Every fitted step (winsorising bounds, imputers, Yeo-Johnson, scaler, encoder, feature selection, resampling, k-means features) is inside a `Pipeline`, refitted in each CV fold.
3. Engineered features are row-wise functions of a respondent's own answers.
4. Decision threshold chosen on out-of-fold *training* predictions; test set used once.

## Citation / sources
* Centers for Disease Control and Prevention (2015). Behavioral Risk Factor Surveillance System Survey Data.
* UCI Machine Learning Repository: CDC Diabetes Health Indicators, dataset #891.
* Course material: Machine Learning for Data Science, EDC Paris Business School (sessions on feature engineering, missing values/outliers, regularised regression, etc.).
