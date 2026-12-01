# Complete project guide — how we built it, step by step

Everything you need to explain the project: the tools, the data and its types, how the data gets into the project, every model and the Python code behind each step.

---

## 1. The big picture

```mermaid
flowchart LR
    A[CSV file<br/>253,680 rows] --> B[load_raw<br/>pandas, cast to int]
    B --> C[Frozen split 80/20<br/>seed 42]
    C --> D[Training set<br/>202,944 rows]
    C --> E[Test set<br/>50,736 rows<br/>locked until M7]
    D --> F[EDA + statistical tests<br/>M1]
    D --> G[Pipeline: clip BMI → new features →<br/>encode/scale → model<br/>M2]
    G --> H[15 models, 5-fold CV<br/>M3 M4]
    H --> I[Tuning, nested CV,<br/>threshold 0.49<br/>M5]
    D --> J[PCA, k-means,<br/>Isolation Forest<br/>M6]
    I --> K[Final LightGBM<br/>trained on all train]
    E --> L[One final test<br/>SHAP, fairness<br/>M7]
    K --> L
    K --> M[Saved pipeline<br/>FastAPI + Docker]
```

In one sentence: we load the survey data, lock away a test set, explore and test the data, build one leakage-free pipeline, compare 15 models, tune and validate the best one, choose a decision threshold, then test once, explain the model and deploy it as an API.

---

## 2. Tools and environment

| Tool | Version | What we use it for |
|---|---|---|
| Python | 3.13 | Programming language |
| `.venv` | — | A private copy of all libraries inside the project folder (created with `python -m venv .venv`) |
| pandas | 3.1 | Loading the CSV, tables, group-by statistics |
| NumPy | 2.5 | Numerical arrays, random numbers |
| SciPy | 1.18 | Statistical tests (chi-square, t-test, Mann–Whitney, KS) |
| statsmodels | 0.15 | Logistic regression with odds ratios and p-values, power analysis |
| scikit-learn | 1.9 | Pipelines, preprocessing, almost all models, cross-validation, metrics |
| LightGBM | 4.7 | Gradient boosting model (our final model) |
| imbalanced-learn | 0.14 | Random under-sampling and SMOTE inside pipelines |
| SHAP | 0.54 | Explaining the model's predictions |
| matplotlib, seaborn | 3.11, 0.13 | Charts |
| joblib | 1.6 | Saving the trained pipeline to a file |
| FastAPI, uvicorn, pydantic | 0.165, 0.55, 2.14 | The prediction web API |
| nbclient, nbconvert | 0.11, 7.17 | Running notebooks from the command line, converting them to HTML |
| Git + GitHub | — | Version control and the code repository |
| Docker | — | Container for the API |

All exact versions are pinned in `requirements.txt` so the results are reproducible.

---

## 3. The data

### 3.1 Where it comes from
- **Source:** CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015, a US telephone health survey.
- **Published as:** "CDC Diabetes Health Indicators", UCI Machine Learning Repository, dataset #891 (https://archive.ics.uci.edu/dataset/891). The same cleaned table is on Kaggle ("Diabetes Health Indicators Dataset", A. Teboul).
- **File we use:** `diabetes_binary_health_indicators_BRFSS2015.csv` — 22.7 MB, 253,680 rows × 22 columns.
- **Anonymised:** no names, no IDs, only coded answers.

### 3.2 How the data gets into the project ("uploading" the data)
1. Download the CSV from UCI or Kaggle (we used the Kaggle download, folder `archive (5)` in Downloads).
2. Copy it into the project folder: `data\raw\diabetes_binary_health_indicators_BRFSS2015.csv`.
3. The code reads it from there with a **relative path** (`src/config.py`):
   ```python
   ROOT = Path(__file__).resolve().parents[1]          # the project folder
   DATA_RAW = ROOT / "data" / "raw" / "diabetes_binary_health_indicators_BRFSS2015.csv"
   ```
4. It is loaded with pandas (`src/data.py`):
   ```python
   def load_raw() -> pd.DataFrame:
       df = pd.read_csv(C.DATA_RAW)
       return df.astype(int)
   ```
5. **The data is not uploaded to GitHub.** The `.gitignore` file excludes `data/raw/*`: the brief says no data in the repository, and the file is large. Anyone who clones the repository downloads the CSV and puts it in `data\raw\` (explained in the README).

### 3.3 Data types

**In the CSV every value is written as a decimal** (`1.0`, `40.0`), so pandas reads all 22 columns as `float64`. Because every answer is really a whole-number code, `load_raw()` converts everything to **`int64`** (44.6 MB in memory).

| Column | Statistical type | Values | Meaning |
|---|---|---|---|
| **Diabetes_binary** (target) | Binary | 0 / 1 | 0 = no diabetes, 1 = prediabetes or diabetes (13.9 % are 1) |
| HighBP | Binary | 0 / 1 | High blood pressure |
| HighChol | Binary | 0 / 1 | High cholesterol |
| CholCheck | Binary | 0 / 1 | Cholesterol checked in the last 5 years |
| Smoker | Binary | 0 / 1 | Smoked at least 100 cigarettes in life |
| Stroke | Binary | 0 / 1 | Ever had a stroke |
| HeartDiseaseorAttack | Binary | 0 / 1 | Coronary heart disease or heart attack |
| PhysActivity | Binary | 0 / 1 | Physical activity in the last 30 days |
| Fruits | Binary | 0 / 1 | Eats fruit at least once a day |
| Veggies | Binary | 0 / 1 | Eats vegetables at least once a day |
| HvyAlcoholConsump | Binary | 0 / 1 | Heavy drinker (men > 14, women > 7 drinks a week) |
| AnyHealthcare | Binary | 0 / 1 | Has health insurance |
| NoDocbcCost | Binary | 0 / 1 | Could not see a doctor because of cost |
| DiffWalk | Binary | 0 / 1 | Serious difficulty walking |
| Sex | Binary | 0 / 1 | 0 = female, 1 = male |
| GenHlth | Ordinal | 1–5 | General health: 1 excellent … 5 poor |
| Age | Ordinal | 1–13 | Age band: 1 = 18–24 … 13 = 80+ |
| Education | Ordinal | 1–6 | 1 = never attended school … 6 = college graduate |
| Income | Ordinal | 1–8 | 1 = < $10k … 8 = > $75k |
| BMI | Numeric (continuous) | 12–98 | Body mass index |
| MentHlth | Numeric (count) | 0–30 | Days of poor mental health in the last 30 days |
| PhysHlth | Numeric (count) | 0–30 | Days of poor physical health in the last 30 days |

**Groups used in the code** (`src/config.py`): 14 binary (`BINARY_COLS`), 4 ordinal (`ORDINAL_COLS`), 3 numeric (`NUMERIC_COLS`). The binary and ordinal columns are the **categorical variables** the brief requires.

**Engineered features** (created by us, `src/features.py`):

| Feature | Type | Formula |
|---|---|---|
| CardioRiskCount | int, 0–4 | HighBP + HighChol + HeartDiseaseorAttack + Stroke |
| LifestyleScore | int, 0–5 | PhysActivity + Fruits + Veggies + (1 − Smoker) + (1 − HvyAlcoholConsump) |
| PoorHealthDays | int, 0–30 | min(PhysHlth + MentHlth, 30) |
| NoCareAccess | int, 0/1 | no insurance OR could not afford a doctor |
| BMI_x_HighBP | int | BMI × HighBP (interaction) |
| BMI_x_Age | int | BMI × Age (interaction) |
| BMI_cat | text (category) | WHO class: underweight, normal, overweight, obese I, II, III |

### 3.4 Data quality facts
- **Missing values: 0** — the dataset author removed incomplete answers before publishing (we discuss this as a possible bias).
- **Duplicates: 24,206 rows (9.5 %)** — kept: different people with the same coarse answers.
- **Imbalance: 13.9 % positive.**
- **Skew:** BMI 2.1, MentHlth 2.7, PhysHlth 2.2.
- **Outliers:** BMI up to 98 (implausible above ~81).

---

## 4. Project files — what each one does

| File / folder | What it contains |
|---|---|
| `src/config.py` | Paths, `SEED = 42`, column groups, business constants (precision floor 0.30, cost ratio 10:1) |
| `src/data.py` | `load_raw()`, `make_split()` (the frozen 80/20 split), `load_train()`, `load_test()`, `stratified_sample()` |
| `src/features.py` | `Winsorizer` (clips BMI), `add_features()` (engineered features), `build_preprocessor()`, `make_pipeline()` |
| `src/evaluation.py` | Our metric `recall_at_precision()`, `threshold_at_precision()`, cost function, cross-validation helpers |
| `notebooks/01 … 07` | One notebook per milestone, run in order |
| `api/main.py` | FastAPI prediction service |
| `Dockerfile`, `requirements-api.txt` | Container for the API |
| `models/` | `diabetes_pipeline.joblib` (trained model, not on GitHub), `selected_model.json` (best parameters + threshold), `model_metadata.json` |
| `reports/figures`, `reports/tables` | All charts (PNG) and result tables (CSV) |
| `run_all.py` | Runs all notebooks in order with one command |
| `show.py` | Opens a notebook's saved outputs in the browser |
| `docs/` | Project log, demo script, cheat sheet, this guide |

---

## 5. Step by step, with the code

The code excerpts below are shortened to show the idea; the complete code is in `src/` and the notebooks.

### Milestone 1 — Scoping and exploratory analysis (`01_scoping_eda.ipynb`)

**Freeze the split first** (`src/data.py`), so the test set never influences anything:
```python
train, test = train_test_split(df, test_size=0.20, stratify=df["Diabetes_binary"], random_state=42)
train.to_csv("data/processed/train.csv"); test.to_csv("data/processed/test.csv")
```
`stratify` keeps 13.93 % positives in both parts.

**Statistical tests** (SciPy and statsmodels):
```python
from scipy import stats
chi2, p, dof, expected = stats.chi2_contingency(pd.crosstab(train["HvyAlcoholConsump"], train["Diabetes_binary"]))
t, p = stats.ttest_ind(bmi_diabetic, bmi_not, equal_var=False)       # Welch t-test
u, p = stats.mannwhitneyu(bmi_diabetic, bmi_not)                     # non-parametric
d, p = stats.ks_2samp(bmi_diabetic, bmi_not)                         # Kolmogorov-Smirnov
import statsmodels.formula.api as smf
smf.logit("Diabetes_binary ~ HvyAlcoholConsump + Age + Sex + BMI + Income + HighBP + GenHlth", data=train).fit()
```

| Result | Value |
|---|---|
| Alcohol chi-square | χ² = 658.5, p ≈ 3e-145, Cramér's V = 0.057 |
| Alcohol adjusted odds ratio | 0.45 (95 % CI 0.41–0.49) |
| BMI t-test | 32.0 vs 27.8, t = 90.2, Cohen's d = 0.61 |
| Power | ≈ 1 even for tiny effects → rank by effect size |

### Milestone 2 — Data preparation (`02_data_preparation.ipynb`, `src/features.py`)

**The pipeline** — every step that learns from data is inside it:
```python
def build_preprocessor(scale=True):
    return Pipeline([
        ("winsor", Winsorizer(columns=("BMI",))),          # clip BMI to train quantiles [16, 81]
        ("features", FunctionTransformer(add_features)),   # engineered features
        ("columns", ColumnTransformer([
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("yeojohnson", PowerTransformer(method="yeo-johnson"))]), numeric_cols),
            ("ord", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                              ("scale", StandardScaler())]), ordinal_cols),
            ("bin", SimpleImputer(strategy="most_frequent"), binary_cols),
            ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                              ("onehot", OneHotEncoder(drop="first"))]), ["BMI_cat"]),
        ])),
    ])

def make_pipeline(model, scale=True):
    return Pipeline([("prep", build_preprocessor(scale)), ("model", model)])
```
- Linear models get **32 columns** (scaled, one-hot); tree models (`scale=False`) get **28 columns** (no scaling — trees don't need it).
- **Missing data:** none, but a MAR simulation showed MICE (`IterativeImputer`) beats KNN and median. Imputers stay in the pipeline as a safety net.
- **Outliers:** IQR, z-score and Mahalanobis compared; high BMI kept (34 % diabetic).
- **Leakage demo:** naive target encoding ROC-AUC 0.829 vs 0.812 with `TargetEncoder` inside the pipeline.
- **Feature selection:** mutual information, RFE and L1 compared; all features kept.

### Milestones 3 and 4 — Models (`03_…ipynb`, `04_…ipynb`)

Every model is evaluated the same way: **stratified 5-fold cross-validation**, same folds (seed 42), on a 40,000-row stratified sample of the training set (8,000 for the kernel SVM).
```python
from sklearn.model_selection import StratifiedKFold, cross_validate
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_validate(make_pipeline(model), X, y, cv=cv,
                        scoring={"recall@P30": RECALL_AT_P, "pr_auc": "average_precision", "roc_auc": "roc_auc", "f2": F2})
```

| # | Model | Python class | Key settings | CV recall@P30 | CV PR-AUC |
|---|---|---|---|---|---|
| 1 | Majority-class baseline | `DummyClassifier(strategy="most_frequent")` | — | 0.000 | 0.139 |
| 2 | Logistic regression L2 | `LogisticRegression` | C = 1, class_weight = balanced | 0.801 | 0.420 |
| 3 | Logistic regression L1 | `LogisticRegression(penalty="l1", solver="liblinear")` | C = 0.05 | 0.805 | 0.420 |
| 4 | LDA | `LinearDiscriminantAnalysis` | default | 0.786 | 0.417 |
| 5 | Naive Bayes | `GaussianNB` | default | 0.753 | 0.382 |
| 6 | Linear SVM | `LinearSVC` | C = 0.1 | 0.786 | 0.418 |
| 7 | RBF SVM | `SVC(kernel="rbf")` | grid C × gamma → C = 1, gamma = 0.003 | 0.781 | 0.419 |
| 8 | k-NN | `KNeighborsClassifier` | grid k × distance → k = 251, Manhattan | 0.767 | 0.410 |
| 9 | Decision tree (unpruned) | `DecisionTreeClassifier` | 7,596 leaves | 0.176 | 0.186 |
| 10 | Decision tree (pruned) | `DecisionTreeClassifier(ccp_alpha=…)` | ccp_alpha = 2.1e-4 by CV | 0.745 | 0.384 |
| 11 | Random forest | `RandomForestClassifier` | 300 trees, min leaf 10, OOB score | 0.796 | 0.421 |
| 12 | LightGBM (first try) | `LGBMClassifier` | 400 trees, learning rate 0.03 | 0.802 | 0.430 |
| 13 | HistGradientBoosting | `HistGradientBoostingClassifier` | 300 iterations | 0.806 | 0.429 |
| 14 | Stacking (bonus) | `StackingClassifier` | LR + RF + LGBM → LR, `cv=5` | 0.802 | 0.432 |
| 15 | **LightGBM tuned (selected)** | `LGBMClassifier` | see milestone 5 | **0.804** | **0.431** |

**Maths section:** L1 logistic regression — regularisation path over 25 values of C (`03_…ipynb`).

### Milestone 5 — Evaluation and selection (`05_evaluation_model_selection.ipynb`)

**Our main metric** (`src/evaluation.py`):
```python
def recall_at_precision(y_true, scores, min_precision=0.30):
    p, r, _ = precision_recall_curve(y_true, scores)
    ok = p >= min_precision
    return r[ok].max() if ok.any() else 0.0
```

**Random search** (`RandomizedSearchCV`) on logistic regression (15 draws) and LightGBM (25 draws). Best LightGBM:
```python
LGBMClassifier(n_estimators=400, learning_rate=0.0123, num_leaves=13, min_child_samples=116,
               subsample=0.836, colsample_bytree=0.721, reg_lambda=1.30, scale_pos_weight=6.18)
```

**Nested CV:** the random search (inner 3-fold) inside an outer 5-fold CV → PR-AUC **0.429 ± 0.016**.

**Imbalance:** class weighting, under-sampling and SMOTE give the same ranking → class weighting kept.

**Threshold:** chosen on out-of-fold predictions of the training set:
```python
oof = cross_val_predict(final_model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
threshold, precision, recall = threshold_at_precision(y_train, oof, 0.30)   # → 0.49, 0.300, 0.809
```
Saved in `models/selected_model.json`.

### Milestone 6 — Complementary analyses (`06_complementary_analyses.ipynb`)

| Method | Class | Result |
|---|---|---|
| PCA | `PCA` | 8 components = 80 % of variance; classes overlap in 2D |
| k-means | `KMeans(n_clusters=4)` | 4 segments, 4 % to 31 % diabetes |
| Gaussian mixture | `GaussianMixture` | BIC: no natural number of clusters |
| Isolation Forest | `IsolationForest(contamination=0.02)` | 2 % anomalies, 34 % diabetic |

### Milestone 7 — Test, interpretation, deployment (`07_interpretation_ethics_deployment.ipynb`)

**Final model and the single test:**
```python
model = make_pipeline(LGBMClassifier(**best_params), scale=False).fit(X_train, y_train)
X_test, y_test = load_test()                       # first and only time
scores = model.predict_proba(X_test)[:, 1]
invite = scores >= 0.49
```
Result: **recall 0.807, precision 0.298, PR-AUC 0.420, ROC-AUC 0.826, 37.7 % invited**, with bootstrap 95 % confidence intervals.

**SHAP:**
```python
import shap
explainer = shap.TreeExplainer(model.named_steps["model"])
shap_values = explainer(X_test_transformed)
shap.plots.bar(shap_values); shap.plots.beeswarm(shap_values); shap.plots.waterfall(shap_values[0])
```
Top features: GenHlth (0.64), BMI × Age (0.43), CardioRiskCount (0.35).

**Fairness:** recall, precision, false-positive rate by sex, age group, income and education.

**Saving and serving:**
```python
joblib.dump(model, "models/diabetes_pipeline.joblib")        # whole pipeline in one file
```
```python
# api/main.py
PIPELINE = joblib.load("models/diabetes_pipeline.joblib")
@app.post("/predict")
def predict(r: Respondent):                                  # pydantic checks the 21 answers
    score = PIPELINE.predict_proba(pd.DataFrame([r.model_dump()]))[0, 1]
    return {"risk_score": score, "invite_for_screening": score >= THRESHOLD}
```
Run: `.\.venv\Scripts\python -m uvicorn api.main:app` → http://127.0.0.1:8000/docs. Docker: `docker build -t diabetes-api .` then `docker run -p 8000:8000 diabetes-api`.

**Drift monitoring:** Population Stability Index (PSI) per feature; > 0.25 means retrain.

---

## 6. How to run everything

```powershell
cd C:\Users\vaddh\Desktop\docker_apps\ML_Final_Project_Diabetes
.\.venv\Scripts\python run_all.py                    # all 7 notebooks, ~45 min
.\.venv\Scripts\python run_all.py 01_scoping_eda.ipynb   # one notebook
.\.venv\Scripts\python show.py 7                     # open notebook 7 in the browser
.\.venv\Scripts\python -m uvicorn api.main:app       # start the API
```
On a new computer: `python -m venv .venv`, then `.\.venv\Scripts\python -m pip install -r requirements.txt`, then put the CSV in `data\raw\`.

---

## 7. Glossary — words you must be able to explain

| Term | Meaning in our project |
|---|---|
| Recall (sensitivity) | Share of real diabetes cases the model finds: 0.807 |
| Precision | Share of invited people who really have diabetes: 0.298 |
| Recall at precision ≥ 0.30 | Our main metric: highest recall while keeping precision at least 0.30 |
| PR-AUC | Area under the precision–recall curve; the baseline is the positive rate (0.139) |
| ROC-AUC | Probability that a random positive gets a higher score than a random negative: 0.826 |
| F2 | F-score weighting recall twice as much as precision |
| Stratified K-fold CV | Split the training data into 5 parts with the same positive rate; train on 4, test on 1, 5 times |
| Nested CV | Hyperparameter search inside each outer fold, so the score is not optimistic |
| Data leakage | Information from the test data (or the future) leaking into training |
| Pipeline | scikit-learn object chaining preprocessing and model so everything is refitted per fold |
| Class weighting | Giving positives more weight in training (`scale_pos_weight = 6.18` = negatives / positives) |
| SMOTE | Creating synthetic positive examples |
| Threshold | Score above which a person is invited: 0.49 |
| MCAR / MAR / MNAR | Missing completely at random / at random given other variables / depending on the missing value itself |
| Yeo-Johnson | Power transform that reduces skew and accepts zeros |
| One-hot encoding | One 0/1 column per category; `drop="first"` avoids collinearity |
| L1 (Lasso) / L2 (Ridge) | Penalties that set coefficients to zero / shrink them |
| Support vector | Training point on or inside the SVM margin |
| ccp_alpha | Cost-complexity pruning strength of a decision tree |
| OOB score | Random-forest validation on the rows each tree did not see |
| MDI vs permutation importance | Importance from impurity decrease (training) vs from shuffling a feature (held-out data) |
| Boosting | Trees built one after another, each correcting the previous errors (LightGBM) |
| Stacking | A model that combines other models' out-of-fold predictions |
| SHAP | Contribution of each feature to one prediction, in log-odds |
| Cramér's V / Cohen's d | Effect sizes for the chi-square test / the difference of two means |
| PSI | Population Stability Index: measures how much a feature's distribution has shifted |
