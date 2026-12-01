# Live demo script — "show me how to run it"

About 5–7 minutes. Open **PowerShell** first and go to the project folder:

```powershell
cd C:\Users\vaddh\Desktop\docker_apps\ML_Final_Project_Diabetes
```

---

## Step 1 — Explain the structure (30 s)

Open the repository on GitHub (https://github.com/vaddhinenisudheer04-ui/ML_Final_Project_Diabetes) or the folder in VS Code (`code .`).

> "Seven notebooks, one per milestone, run in order. Shared code is in `src/`: `config.py` holds the seed and the column groups, `data.py` the frozen split, `features.py` the leakage-free pipeline, `evaluation.py` our business metric. The data is not in Git; it goes in `data/raw/`. Everything is reproducible with one command, `run_all.py`."

## Step 2 — Reproduce a notebook live (≈ 20 s)

```powershell
.\.venv\Scripts\python run_all.py 01_scoping_eda.ipynb
```

**You will see:** `01_scoping_eda.ipynb: done in ~20s`

Open the notebook in the browser and show the outputs that were just regenerated:

```powershell
.\.venv\Scripts\python show.py 1
```


| Output | Value |
|---|---|
| Dataset | 253,680 rows × 22 columns, 0 missing values, 24,206 duplicate rows (9.5 %) |
| Positive rate | 13.93 % |
| Frozen split (seed 42) | train 202,944 / test 50,736, both 13.93 % positive |
| Chi-square, heavy alcohol × diabetes | χ² = 658.5, p ≈ 3e-145, Cramér's V = 0.057 |
| Adjusted odds ratio, heavy alcohol | 0.45 (95 % CI 0.41–0.49) |
| BMI diabetic vs non-diabetic | 32.0 vs 27.8, Welch t = 90.2, Cohen's d = 0.61 |

## Step 3 — Reproduce the final test result live (≈ 1.5 min)

```powershell
.\.venv\Scripts\python run_all.py 07_interpretation_ethics_deployment.ipynb
```

**You will see:** `07_interpretation_ethics_deployment.ipynb: done in ~90s`

> "This retrains the selected LightGBM on all 202,944 training rows with the hyperparameters and threshold saved in milestone 5 (`models/selected_model.json`), and evaluates once on the held-out test set."

```powershell
.\.venv\Scripts\python show.py 7
```

| Test-set output | Value |
|---|---|
| Recall (main metric) | **0.807** (95 % CI 0.798–0.816) |
| Precision | **0.298** (0.292–0.305) |
| PR-AUC / ROC-AUC | 0.420 / 0.826 |
| Share of people invited | 37.7 % |
| Confusion matrix | TP 5,704 · FP 13,422 · FN 1,365 · TN 30,245 |
| Fairness: recall by age | 18–44: 0.47 · 45–64: 0.79 · 65+: 0.86 |

Then show the **final comparison table** from milestone 5 without re-running it (it takes ~20 min): `.\.venv\Scripts\python show.py 5` and scroll to "7. Final comparison table".

Tip: run every command on its own line, one at a time; pasting two commands onto one line breaks them.

## Step 4 — The prediction API live (1 min)

```powershell
.\.venv\Scripts\python -m uvicorn api.main:app
```

Wait for `Uvicorn running on http://127.0.0.1:8000`, then open **http://127.0.0.1:8000/docs** in the browser.

1. `GET /health` → **Try it out** → **Execute** → `{"status":"ok","model":"LightGBM (tuned)","threshold":0.4903,...}`
2. `POST /predict` → **Try it out** → paste a high-risk person → **Execute**:

```json
{"HighBP":1,"HighChol":1,"CholCheck":1,"BMI":34,"Smoker":0,"Stroke":0,"HeartDiseaseorAttack":0,"PhysActivity":0,"Fruits":1,"Veggies":1,"HvyAlcoholConsump":0,"AnyHealthcare":1,"NoDocbcCost":0,"GenHlth":4,"MentHlth":0,"PhysHlth":10,"DiffWalk":1,"Sex":1,"Age":10,"Education":4,"Income":5}
```
→ `"risk_score": 0.8709, "invite_for_screening": true, "risk_band": "high"`

3. Now a healthy 30–34-year-old:

```json
{"HighBP":0,"HighChol":0,"CholCheck":1,"BMI":23,"Smoker":0,"Stroke":0,"HeartDiseaseorAttack":0,"PhysActivity":1,"Fruits":1,"Veggies":1,"HvyAlcoholConsump":0,"AnyHealthcare":1,"NoDocbcCost":0,"GenHlth":1,"MentHlth":0,"PhysHlth":0,"DiffWalk":0,"Sex":1,"Age":3,"Education":6,"Income":8}
```
→ `"risk_score": 0.0249, "invite_for_screening": false, "risk_band": "low"`

4. Input validation: change `"BMI"` to `500` → HTTP **422** error (invalid input rejected).

Stop the API with **Ctrl+C**.

## Step 5 — Full reproduction (only if asked)

```powershell
.\.venv\Scripts\python run_all.py
```

All seven notebooks in order, about **45 minutes** (notebook 05 ≈ 20 min: random search + nested CV). Same seed (42) → same numbers.

On a fresh computer, first:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```
and put `diabetes_binary_health_indicators_BRFSS2015.csv` in `data\raw\`.

---

## Likely questions and short answers

| Question | Answer |
|---|---|
| How do you avoid data leakage? | Split frozen first; every fitted step (winsorising, imputation, Yeo-Johnson, scaling, encoding, selection, resampling) inside one Pipeline refitted per CV fold; threshold chosen on out-of-fold training predictions; test used once. Demo: naive target encoding 0.829 vs 0.812 in-pipeline. |
| Why recall at precision ≥ 0.30 and not accuracy? | 13.9 % positives: "always no" = 86 % accuracy, finds nobody. A missed case costs far more than a test; 0.30 precision keeps the workload affordable (1 case per ~3 tests). |
| Why LightGBM if logistic regression is almost as good? | Within one standard deviation of the best, lowest fold variability, fast on 200k rows, exact TreeSHAP. Logistic regression is the transparent fallback. |
| What does nested CV show? | 0.429 ± 0.016 PR-AUC vs 0.431 non-nested: the hyperparameter search was only slightly optimistic. |
| Maths: why does L1 give zeros? | Sub-gradient condition: βⱼ = 0 when \|∂L/∂βⱼ\| ≤ λ. The L1 ball has corners on the axes. Path: CardioRiskCount, BMI × Age, GenHlth enter first. |
| Maths: what is a support vector? | A point with αᵢ > 0 in the dual: on or inside the margin. Small C → wide margin → more support vectors (91 % at C = 0.01, 57 % at C = 10). |
| Does alcohol protect against diabetes? | No: an association in self-reported data (sick-quitter effect, under-reporting, confounding). Adjusted OR 0.45 but not causal. |
| Is the model fair? | Similar recall for men and women (0.81 / 0.80), but 0.47 for ages 18–44 vs 0.86 for 65+: follows prevalence. Mitigation: group threshold or separate channel for young adults. |
| Did you use AI tools? | Yes, declared in the report appendix (Claude, coding and writing assistance); we reviewed and ran everything and can explain every step. |
