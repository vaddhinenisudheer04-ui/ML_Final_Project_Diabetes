# Project log — Diabetes screening model
Sudheer Vaddhineni & VishnuTeja Kalasikam · Machine Learning for Data Science · EDC Paris Business School

One entry per milestone: decisions made, problems encountered, open questions. Fill in the dates and the instructor feedback as you submit each milestone.

---
## Milestone 1 — Scoping and exploratory analysis · date: ____
**Decisions**
- Business question, end user (prevention team), target `Diabetes_binary`, unit = one respondent.
- Main metric: recall at precision ≥ 0.30; secondary PR-AUC, ROC-AUC, F2. Accuracy rejected (86 % for "always no").
- Stratified 80/20 split frozen **before** exploration, seed 42 (`data/processed/train.csv`, `test.csv`).
- Statistical tests: chi-square (alcohol × diabetes, all categorical features with Cramér's V), Welch t-test / Mann-Whitney / KS on BMI, power analysis.

**Problems encountered**
- No missing values: removed upstream by the dataset author (listwise deletion) → possible selection bias.
- 9.5 % exact duplicate rows → kept (different people with identical coarse answers).
- n ≈ 200k → every test is significant; we rank by effect size instead of p-values.
- Heavy alcohol consumption is *negatively* associated with diabetes (adjusted OR ≈ 0.45), contrary to our initial intuition.

**Open questions** — Is the alcohol association driven by the sick-quitter effect? Ask the instructor whether to keep the variable.
**Instructor feedback / how it was taken into account:** ____

---
## Milestone 2 — Data preparation · date: ____
**Decisions**
- Missing data: MAR diagnosis and median/KNN/MICE comparison demonstrated on simulated gaps; `SimpleImputer` kept in the pipeline as a production safety net.
- Outliers: high-BMI respondents kept (34 % diabetes rate); BMI winsorised to the 0.1 %/99.9 % training quantiles [16, 81].
- Encoding: binary as 0/1, ordinal codes kept ordered (+ scaling), engineered `BMI_cat` one-hot (`drop="first"`); Yeo-Johnson on skewed numeric (zeros → not Box-Cox).
- Feature engineering: CardioRiskCount, LifestyleScore, PoorHealthDays, NoCareAccess, BMI×HighBP, BMI×Age, BMI_cat.
- Leakage demo: naive target encoding inflates ROC-AUC (0.829 vs 0.812 in-pipeline).
- Feature selection (MI, RFE, L1): all features kept; L1 selection gives the same PR-AUC.

**Problems** — Lasso zeroes HighBP because correlated engineered features carry its information.
**Instructor feedback:** ____

---
## Milestone 3 — Baseline and interpretable models · date: ____
**Decisions** — Dummy baselines; logistic regression (L1/L2), LDA, Gaussian NB; RBF/linear SVM on an 8k sample (C × gamma grid, support vectors vs C); k-NN (k, Manhattan vs Euclidean); maths section = L1 logistic regression optimisation problem and regularisation path.
**Problems** — Kernel SVM does not scale to 200k rows (O(n²)) → sub-sample, not a deployment candidate.
**Instructor feedback:** ____

---
## Milestone 4 — Trees and ensembles · date: ____
**Decisions** — ccp_alpha pruning by CV; random forest with OOB curve; MDI vs permutation importance; LightGBM and HistGradientBoosting; out-of-fold stacking (LR + RF + LGBM).
**Problems** — MDI favours continuous variables; correlated features split permutation importance.
**Instructor feedback:** ____

---
## Milestone 5 — Evaluation and model selection · date: ____
**Decisions** — Stratified 5-fold CV (independent respondents, no groups/time); random search on logistic regression and LightGBM; nested CV (outer 5 × inner 3) for LightGBM; class weighting vs under-sampling vs SMOTE; threshold tuned for precision ≥ 0.30 on out-of-fold predictions of the full training set; cost matrix 10:1 (sensitivity 5:1–20:1); final comparison table with ± 1 sd.
**Selected model** — tuned LightGBM (top group, simplest to deploy, exact SHAP). Logistic regression = transparent fallback.
**Instructor feedback:** ____

---
## Milestone 6 — Complementary analyses · date: ____
**Decisions** — PCA (visualisation only), k-means with 4 segments (personas, GMM-BIC cross-check), k-means distances as features (no gain), Isolation Forest (2 % rare high-need profiles → monitoring).
**Instructor feedback:** ____

---
## Milestone 7 — Interpretation, ethics, deployment · date: ____
**Decisions** — Final model refitted on all training data; single test evaluation with bootstrap CIs; SHAP global + 3 cases; fairness by sex, age, income, education (equal opportunity view); pipeline saved with metadata; FastAPI + Docker; PSI-based drift monitoring plan.
**Instructor feedback:** ____

---
## Individual contributions (appendix of the report — complete honestly)
| Stage | Sudheer Vaddhineni | VishnuTeja Kalasikam |
|---|---|---|
| M1 scoping & EDA | Business question, metric choice, EDA charts, statistical tests; data loading and quality checks, train/test split | |
| M2 preparation | Missing-data and outlier analysis | Feature engineering, pipeline, leakage check |
| M3 baseline models | Logistic regression and L1 maths section, SVM and k-NN tuning | LDA, Naive Bayes |
| M4 ensembles | Decision tree pruning, LightGBM, HistGradientBoosting, stacking | Random forest |
| M5 evaluation | Threshold and cost-matrix analysis | Hyperparameter search, nested cross-validation |
| M6 complementary | k-means and GMM segments | PCA, Isolation Forest |
| M7 interpretation & deployment | Final test, SHAP explanations | Fairness analysis, API, Docker, monitoring plan |
| Report & slides | Report sections 1–5, slides 1–7, slides 8–15 | Report sections 6–10 |

## Declaration of generative-AI use (required by the brief)
| Tool | Purpose | Where |
|---|---|---|
| Claude (Anthropic), via Claude Code | Help writing and debugging the code, notebooks and API, and drafting and reviewing the report text. All outputs were reviewed, run and checked by the authors. | `src/`, `notebooks/`, `api/`, README, report |

All generated code and text were reviewed, executed and checked by the authors, who remain responsible for every line and every claim and can explain them in the presentation.
