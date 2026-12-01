# Presentation cheat sheet — what to show and what to say

15 minutes + 10 minutes of questions. Each step: **the chart to show** (in `reports/figures/`, open with `start reports\figures\<name>.png` from the project folder) and **what to say**, with the numbers.

---

## 1. Problem and stakes (2 min) — no chart, slide 2

**Say:** "Our client is a prevention team that must decide whom to invite first for a diabetes blood test. Missing a person at risk is the expensive error; an extra test costs €10–20. Only 13.9 % of people are positive, so accuracy is useless — saying 'no diabetes' to everyone gives 86 % and finds nobody. Our main metric is **recall at precision ≥ 0.30**: find as many cases as possible while at least 1 invitation in 3 is a real case."

## 2. Data and exploration (2 min)

**Show:** `m1_rate_by_ordinal.png` — diabetes rate by general health, age, education, income.

**Say:** "253,680 respondents of the CDC 2015 survey, 21 answers each. Diabetes rises with age and worse general health and falls with income. Three findings:
- BMI is 4.2 points higher in diabetics — a medium effect (Cohen's d = 0.61).
- Heavy drinkers have *less* diabetes (5.8 % vs 14.4 %, adjusted odds ratio 0.45) — an association, not protection: people who are diagnosed stop drinking.
- With 200,000 rows every test is significant, so we rank features by effect size: general health (Cramér's V 0.30), blood pressure (0.26)."

## 3. Preparation and leakage (2 min)

**Show:** `m2_engineered.png` — diabetes rate by our engineered features.

**Say:** "We froze the test set first. Every step that learns from data is inside one scikit-learn pipeline. We kept high-BMI people — they are 34 % diabetic — and only clipped impossible values. Our engineered *CardioRiskCount* goes from 3.7 % diabetes with no condition to 47.7 % with four. We also demonstrated leakage: naive target encoding gives ROC-AUC 0.829, the correct pipeline 0.812."

## 4. Models and comparison (3 min)

**Show:** `m3_l1_path.png` — the maths section.

**Say:** "L1 logistic regression: a feature enters only when its gradient beats λ. CardioRiskCount, BMI × Age and general health enter first; raw blood pressure stays at zero because correlated features already carry it."

**Show:** `m5_final_comparison.png` — all models, mean ± 1 standard deviation.

**Say:** "We compared 15 models from 8 families on the same folds. Boosting, stacking and logistic regression tie at recall ≈ 0.80 — the differences are smaller than the fold variation. We chose **tuned LightGBM**: recall 0.804 ± 0.013, the most stable, 45 times faster than stacking, and explainable with SHAP. Nested cross-validation confirms it: PR-AUC 0.429 ± 0.016."

**Show (if time):** `m5_threshold.png` — threshold and cost curves.

**Say:** "The threshold 0.49 was chosen on training data only. If the client can test 47 % of people instead of 38 %, threshold 0.38 finds 89 % of cases."

## 5. Test result (1 min) — slide 8, the three big numbers

**Show:** `m7_test_evaluation.png` — confusion matrix, PR and ROC curves.

**Say:** "On the test set, used only once: **81 % of cases found, 38 % of people invited, 1 real case per 3.4 invitations** (recall 0.807, precision 0.298). Same as cross-validation, so no overfitting."

## 6. Complementary analysis (2 min)

**Show:** `m6_segments.png` — diabetes rate per k-means segment.

**Say:** "Without using the target, k-means finds four segments, from 4 % diabetes (healthy, no hypertension) to 31 % (poor health, low income). The prevention team can use them as personas for their messages. Isolation Forest finds 2 % unusual people who are 34 % diabetic — a review list and a drift alarm."

## 7. Interpretation and limitations (3 min)

**Show:** `m7_shap_bar.png` — what drives the model.

**Say:** "General health, BMI × age and cardiometabolic burden drive the score."

**Show:** `m7_shap_dependence.png` — BMI, age, alcohol effects.

**Say:** "BMI acts like a threshold: risk jumps between 28 and 35. Age peaks at 65–74. Alcohol lowers the score, but that is a survey association, never a reason to drink."

**Show:** `m7_fairness.png` — recall by group.

**Say:** "Men and women are treated equally (recall 0.81 / 0.80), but we miss more than half of the cases under 45 (recall 0.47 vs 0.86 for 65+) because diabetes is rare there. Limits: it ranks people for invitations, it does not diagnose; it is US 2015 self-reported data."

## 8. Recommendation (1 min) — slide 12

**Say:** "Invite everyone with a score above 0.49; add a separate channel for young adults; re-validate on local data. The model is saved and served by a FastAPI API in Docker, with drift monitoring by PSI — a simulated older population is detected immediately (PSI 0.41)."

---

## The 5 numbers to remember

| | |
|---|---|
| Cases found (recall) | **81 %** |
| People invited | **38 %** |
| Real case per invitation | **1 in 3.4** (precision 0.30) |
| Nested CV PR-AUC | **0.429 ± 0.016** |
| Recall for ages 18–44 | **0.47** (the weak spot) |

Questions and short answers: see `docs/demo_script.md`.
