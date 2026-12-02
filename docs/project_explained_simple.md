# Our project explained in simple English

*Predicting diabetes risk to decide who should get a test first*

Sudheer Vaddhineni & VishnuTeja Kalasikam · Machine Learning for Data Science · EDC Paris Business School

---

## 1. The project in one minute

Many people have diabetes or prediabetes and do not know it. A health prevention team wants to invite people for a simple blood test, but it cannot test everybody. We used the answers of **253,680 people** to a US health survey and built a machine learning model that gives each person a **risk score**. The team invites the people with the highest scores first.

**Result:** by inviting **38 %** of people, the model finds **81 %** of the people who have diabetes or prediabetes. About **1 in 3** invited people really has it.

---

## 2. Introduction: what is diabetes?

- **Diabetes** is a long-term disease where the body cannot control the level of sugar in the blood. The most common kind (type 2) is linked to age, body weight and lifestyle.
- **Prediabetes** means the blood sugar is higher than normal, but not yet high enough to be called diabetes. Many people with prediabetes can avoid diabetes by changing their habits.
- **Why it is a problem:** people can live with it for years without symptoms. When it is found late, it can damage the heart, kidneys, eyes and feet.
- **How it is found:** a simple blood test (HbA1c). It is cheap, but testing a whole population costs time and money.

**Our idea:** use answers to simple questions (blood pressure, weight, age, general health, habits…) to find the people most likely to have diabetes, and test them first.

---

## 3. The question and the client

| Item | Details |
|---|---|
| **Question** | Which health and lifestyle factors, including heavy alcohol use, predict diabetes or prediabetes, so that a prevention programme can decide whom to invite for a test first? |
| **Client** | A public-health prevention team |
| **What the model gives** | A risk score for each person (higher = more likely to have diabetes) |
| **What the team does** | Invites people whose score is above a threshold (we chose 0.49) |

**How we measure success:**

- **Recall** = the share of real diabetes cases the model finds. This is the most important number, because missing a sick person is the worst mistake.
- **Precision** = the share of invited people who really have diabetes. We want at least **30 %** (1 in 3), so tests are not wasted.
- **Why not accuracy?** Only 14 % of people have diabetes. A "model" that says "no diabetes" to everyone is 86 % accurate but finds nobody.

---

## 4. Is our project quantitative or qualitative?

**Our project is quantitative.**

| | Quantitative research | Qualitative research |
|---|---|---|
| What it uses | Numbers and counts | Words, opinions, experiences |
| Typical data | Surveys with fixed answers, measurements | Interviews, open questions, observations |
| How it is analysed | Statistics, charts, models | Reading and finding themes |
| Question it answers | "How many? How much? Can we predict it?" | "Why? How do people feel?" |
| **Our project** | **Yes**: 253,680 people, coded answers, statistical tests, machine learning | No |

**Why quantitative:**

- Every answer in our data is a **number or a code**: yes = 1, no = 0; BMI = 34; age band = 10; general health = 1 to 5.
- We **measure** and **count** (for example, 24.4 % of people with high blood pressure have diabetes).
- We use **statistical tests** (chi-square, t-test) and **machine learning models** to **predict**.
- We give results as **numbers**: recall 0.807, precision 0.298.

**A detail you can add:** some of our variables describe **categories** (sex, yes/no answers, income bands). These are "categorical" or "qualitative-type" variables, but they are coded as numbers and analysed with statistics, so the project as a whole is still quantitative.

**Other words to describe our study type:**

- **Observational:** we only look at the data; we do not change anything in people's lives.
- **Cross-sectional:** one survey at one moment in time (2015), not following the same people over years.
- **Secondary data:** we did not collect the data ourselves; the US CDC collected it and published it.
- **Supervised machine learning, binary classification:** the model learns from examples where we know the answer (diabetes yes/no) and predicts one of two classes.

---

## 5. The data

### 5.1 Where it comes from

- **Source:** the US **CDC** (Centers for Disease Control and Prevention), Behavioral Risk Factor Surveillance System (**BRFSS**) **2015**, a telephone health survey.
- **Published as:** "CDC Diabetes Health Indicators", UCI Machine Learning Repository, dataset **#891**.
- **Size:** **253,680 people** (rows) × **22 columns** (21 questions + 1 answer we predict).
- **Anonymous:** no names, no addresses; it is public data.
- **File:** `diabetes_binary_health_indicators_BRFSS2015.csv` (22.7 MB).

### 5.2 The target (what we predict)
`Diabetes_binary`: **1** = the person has diabetes or prediabetes, **0** = no diabetes.

- **35,346 people** have it (**13.9 %**); **218,334** do not.
- This imbalance (few "yes") is one of the difficulties of the project.

### 5.3 Data types

There are three kinds of variables. In the computer file every value is stored as a number (Python reads them as decimals, `float64`, and we convert them to whole numbers, `int64`).

**A. Binary (yes/no) variables: 14**

They have only two values: 0 = no, 1 = yes.

| Variable | The question in simple words |
|---|---|
| HighBP | Do you have high blood pressure? |
| HighChol | Do you have high cholesterol? |
| CholCheck | Did you check your cholesterol in the last 5 years? |
| Smoker | Have you smoked at least 100 cigarettes in your life? |
| Stroke | Have you ever had a stroke? |
| HeartDiseaseorAttack | Have you had heart disease or a heart attack? |
| PhysActivity | Did you do physical activity in the last 30 days (not counting your job)? |
| Fruits | Do you eat fruit at least once a day? |
| Veggies | Do you eat vegetables at least once a day? |
| HvyAlcoholConsump | Are you a heavy drinker? (men: more than 14 drinks a week; women: more than 7) |
| AnyHealthcare | Do you have health insurance? |
| NoDocbcCost | In the last year, could you not see a doctor because of the cost? |
| DiffWalk | Do you have serious difficulty walking or climbing stairs? |
| Sex | 0 = female, 1 = male |

**B. Ordinal variables: 4**

Categories with a natural order (a "ladder").

| Variable | Values |
|---|---|
| GenHlth | General health: 1 = excellent, 2 = very good, 3 = good, 4 = fair, 5 = poor |
| Age | 13 age bands: 1 = 18–24, 2 = 25–29, … 13 = 80 or older |
| Education | 1 = never went to school … 6 = college graduate |
| Income | 1 = less than $10,000 … 8 = $75,000 or more per year |

**C. Numeric variables: 3**

Real measured numbers.

| Variable | Values | Meaning |
|---|---|---|
| BMI | 12 to 98 | Body Mass Index = weight (kg) ÷ height² (m). 18.5–25 is normal, 25–30 overweight, 30+ obese |
| MentHlth | 0 to 30 | Number of days of poor mental health in the last 30 days |
| PhysHlth | 0 to 30 | Number of days of poor physical health in the last 30 days |

**D. New variables we created (feature engineering): 7**

| New variable | How it is made | Why |
|---|---|---|
| CardioRiskCount (0–4) | High blood pressure + high cholesterol + heart disease + stroke | Counts heart-related problems |
| LifestyleScore (0–5) | Activity + fruit + vegetables + not smoking + not heavy drinking | One "healthy lifestyle" number |
| PoorHealthDays (0–30) | Bad physical days + bad mental days (maximum 30) | Overall bad days |
| NoCareAccess (0/1) | No insurance OR could not afford a doctor | Problems getting care |
| BMI × HighBP | BMI multiplied by high blood pressure | Obesity is more dangerous with high blood pressure |
| BMI × Age | BMI multiplied by age | Obesity is more dangerous with age |
| BMI_cat | WHO weight class (normal, overweight, obese…) | Easy to understand |

### 5.4 Data quality

- **Missing values:** none. The dataset author removed people with missing answers before publishing (this may create a small bias).
- **Duplicates:** 24,206 identical rows (9.5 %). We kept them: they are different people who gave the same simple answers.
- **Outliers:** some BMI values are very high (up to 98). We kept the people with high BMI (they are real and many have diabetes) and only limited impossible values to the range 16–81.

---

## 6. Who has diabetes? The profile

*These numbers use all 253,680 people. Some are a few tenths different from the slides, which use the training part (80 %) of the data.*

### 6.1 Health problems
People with diabetes have many more health problems.

| Health problem | Share among people **with** diabetes | Share among people **without** diabetes | Diabetes rate if **yes** | Diabetes rate if **no** |
|---|---|---|---|---|
| High blood pressure | **75.3 %** | 37.7 % | **24.4 %** | 6.0 % |
| High cholesterol | **67.0 %** | 38.4 % | **22.0 %** | 8.0 % |
| High blood pressure **and** high cholesterol | **54.4 %** | 20.8 % | | |
| Heart disease or heart attack | 22.3 % | 7.3 % | **33.0 %** | 12.0 % |
| Stroke | 9.2 % | 3.2 % | **31.8 %** | 13.2 % |
| Serious difficulty walking | 37.1 % | 13.5 % | **30.7 %** | 10.5 % |
| General health "fair" or "poor" | 40.6 % | 13.4 % | | |

**Average bad days in the last month:**

- Poor physical health: **7.95 days** for people with diabetes vs 3.64 days for people without.
- Poor mental health: **4.46 days** vs 2.98 days.

**Number of heart-related problems** (high blood pressure, high cholesterol, heart disease, stroke):

| Number of problems | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Diabetes rate | 3.7 % | 12.2 % | 26.5 % | 36.4 % | **47.4 %** |

### 6.2 Body weight (BMI)

- Average BMI: **31.9** for people with diabetes vs **27.8** without (median 31 vs 27).
- **88.4 %** of people with diabetes are overweight or obese (BMI 25 or more), vs 68.9 % of the others.

| Weight class | BMI | Diabetes rate |
|---|---|---|
| Underweight | under 18.5 | 5.4 % |
| Normal | 18.5–25 | 5.7 % |
| Overweight | 25–30 | 11.4 % |
| Obese class I | 30–35 | 19.2 % |
| Obese class II | 35–40 | 27.4 % |
| Obese class III | 40 or more | **33.5 %** |

**In simple words:** the heavier the person, the higher the risk. Severely obese people have about **6 times** the rate of people with normal weight.

### 6.3 Age

| Age | 18–24 | 30–34 | 40–44 | 50–54 | 60–64 | 65–69 | 70–74 | 75–79 | 80+ |
|---|---|---|---|---|---|---|---|---|---|
| Diabetes rate | 1.4 % | 2.8 % | 6.5 % | 11.7 % | 17.2 % | 20.4 % | **21.8 %** | 21.3 % | 18.5 % |

- The risk grows with age and is highest at **70–74**.
- **94 %** of people with diabetes are 45 or older; **68 %** are 60 or older.

### 6.4 General health (how people rate their own health)

| General health | Excellent | Very good | Good | Fair | Poor |
|---|---|---|---|---|---|
| Diabetes rate | 2.5 % | 7.2 % | 17.8 % | 31.0 % | **37.9 %** |

This is the **strongest single signal** in our model.

### 6.5 Habits

| Habit | Share among people **with** diabetes | Share among people **without** diabetes | Diabetes rate if **yes** | Diabetes rate if **no** |
|---|---|---|---|---|
| Physically active | 63.1 % | **77.7 %** | 11.6 % | **21.1 %** |
| Eats fruit every day | 58.5 % | 64.2 % | 12.9 % | 15.8 % |
| Eats vegetables every day | 75.6 % | 82.0 % | 13.0 % | 18.0 % |
| Smoker (100+ cigarettes in life) | **51.8 %** | 43.1 % | **16.3 %** | 12.1 % |
| Heavy drinker | 2.4 % | 6.1 % | 5.8 % | 14.4 % |

**In simple words:**

- People who are **not active** have almost **double** the diabetes rate (21.1 % vs 11.6 %).
- Eating fruit and vegetables every day goes with a little less diabetes.
- Smokers have a bit more diabetes.
- **Alcohol surprise:** heavy drinkers have **less** diabetes (5.8 % vs 14.4 %). This does **not** mean alcohol protects. People with diabetes are told by their doctor to stop drinking (so they are no longer "heavy drinkers"), and people often say they drink less than they really do. It is a link, not a cause.

### 6.6 Money, education and access to care

| Income per year | < $10k | $10–15k | $15–20k | $20–25k | $25–35k | $35–50k | $50–75k | > $75k |
|---|---|---|---|---|---|---|---|---|
| Diabetes rate | 24.3 % | **26.2 %** | 22.3 % | 20.1 % | 17.4 % | 14.5 % | 12.2 % | **8.0 %** |

| Education | Never/kindergarten | Elementary | Some high school | High school graduate | Some college | College graduate |
|---|---|---|---|---|---|---|
| Diabetes rate | 27.0 % | **29.3 %** | 24.2 % | 17.6 % | 14.8 % | **9.7 %** |

- Lower income and less education go with **much more** diabetes (about **3 times** more for the poorest compared with the richest).
- People who could not see a doctor because of cost: 17.5 % diabetes vs 13.6 % for the others.

### 6.7 Men and women

- Men: **15.2 %** have diabetes; women: **13.0 %**.
- The difference is small.

### 6.8 A typical person with diabetes vs without (from the averages)

| | Typical person **with** diabetes | Typical person **without** diabetes |
|---|---|---|
| Age | around 60–65 | around 50–55 |
| Weight | Obese (BMI about 32) | Overweight (BMI about 28) |
| Blood pressure | High (3 in 4) | Normal (about 2 in 3) |
| Cholesterol | High (2 in 3) | Normal (about 3 in 5) |
| General health | "Good" to "fair" | "Very good" to "good" |
| Physical activity | Less active (6 in 10 active) | More active (8 in 10 active) |
| Bad physical days per month | About 8 | About 4 |
| Income | Lower | Higher |

**Remember:** these are **links** found in survey data, not proof of cause. For example, poor health may be partly a result of diabetes, not only a cause.

---

## 7. How we did the project (step by step)

| Step | What we did | In simple words |
|---|---|---|
| 1. Explore | Statistics, charts, tests (chi-square, t-test) | Understand the data and check which answers are linked to diabetes |
| 2. Lock the test set | 20 % of people (50,736) kept aside, seed 42 | Keep a "final exam" that the model never sees during training |
| 3. Prepare | Clean outliers, create new features, one pipeline | Make the data ready without cheating (no data leakage) |
| 4. Simple models | Logistic regression, LDA, Naive Bayes, SVM, k-NN | Try easy-to-explain models first |
| 5. Advanced models | Decision tree, random forest, LightGBM, stacking | Try more powerful models |
| 6. Choose and tune | Fair comparison on the same 5 splits, tuning, nested cross-validation | Pick the best and check its score is honest |
| 7. Extra analysis | PCA, k-means groups, Isolation Forest | Understand groups of people and unusual cases |
| 8. Final test and explain | One test on the locked 20 %, SHAP, fairness | Check it works on new people and explain its decisions |
| 9. Deploy | Saved model + web API + Docker | Make the model usable by others |

**The 15 models in simple words:**

| Model | Simple idea |
|---|---|
| "Always no" (baseline) | The minimum we must beat |
| Logistic regression | Draws a straight line between sick and healthy |
| LDA | Another straight-line method |
| Naive Bayes | Adds up the evidence of each answer |
| k-NN | Asks the most similar people |
| SVM | Finds the widest gap between the two groups |
| Decision tree | Asks yes/no questions |
| Random forest | Many trees vote together |
| LightGBM, HistGradientBoosting | Trees built one after another, each fixing the previous mistakes |
| Stacking | Combines three models into one |

**Chosen model: LightGBM.** It is at the top (with logistic regression and stacking), the most stable, fast, and we can explain its decisions with SHAP.

---

## 8. The results

| Result on the final test (50,736 new people) | Value | In simple words |
|---|---|---|
| Recall | **0.807** | Finds 81 % of people with diabetes |
| Precision | **0.298** | About 1 in 3 invited people really has diabetes |
| People invited | **37.7 %** | We test about 4 in 10 people |
| ROC-AUC | 0.826 | Good ability to rank people from low to high risk |
| Missed cases | 1,365 of 7,069 (19 %) | About 1 in 5 cases is still missed |

**What drives the score (SHAP):** general health, BMI together with age, number of heart problems, BMI with high blood pressure, BMI. This matches what doctors know.

**Groups found (k-means):**

| Group | Share | Diabetes |
|---|---|---|
| Healthy, no high blood pressure | 31 % | 4 % |
| Younger, many bad days | 21 % | 4 % |
| Older, high blood pressure | 26 % | 20 % |
| Poor health, low income | 21 % | 31 % |

---

## 9. Limits (be honest)

- It ranks people for a test; it is **not a diagnosis**.
- It finds only **47 %** of cases among people aged 18–44 (vs 86 % for 65+), because diabetes is rare in young people.
- It shows **links, not causes**.
- The data is **self-reported** (people may answer wrongly) and from the **USA in 2015**; it must be checked before use in France today.
- People with missing answers were removed from the data before we got it.

---

## 10. Our advice to the prevention team

1. Invite people with a score above **0.49** (38 % of people, 81 % of cases found).
2. Use another way to reach **young adults**, because the model misses half of them.
3. **Monitor** the model every month (data changes, precision, fairness).

---

## 11. Simple glossary

| Word | Simple meaning |
|---|---|
| Machine learning | A computer learns patterns from examples to make predictions |
| Feature / variable | One piece of information about a person (age, BMI…) |
| Target | What we want to predict (diabetes yes/no) |
| Training set / test set | Data used to learn / data kept aside to check at the end |
| Recall | Share of real cases we find |
| Precision | Share of our "yes" predictions that are correct |
| Threshold | The score above which we invite a person (0.49) |
| Overfitting | The model learns the training data by heart and fails on new data |
| Data leakage | Using information the model should not have (cheating) |
| Cross-validation | Training and testing on 5 different splits to get a fair score |
| SHAP | A method that shows which answers pushed a person's score up or down |
| BMI | Body Mass Index: weight ÷ height² |
| Prevalence | Share of people who have the disease (13.9 % here) |

---

## 12. Questions the professor may ask (simple answers)

| Question | Simple answer |
|---|---|
| Is your project quantitative or qualitative? | Quantitative: numerical survey data, statistics and machine learning. |
| What type of data do you have? | 14 binary (yes/no), 4 ordinal (ordered levels), 3 numeric variables, plus a binary target. |
| Who has diabetes in your data? | Mostly older people (94 % are 45+), overweight or obese (88 %), with high blood pressure (75 %) and high cholesterol (67 %), less active, with poorer general health and lower income. |
| Which factor is strongest? | General health, then BMI with age and the number of heart problems. |
| Does alcohol protect against diabetes? | No. It is a link in the survey, explained by people stopping drinking after diagnosis and by under-reporting. |
| Why not accuracy? | Only 14 % have diabetes; saying "no" to everyone gives 86 % accuracy and finds nobody. |
| Why LightGBM? | Top score, most stable, fast, and explainable with SHAP. Logistic regression was almost as good. |
| How do you know it works on new people? | The test set was locked from the start and used once; the results are the same as during training. |
| What is the main weakness? | It misses many young adults with diabetes, and it uses US data from 2015. |
