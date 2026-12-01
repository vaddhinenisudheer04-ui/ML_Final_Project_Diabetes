"""Project-wide settings: paths, random seed, column groups and business constants.

Every notebook and script imports from here so that the seed, the split and the
metric definition are the same everywhere (reproducibility requirement of the brief).
"""
from pathlib import Path

# ---------------------------------------------------------------- paths (relative)
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "diabetes_binary_health_indicators_BRFSS2015.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"
TABLES = ROOT / "reports" / "tables"
for _p in (DATA_PROCESSED, MODELS, FIGURES, TABLES):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- reproducibility
SEED = 42            # used for the train/test split, CV folds, models and samples
TEST_SIZE = 0.20     # 20 % hold-out test set, frozen in milestone 1, used once in milestone 7

# Sub-samples of the TRAINING set (never of the test set) to keep run time reasonable
MODEL_SAMPLE = 40_000   # stratified sample used for the multi-family comparison and tuning
SVM_SAMPLE = 8_000      # kernel SVM is O(n^2) in memory/time -> smaller stratified sample
N_JOBS = -1

# ---------------------------------------------------------------- target and features
TARGET = "Diabetes_binary"

# Binary 0/1 indicators (categorical, already numerically encoded)
BINARY_COLS = [
    "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare",
    "NoDocbcCost", "DiffWalk", "Sex",
]
# Ordered categories coded as integers by the CDC (ordinal encoding is natural)
ORDINAL_COLS = ["GenHlth", "Age", "Education", "Income"]
# Genuinely numeric (skewed / zero-inflated) variables
NUMERIC_COLS = ["BMI", "MentHlth", "PhysHlth"]
RAW_FEATURES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost",
    "GenHlth", "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]

# Engineered features (built row by row in src/features.py -> no leakage)
ENGINEERED_NUMERIC = ["CardioRiskCount", "LifestyleScore", "PoorHealthDays", "BMI_x_HighBP", "BMI_x_Age"]
ENGINEERED_BINARY = ["NoCareAccess"]
ENGINEERED_CATEGORICAL = ["BMI_cat"]  # WHO BMI classes -> one-hot encoded

# Sensitive attributes used for the fairness analysis (milestone 7)
SENSITIVE = ["Sex", "Age", "Income", "Education"]

# ---------------------------------------------------------------- business metric
# Main metric: recall (sensitivity) at a precision of at least PRECISION_FLOOR.
# Base rate is ~13.9 %, so a precision of 0.30 means a flagged person is ~2.2x more
# likely to have (pre)diabetes than a random respondent: roughly 1 confirmed case for
# every 3 screening tests, which we consider acceptable for a cheap HbA1c blood test.
PRECISION_FLOOR = 0.30
# Cost matrix used in milestone 5: a missed case (FN) is assumed 10x as costly as an
# unnecessary screening test (FP). Sensitivity to this assumption is discussed.
COST_FN = 10.0
COST_FP = 1.0

# Code books (CDC BRFSS 2015) for readable plots / fairness groups
AGE_LABELS = {1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44", 6: "45-49", 7: "50-54",
              8: "55-59", 9: "60-64", 10: "65-69", 11: "70-74", 12: "75-79", 13: "80+"}
INCOME_LABELS = {1: "<10k", 2: "10-15k", 3: "15-20k", 4: "20-25k", 5: "25-35k", 6: "35-50k",
                 7: "50-75k", 8: ">75k"}
EDUCATION_LABELS = {1: "Never/kindergarten", 2: "Elementary", 3: "Some high school",
                    4: "High school grad", 5: "Some college", 6: "College grad"}
GENHLTH_LABELS = {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}
