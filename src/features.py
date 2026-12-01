"""Feature engineering and the leakage-free preprocessing pipeline (milestone 2).

Design rules (Session 3 "leakage prevention checklist"):
1. Everything that LEARNS from data (winsorising bounds, imputation values, Yeo-Johnson
   lambdas, scaler means, one-hot categories) lives inside a scikit-learn Pipeline, so
   .fit() only ever sees training folds during cross-validation.
2. Engineered features are deterministic, row-by-row functions of the raw answers of one
   respondent -> they would be available at prediction time and cannot leak.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, PowerTransformer, StandardScaler

from . import config as C

BMI_BINS = [0, 18.5, 25, 30, 35, 40, np.inf]
BMI_LABELS = ["underweight", "normal", "overweight", "obese_I", "obese_II", "obese_III"]


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip columns to quantiles LEARNED ON THE TRAINING DATA ONLY (outlier treatment).

    BMI values of 70-98 are physiologically implausible for most people and most likely
    data-entry errors; clipping them keeps the observation (and its other answers) while
    limiting the leverage of the extreme value on linear / distance-based models.
    """

    def __init__(self, columns=("BMI",), lower=0.001, upper=0.999):
        self.columns = columns
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.bounds_ = {c: (X[c].quantile(self.lower), X[c].quantile(self.upper)) for c in self.columns}
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c, (lo, hi) in self.bounds_.items():
            X[c] = X[c].clip(lo, hi)
        return X


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Business-driven derived variables (all computed from a single respondent's answers)."""
    X = pd.DataFrame(X).copy()
    # Cardiometabolic burden: number of cardiovascular risk conditions already present
    X["CardioRiskCount"] = X[["HighBP", "HighChol", "HeartDiseaseorAttack", "Stroke"]].sum(axis=1)
    # Healthy-lifestyle score (0-5): activity, fruit, vegetables, not smoking, no heavy drinking
    X["LifestyleScore"] = (X["PhysActivity"] + X["Fruits"] + X["Veggies"]
                           + (1 - X["Smoker"]) + (1 - X["HvyAlcoholConsump"]))
    # Days of poor physical OR mental health in the last 30 days (capped at 30)
    X["PoorHealthDays"] = (X["PhysHlth"] + X["MentHlth"]).clip(upper=30)
    # Barrier to care: no health insurance or could not see a doctor because of cost
    X["NoCareAccess"] = ((X["AnyHealthcare"] == 0) | (X["NoDocbcCost"] == 1)).astype(int)
    # Interactions: obesity is more dangerous combined with hypertension and with age
    X["BMI_x_HighBP"] = X["BMI"] * X["HighBP"]
    X["BMI_x_Age"] = X["BMI"] * X["Age"]
    # Binning: WHO BMI classes (captures the non-linear jump at obesity thresholds)
    X["BMI_cat"] = pd.cut(X["BMI"], bins=BMI_BINS, labels=BMI_LABELS, right=False).astype(str)
    return X


def _column_transformer(scale: bool, engineered: bool) -> ColumnTransformer:
    num_cols = C.NUMERIC_COLS + (C.ENGINEERED_NUMERIC if engineered else [])
    bin_cols = C.BINARY_COLS + (C.ENGINEERED_BINARY if engineered else [])
    cat_cols = C.ENGINEERED_CATEGORICAL if engineered else []

    if scale:   # linear models, SVM, k-NN, LDA: fix skew and scale
        num_pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                             ("yeojohnson", PowerTransformer(method="yeo-johnson", standardize=True))])
        ord_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("scale", StandardScaler())])
        cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                             ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))])
    else:       # tree models are invariant to monotonic transforms: impute only
        num_pipe = SimpleImputer(strategy="median")
        ord_pipe = SimpleImputer(strategy="most_frequent")
        cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                             ("ordinal", OrdinalEncoder(categories=[BMI_LABELS], handle_unknown="use_encoded_value",
                                                        unknown_value=-1))])
    transformers = [
        ("num", num_pipe, num_cols),
        ("ord", ord_pipe, C.ORDINAL_COLS),
        ("bin", SimpleImputer(strategy="most_frequent"), bin_cols),
    ]
    if cat_cols:
        transformers.append(("cat", cat_pipe, cat_cols))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


def build_preprocessor(scale: bool = True, engineered: bool = True) -> Pipeline:
    """Winsorise BMI -> add engineered features -> per-type transforms.

    scale=True for distance/gradient-based models, scale=False for trees and boosting.
    """
    steps = [("winsor", Winsorizer(columns=("BMI",)))]
    if engineered:
        steps.append(("features", FunctionTransformer(add_features)))
    steps.append(("columns", _column_transformer(scale, engineered)))
    return Pipeline(steps)


def make_pipeline(model, scale: bool = True, engineered: bool = True) -> Pipeline:
    """Full leakage-free pipeline: preprocessing + estimator."""
    return Pipeline([("prep", build_preprocessor(scale, engineered)), ("model", model)])


def feature_names(pipe: Pipeline) -> list[str]:
    """Names of the columns produced by the preprocessing step of a fitted pipeline."""
    return list(pipe.named_steps["prep"].named_steps["columns"].get_feature_names_out())
