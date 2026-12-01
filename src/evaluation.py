"""Business metric, scorers and cross-validation helpers (milestone 5)."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, fbeta_score, make_scorer,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate

from . import config as C


def recall_at_precision(y_true, scores, min_precision=C.PRECISION_FLOOR):
    """Highest recall reachable while keeping precision >= min_precision (main metric)."""
    p, r, _ = precision_recall_curve(y_true, scores)
    ok = p >= min_precision
    return float(r[ok].max()) if ok.any() else 0.0


def threshold_at_precision(y_true, scores, min_precision=C.PRECISION_FLOOR):
    """Decision threshold that maximises recall subject to precision >= min_precision.

    Must be chosen on TRAINING (out-of-fold) predictions, then applied unchanged to the test set.
    """
    p, r, t = precision_recall_curve(y_true, scores)
    p, r = p[:-1], r[:-1]                      # last point (p=1, r=0) has no threshold
    ok = np.where(p >= min_precision)[0]
    i = ok[np.argmax(r[ok])]
    return float(t[i]), float(p[i]), float(r[i])


def expected_cost(y_true, y_pred, cost_fn=C.COST_FN, cost_fp=C.COST_FP):
    """Average cost per person screened, from the cost matrix in config."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return (cost_fn * fn + cost_fp * fp) / len(y_true)


RECALL_AT_P = make_scorer(recall_at_precision, response_method=("predict_proba", "decision_function"))
F2 = make_scorer(fbeta_score, beta=2)

SCORING = {
    "recall@P30": RECALL_AT_P,     # main metric
    "pr_auc": "average_precision",  # threshold-free summary of the PR curve
    "roc_auc": "roc_auc",
    "f2": F2,                       # at the model's default threshold
}


def cv5(seed=C.SEED):
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)


def cv_scores(model, X, y, cv=None, scoring=SCORING, n_jobs=C.N_JOBS):
    """Run stratified 5-fold CV and return the raw fold scores."""
    cv = cv or cv5()
    res = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=n_jobs, return_train_score=False)
    return {k.replace("test_", ""): v for k, v in res.items() if k.startswith("test_") or k == "fit_time"}


def summarise(results: dict) -> pd.DataFrame:
    """{model_name: fold scores} -> table of mean and std per metric (variability ranges)."""
    rows = []
    for name, sc in results.items():
        row = {"model": name}
        for m in SCORING:
            row[f"{m} mean"] = np.mean(sc[m])
            row[f"{m} std"] = np.std(sc[m])
        row["fit time (s)"] = np.mean(sc["fit_time"])
        rows.append(row)
    return pd.DataFrame(rows).set_index("model").sort_values("recall@P30 mean", ascending=False)


def fmt(table: pd.DataFrame) -> pd.DataFrame:
    """'0.812 ± 0.004' display version of summarise()."""
    out = pd.DataFrame(index=table.index)
    for m in SCORING:
        out[m] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(table[f"{m} mean"], table[f"{m} std"])]
    out["fit time (s)"] = table["fit time (s)"].round(1)
    return out


def report_at_threshold(y_true, scores, threshold):
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "recall": recall_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f2": fbeta_score(y_true, y_pred, beta=2),
        "pr_auc": average_precision_score(y_true, scores),
        "roc_auc": roc_auc_score(y_true, scores),
        "flag_rate": y_pred.mean(),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "cost_per_person": expected_cost(y_true, y_pred),
    }
