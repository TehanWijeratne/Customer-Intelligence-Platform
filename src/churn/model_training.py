"""Model definitions, cross-validation and hyperparameter search.

Every model is wrapped in one Pipeline: preprocessing (from
churn.preprocessing) followed by the estimator. Cross-validation and the
search always receive the *whole* pipeline, so the scaler and encoder are
refitted inside each training fold and never see the validation fold.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import RandomizedSearchCV, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from churn.preprocessing import build_preprocessor

log = logging.getLogger(__name__)

try:  # XGBoost is optional: the project still runs without it.
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:  # pragma: no cover
    HAS_XGBOOST = False

PRIMARY_METRIC = "average_precision"  # PR-AUC

# precision_score warns and returns 0 when a model predicts no churners
# (e.g. the majority-class dummy when "stayed" is the majority). zero_division=0
# makes that explicit instead of a warning.
SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "neg_brier_score": "neg_brier_score",
}


@dataclass
class ModelSpec:
    """One model: its estimator, whether it needs scaled inputs, how many
    CV folds may run in parallel, and its search space for tuning."""
    name: str
    estimator: object
    scale_numeric: bool
    cv_n_jobs: int = 1
    search_space: dict = field(default_factory=dict)
    description: str = ""


def model_specs(seed: int = 42, n_jobs: int = -1) -> dict[str, ModelSpec]:
    """Baseline configurations (sensible defaults, not tuned).

    Models that already use several CPU cores internally (random forest,
    XGBoost, HistGradientBoosting) run their CV folds one after another;
    single-core models run folds in parallel.
    """
    specs = {
        "dummy_majority": ModelSpec(
            "dummy_majority", DummyClassifier(strategy="most_frequent"), False, cv_n_jobs=4,
            description="Always predicts the most common class; the floor any model must beat."),
        "logistic_regression": ModelSpec(
            "logistic_regression", LogisticRegression(max_iter=2000, C=1.0), True, cv_n_jobs=4,
            search_space={"model__C": loguniform(1e-3, 1e2)},
            description="Linear model on scaled features; one straight decision boundary."),
        "decision_tree": ModelSpec(
            "decision_tree", DecisionTreeClassifier(random_state=seed), False, cv_n_jobs=4,
            search_space={"model__max_depth": [3, 5, 8, 12, 16, 24, None],
                          "model__min_samples_leaf": randint(1, 200),
                          "model__criterion": ["gini", "entropy"]},
            description="Single unpruned tree; can memorise the training data."),
        "random_forest": ModelSpec(
            "random_forest", RandomForestClassifier(n_estimators=100, n_jobs=n_jobs,
                                                    random_state=seed), False,
            search_space={"model__n_estimators": [100, 200],
                          "model__max_depth": [None, 10, 20],
                          "model__min_samples_leaf": randint(1, 50),
                          "model__max_features": ["sqrt", 0.5]},
            description="100 bagged deep trees with random feature subsets."),
        "hist_gradient_boosting": ModelSpec(
            "hist_gradient_boosting", HistGradientBoostingClassifier(random_state=seed), False,
            search_space={"model__learning_rate": loguniform(0.02, 0.3),
                          "model__max_leaf_nodes": randint(8, 64),
                          "model__min_samples_leaf": randint(20, 200),
                          "model__l2_regularization": loguniform(1e-4, 10),
                          "model__max_iter": [100, 200, 300]},
            description="Boosted trees on binned features (scikit-learn)."),
    }
    if HAS_XGBOOST:
        specs["xgboost"] = ModelSpec(
            "xgboost", XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=6,
                                     tree_method="hist", eval_metric="logloss",
                                     n_jobs=n_jobs if n_jobs > 0 else 4, random_state=seed),
            False,
            search_space={"model__n_estimators": randint(100, 500),
                          "model__learning_rate": loguniform(0.02, 0.3),
                          "model__max_depth": randint(2, 8),
                          "model__subsample": uniform(0.6, 0.4),
                          "model__colsample_bytree": uniform(0.6, 0.4),
                          "model__min_child_weight": loguniform(1, 20),
                          "model__reg_lambda": loguniform(0.1, 10)},
            description="Regularised gradient-boosted trees (XGBoost, hist method).")
    return specs


def build_pipeline(spec: ModelSpec, spend_mode: str = "original") -> Pipeline:
    """Preprocessing + a fresh copy of the estimator."""
    return Pipeline([("preprocess", build_preprocessor(spec.scale_numeric, spend_mode)),
                     ("model", clone(spec.estimator))])


def cross_validate_pipeline(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, cv,
                            n_jobs: int = 1) -> pd.DataFrame:
    """Per-fold training and validation scores for every metric.

    Fit times are logged but not returned, so the saved results are identical
    between runs (timings never are).
    """
    res = cross_validate(pipe, X, y, cv=cv, scoring=SCORING, return_train_score=True,
                         n_jobs=n_jobs, error_score="raise")
    log.info("  mean fit time %.1fs per fold", float(np.mean(res["fit_time"])))
    rows = []
    for k in range(len(res["fit_time"])):
        row = {"fold": k}
        for metric in SCORING:
            sign = -1 if metric.startswith("neg_") else 1
            name = metric.removeprefix("neg_")
            row[f"train_{name}"] = sign * res[f"train_{metric}"][k]
            row[f"val_{name}"] = sign * res[f"test_{metric}"][k]
        rows.append(row)
    return pd.DataFrame(rows)


def summarise_cv(folds: pd.DataFrame, model: str) -> dict:
    """Mean and SD across folds, plus the train-minus-validation gap."""
    out = {"model": model}
    metrics = [c.removeprefix("val_") for c in folds.columns if c.startswith("val_")]
    for m in metrics:
        out[f"val_{m}_mean"] = folds[f"val_{m}"].mean()
        out[f"val_{m}_sd"] = folds[f"val_{m}"].std(ddof=1)
        out[f"train_{m}_mean"] = folds[f"train_{m}"].mean()
    out["gap_average_precision"] = out["train_average_precision_mean"] - out["val_average_precision_mean"]
    out["gap_roc_auc"] = out["train_roc_auc_mean"] - out["val_roc_auc_mean"]
    return out


# Probabilities are rounded to 12 decimals before any threshold is applied.
# A random forest averages its trees' votes, so many rows get a probability
# that is exactly a grid value such as 0.47. When it predicts with several
# threads, the trees are added up in whatever order the threads finish, and
# the result can come out as 0.47 +/- 1e-16 from one run to the next. That is
# enough to move a row across the 0.47 cut-off. Rounding to 12 decimals
# removes the noise and changes no real probability by more than 5e-13.
PROBA_DECIMALS = 12


def churn_proba(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Predicted churn probability, rounded so repeated runs give identical values."""
    return np.round(pipe.predict_proba(X)[:, 1], PROBA_DECIMALS)


def out_of_fold_proba(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, cv,
                      n_jobs: int = 1) -> np.ndarray:
    """Churn probability for every training row, each predicted by a model
    that did not see that row. Used for threshold choice and calibration
    without touching the holdout. Rounded like `churn_proba`."""
    p = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", n_jobs=n_jobs)[:, 1]
    return np.round(p, PROBA_DECIMALS)


def tune(spec: ModelSpec, X: pd.DataFrame, y: pd.Series, cv, n_iter: int, seed: int,
         spend_mode: str) -> tuple[Pipeline, dict, pd.DataFrame]:
    """Randomized search over `spec.search_space`, scored by PR-AUC on the
    CV folds of the training portion only. Returns the refitted best pipeline,
    its parameters and a tidy table of every candidate."""
    if not spec.search_space:
        raise ValueError(f"No search space defined for {spec.name}")
    search = RandomizedSearchCV(
        build_pipeline(spec, spend_mode), spec.search_space, n_iter=n_iter,
        scoring={"average_precision": "average_precision", "roc_auc": "roc_auc"},
        refit=PRIMARY_METRIC, cv=cv, random_state=seed, n_jobs=spec.cv_n_jobs,
        return_train_score=True, error_score="raise")
    search.fit(X, y)
    res = pd.DataFrame(search.cv_results_)
    keep = [c for c in res.columns if c.startswith("param_")] + [
        "mean_test_average_precision", "std_test_average_precision",
        "mean_train_average_precision", "mean_test_roc_auc", "rank_test_average_precision"]
    table = res[keep].sort_values("rank_test_average_precision").reset_index(drop=True)
    table.columns = [c.removeprefix("param_model__") for c in table.columns]
    best = {k.removeprefix("model__"): _plain(v) for k, v in search.best_params_.items()}
    return search.best_estimator_, best, table


def _plain(v):
    """Make numpy scalars JSON-friendly."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


def save_model(pipe: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path)


def load_model(path: Path) -> Pipeline:
    if not path.exists():
        raise FileNotFoundError(f"No saved model at {path}; run the experiment script first.")
    return joblib.load(path)
