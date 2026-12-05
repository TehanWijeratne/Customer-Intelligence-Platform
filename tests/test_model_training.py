"""Tests for src/churn/model_training.py (small synthetic data, runs in seconds)."""

import numpy as np
import pandas as pd
import pytest

from churn import model_training as mt
from churn import preprocessing as pp
from churn.data import ID_COL, TARGET


def _frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        ID_COL: np.arange(n), "Age": rng.integers(18, 66, n), "Tenure": rng.integers(1, 61, n),
        "Usage Frequency": rng.integers(1, 31, n), "Support Calls": rng.integers(0, 11, n),
        "Payment Delay": rng.integers(0, 31, n), "Total Spend": rng.uniform(100, 1000, n).round(2),
        "Last Interaction": rng.integers(1, 31, n),
        "Gender": rng.choice(["Female", "Male"], n),
        "Subscription Type": rng.choice(["Basic", "Standard", "Premium"], n),
        "Contract Length": rng.choice(["Monthly", "Quarterly", "Annual"], n),
    })
    # A learnable signal: more support calls -> more churn.
    p = 1 / (1 + np.exp(-(df["Support Calls"] - 5) * 0.8))
    df[TARGET] = (rng.uniform(size=n) < p).astype(int)
    return df


@pytest.fixture(scope="module")
def data():
    return pp.split_features_target(_frame())


def test_specs_have_expected_models_and_search_spaces():
    specs = mt.model_specs(seed=1, n_jobs=1)
    for name in ["dummy_majority", "logistic_regression", "decision_tree",
                 "random_forest", "hist_gradient_boosting"]:
        assert name in specs
    assert specs["logistic_regression"].scale_numeric
    assert not specs["random_forest"].scale_numeric
    assert specs["dummy_majority"].search_space == {}
    for name, s in specs.items():
        if s.search_space:
            assert all(k.startswith("model__") for k in s.search_space)


def test_build_pipeline_clones_estimator():
    spec = mt.model_specs(seed=1, n_jobs=1)["decision_tree"]
    p1, p2 = mt.build_pipeline(spec), mt.build_pipeline(spec)
    assert p1.named_steps["model"] is not p2.named_steps["model"]
    assert p1.named_steps["model"] is not spec.estimator


def test_cross_validation_returns_train_and_val_scores(data):
    X, y = data
    spec = mt.model_specs(seed=1, n_jobs=1)["logistic_regression"]
    folds = mt.cross_validate_pipeline(mt.build_pipeline(spec), X, y, pp.make_cv(3, seed=1))
    assert len(folds) == 3
    assert {"train_roc_auc", "val_roc_auc", "train_brier_score", "val_brier_score"} <= set(folds)
    assert (folds["val_brier_score"] > 0).all()  # sign flipped back to a positive loss
    s = mt.summarise_cv(folds, "logistic_regression")
    assert s["val_roc_auc_mean"] > 0.7  # the synthetic signal is learnable
    assert s["gap_roc_auc"] == pytest.approx(s["train_roc_auc_mean"] - s["val_roc_auc_mean"])


def test_dummy_scores_are_at_chance(data):
    X, y = data
    spec = mt.model_specs(seed=1, n_jobs=1)["dummy_majority"]
    folds = mt.cross_validate_pipeline(mt.build_pipeline(spec), X, y, pp.make_cv(3, seed=1))
    assert np.allclose(folds["val_roc_auc"], 0.5)
    assert np.allclose(folds["val_balanced_accuracy"], 0.5)


def test_cv_results_are_reproducible(data):
    X, y = data
    spec = mt.model_specs(seed=3, n_jobs=1)["random_forest"]
    spec.estimator.set_params(n_estimators=10)
    a = mt.cross_validate_pipeline(mt.build_pipeline(spec), X, y, pp.make_cv(3, seed=3))
    b = mt.cross_validate_pipeline(mt.build_pipeline(spec), X, y, pp.make_cv(3, seed=3))
    pd.testing.assert_frame_equal(a, b)


def test_out_of_fold_probabilities_cover_every_row(data):
    X, y = data
    spec = mt.model_specs(seed=1, n_jobs=1)["logistic_regression"]
    p = mt.out_of_fold_proba(mt.build_pipeline(spec), X, y, pp.make_cv(3, seed=1))
    assert p.shape == (len(X),) and ((p >= 0) & (p <= 1)).all()


def test_churn_proba_removes_summation_noise():
    """0.47 computed in two different orders must land on the same side of
    the 0.47 cut-off."""
    class Fake:
        def predict_proba(self, X):
            p = np.array([0.47 + 1e-16, 0.47 - 1e-16, 0.47])
            return np.column_stack([1 - p, p])
    p = mt.churn_proba(Fake(), None)
    assert (p == p[2]).all() and (p >= np.round(0.47, 2)).all()


def test_scaler_is_fitted_inside_each_fold_only(data):
    """Leakage check: the scaler in a fold-fitted pipeline has the mean of the
    training fold, not of the full data."""
    X, y = data
    spec = mt.model_specs(seed=1, n_jobs=1)["logistic_regression"]
    tr, _ = next(pp.make_cv(3, seed=1).split(X, y))
    pipe = mt.build_pipeline(spec).fit(X.iloc[tr], y.iloc[tr])
    scaler = pipe.named_steps["preprocess"].named_steps["columns"] \
        .named_transformers_["num"].named_steps["scale"]
    assert np.allclose(scaler.mean_[0], X.iloc[tr]["Age"].mean())
    assert not np.isclose(scaler.mean_[0], X["Age"].mean())


def test_tune_returns_best_params_and_table(data):
    X, y = data
    spec = mt.model_specs(seed=1, n_jobs=1)["decision_tree"]
    best_pipe, best, table = mt.tune(spec, X, y, pp.make_cv(3, seed=1), n_iter=3, seed=1,
                                     spend_mode="original")
    assert len(table) == 3 and table["rank_test_average_precision"].iloc[0] == 1
    assert set(best) == {"max_depth", "min_samples_leaf", "criterion"}
    assert best_pipe.predict_proba(X.head(5)).shape == (5, 2)
    with pytest.raises(ValueError):
        mt.tune(mt.model_specs()["dummy_majority"], X, y, pp.make_cv(3), 2, 1, "original")


def test_save_and_load_model(tmp_path, data):
    X, y = data
    pipe = mt.build_pipeline(mt.model_specs(seed=1, n_jobs=1)["logistic_regression"]).fit(X, y)
    path = tmp_path / "m.joblib"
    mt.save_model(pipe, path)
    assert np.allclose(mt.load_model(path).predict_proba(X), pipe.predict_proba(X))
    with pytest.raises(FileNotFoundError):
        mt.load_model(tmp_path / "missing.joblib")
