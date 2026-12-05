"""Tests for src/churn/model_evaluation.py."""

import numpy as np
import pandas as pd
import pytest

from churn import model_evaluation as me
from churn import model_training as mt
from churn import preprocessing as pp
from test_model_training import _frame


def test_threshold_metrics_by_hand():
    y = [1, 1, 1, 0, 0, 0, 0, 0]
    p = [0.9, 0.8, 0.3, 0.6, 0.2, 0.1, 0.1, 0.4]
    m = me.threshold_metrics(y, p, 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 4)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["specificity"] == pytest.approx(4 / 5)
    assert m["accuracy"] == pytest.approx(6 / 8)
    assert m["balanced_accuracy"] == pytest.approx((2 / 3 + 4 / 5) / 2)
    # A lower threshold catches the third churner and adds false alarms.
    m2 = me.threshold_metrics(y, p, 0.25)
    assert m2["tp"] == 3 and m2["fp"] == 2


def test_accuracy_can_look_good_while_recall_is_zero():
    """Why accuracy alone is not enough: predicting 'stayed' for everyone
    scores 90% accuracy here and finds no churners."""
    y = np.array([1] * 10 + [0] * 90)
    m = me.threshold_metrics(y, np.zeros(100), 0.5)
    assert m["accuracy"] == pytest.approx(0.9)
    assert m["recall"] == 0 and m["balanced_accuracy"] == pytest.approx(0.5)


def test_classification_report_table():
    t = me.classification_report_table([1, 0, 1, 0], [0.9, 0.1, 0.4, 0.2])
    assert {"stayed", "churned", "accuracy"} <= set(t["class"])


def test_calibration_table_and_ece():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=20_000)
    y = (rng.uniform(size=20_000) < p).astype(int)   # calibrated by construction
    t = me.calibration_table(y, p, 10)
    assert t["n"].sum() == 20_000 and len(t) == 10
    assert me.expected_calibration_error(t) < 0.02
    # Pushing every probability towards 1 makes calibration worse.
    t_bad = me.calibration_table(y, np.sqrt(p), 10)
    assert me.expected_calibration_error(t_bad) > 0.1


def test_best_threshold_prefers_05_on_ties():
    curve = pd.DataFrame({"threshold": [0.3, 0.5, 0.7], "f1": [0.8, 0.8, 0.6]})
    assert me.best_threshold(curve, "f1") == 0.5
    curve2 = pd.DataFrame({"threshold": [0.3, 0.5, 0.7], "f1": [0.9, 0.8, 0.6]})
    assert me.best_threshold(curve2, "f1") == 0.3


def test_threshold_curve_columns():
    c = me.threshold_curve([1, 0, 1, 0], [0.9, 0.2, 0.6, 0.4], grid=[0.3, 0.5])
    assert list(c["threshold"]) == [0.3, 0.5]
    assert {"precision", "recall", "f1", "balanced_accuracy"} <= set(c.columns)


@pytest.fixture(scope="module")
def fitted():
    X, y = pp.split_features_target(_frame())
    specs = mt.model_specs(seed=1, n_jobs=1)
    lr = mt.build_pipeline(specs["logistic_regression"]).fit(X, y)
    dt = mt.build_pipeline(specs["decision_tree"]).fit(X, y)
    hgb = mt.build_pipeline(specs["hist_gradient_boosting"]).fit(X, y)
    return X, y, lr, dt, hgb


def test_lr_coefficients_named_and_sorted(fitted):
    X, y, lr, _, _ = fitted
    c = me.lr_coefficients(lr)
    assert len(c) == 15 and "CustomerID" not in set(c["feature"])
    assert c["abs_coefficient"].is_monotonic_decreasing
    assert c.iloc[0]["feature"] == "Support Calls"   # the planted signal
    assert np.allclose(c["odds_ratio"], np.exp(c["coefficient"]))


def test_model_importances(fitted):
    _, _, lr, dt, hgb = fitted
    imp = me.model_importances(dt)
    assert imp["importance"].sum() == pytest.approx(1.0)
    assert imp.iloc[0]["feature"] == "Support Calls"
    assert me.model_importances(lr) is None
    assert me.model_importances(hgb) is None   # no built-in importances


def test_permutation_importance_uses_raw_columns(fitted):
    X, y, lr, _, _ = fitted
    t = me.permutation_importance_table(lr, X, y, seed=0, n_repeats=3, max_rows=200)
    assert list(sorted(t["feature"])) == sorted(pp.FEATURES)   # one row per original column
    assert t.iloc[0]["feature"] == "Support Calls"


def test_permutation_importance_repeatable_and_leaves_model_alone():
    X, y = pp.split_features_target(_frame())
    rf = mt.build_pipeline(mt.model_specs(seed=1, n_jobs=2)["random_forest"]).fit(X, y)
    t1 = me.permutation_importance_table(rf, X, y, seed=0, n_repeats=2, max_rows=200)
    t2 = me.permutation_importance_table(rf, X, y, seed=0, n_repeats=2, max_rows=200)
    pd.testing.assert_frame_equal(t1, t2, check_exact=True)
    # The single-thread setting is applied to a copy, not the saved model.
    assert rf.named_steps["model"].n_jobs == 2


def test_plots_return_figures(fitted):
    X, y, lr, dt, _ = fitted
    p = lr.predict_proba(X)[:, 1]
    figs = [
        me.plot_roc_pr({"logistic_regression": (y, p)}, "t"),
        me.plot_calibration({"logistic_regression": me.calibration_table(y, p)}, "t"),
        me.plot_confusion({"a": me.threshold_metrics(y, p)}, "t"),
        me.plot_threshold_curve(me.threshold_curve(y, p), 0.5, "t"),
        me.plot_importance(me.lr_coefficients(lr), "coefficient", "t"),
    ]
    import matplotlib.pyplot as plt
    for f in figs:
        assert f is not None
        plt.close(f)
