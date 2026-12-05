"""Tests for src/churn/model_comparison.py, using two tiny synthetic experiments."""

import numpy as np
import pandas as pd
import pytest

from churn import experiment as ex
from churn import model_comparison as mc
from test_model_training import _frame


@pytest.fixture(scope="module")
def two_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    mp = pytest.MonkeyPatch()
    mp.setattr(ex, "PROJECT_ROOT", root)
    frames = {"train": _frame(500, seed=1), "test": _frame(500, seed=2)}
    mp.setattr(ex, "load_dataset", lambda name: frames[name].copy())
    for key, ds in [("a", "train"), ("b", "test")]:
        ex.run_experiment(ex.ExperimentConfig(
            key=key, dataset=ds, n_splits=3, tune_top_k=1, tune_n_iter=2, lr_tune_n_iter=2,
            perm_repeats=2, models=["dummy_majority", "logistic_regression", "decision_tree"]))
    yield root / "reports" / "models"
    mp.undo()


def test_load_experiment_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        mc.load_experiment("a", root=tmp_path)


def test_headline_and_gap_tables(two_runs):
    a, b = mc.load_experiment("a", two_runs), mc.load_experiment("b", two_runs)
    head = mc.headline_table([a, b])
    assert set(head["experiment"]) == {"A", "B"} and len(head) == 8
    dummy = head[head["model"] == "dummy_majority"]
    assert np.allclose(dummy["holdout_roc_auc"], 0.5)
    # The threshold row has no CV score of its own.
    assert head[head["model"].str.startswith("final @")]["cv_average_precision"].isna().all()
    gaps = mc.overfitting_table([a, b])
    assert np.allclose(gaps["gap_pr_auc"], gaps["train_pr_auc"] - gaps["val_pr_auc"], atol=1e-5)


def test_coefficient_and_importance_tables(two_runs):
    a, b = mc.load_experiment("a", two_runs), mc.load_experiment("b", two_runs)
    coef = mc.coefficient_table(a, b)
    assert len(coef) == 15
    # Centred categorical levels sum to zero within each feature.
    gender = coef[coef["feature"].str.startswith("Gender_")]
    assert gender["coefficient_a"].sum() == pytest.approx(0, abs=1e-9)
    # A flip needs both coefficients clearly away from zero.
    flips = coef[coef["sign_flip"]]
    assert (flips[["coefficient_a", "coefficient_b"]].abs() >= mc.NEAR_ZERO).all().all()
    imp = mc.importance_table(a, b, "perm_lr")
    assert len(imp) == 10
    assert imp["share_a"].sum() == pytest.approx(1.0)
    agree = mc.rank_agreement(imp)
    # Both synthetic files share the same planted signal.
    assert "Support Calls" in agree["top3_a"] and "Support Calls" in agree["top3_b"]


def test_rank_agreement_identical_tables():
    t = pd.DataFrame({"feature": list("abcd"), "importance_mean_a": [4, 3, 2, 1],
                      "importance_mean_b": [4, 3, 2, 1], "rank_a": [1, 2, 3, 4],
                      "rank_b": [1, 2, 3, 4]})
    r = mc.rank_agreement(t)
    assert r["spearman_rho"] == pytest.approx(1.0) and r["top3_overlap"] == 3


def test_comparison_plots_draw(two_runs):
    import matplotlib.pyplot as plt
    a, b = mc.load_experiment("a", two_runs), mc.load_experiment("b", two_runs)
    figs = [mc.plot_headline(mc.headline_table([a, b])),
            mc.plot_coefficients(mc.coefficient_table(a, b)),
            mc.plot_importance_shares(mc.importance_table(a, b, "perm_lr"), "t"),
            mc.plot_gaps(mc.overfitting_table([a, b]))]
    for f in figs:
        assert f is not None
        plt.close(f)


def test_centre_categorical_keeps_level_differences():
    c = pd.DataFrame({"feature": ["Age", "Gender_Female", "Gender_Male"],
                      "coefficient": [0.3, 1.5, 0.4]})
    out = mc.centre_categorical(c).set_index("feature")["coefficient"]
    assert out["Age"] == 0.3
    assert out["Gender_Female"] - out["Gender_Male"] == pytest.approx(1.1)
    assert out["Gender_Female"] == pytest.approx(0.55)
