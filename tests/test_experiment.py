"""Tests for src/churn/experiment.py: selection rules, split checks and a
small end-to-end run on synthetic data (no raw files needed)."""

import json

import pandas as pd
import pytest

from churn import experiment as ex
from test_model_training import _frame


def _summary(rows):
    return pd.DataFrame(rows, columns=["model", "val_average_precision_mean",
                                       "val_average_precision_sd"])


def test_select_final_prefers_simpler_model_within_one_se():
    s = _summary([["dummy_majority", 0.5, 0.0],
                  ["logistic_regression", 0.900, 0.010],
                  ["xgboost", 0.905, 0.010],          # SE = 0.01/sqrt(5) = 0.0045
                  ["xgboost_tuned", 0.906, 0.010]])
    sel = ex.select_final(s, n_splits=5)
    assert sel["best_mean_model"] == "xgboost_tuned"
    assert set(sel["candidates_within_1se"]) == {"xgboost", "xgboost_tuned"}
    assert sel["chosen_model"] == "xgboost"          # untuned counts as simpler


def test_select_final_never_picks_dummy():
    s = _summary([["dummy_majority", 0.99, 0.0], ["decision_tree", 0.6, 0.05]])
    assert ex.select_final(s, 5)["chosen_model"] == "decision_tree"


def test_tuning_candidates_always_include_lr():
    s = _summary([["dummy_majority", 0.5, 0], ["logistic_regression", 0.7, 0],
                  ["decision_tree", 0.8, 0], ["random_forest", 0.9, 0], ["xgboost", 0.85, 0]])
    cfg = ex.ExperimentConfig(key="t", dataset="train", tune_top_k=2)
    assert ex.choose_tuning_candidates(s, cfg) == ["logistic_regression", "random_forest", "xgboost"]


def test_split_and_check():
    df = _frame(500)
    cfg = ex.ExperimentConfig(key="t", dataset="train")
    split, checks, summary = ex.split_and_check(df, cfg)
    assert checks["train_holdout_ids_disjoint"] and checks["customer_id_not_in_features"]
    assert summary["rows"].sum() == 500
    # Same seed, same holdout.
    assert ex.split_and_check(df, cfg)[1]["holdout_id_md5"] == checks["holdout_id_md5"]


@pytest.fixture(scope="module")
def mini_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    mp = pytest.MonkeyPatch()
    df = _frame(600, seed=5)
    mp.setattr(ex, "PROJECT_ROOT", root)
    mp.setattr(ex, "load_dataset", lambda name: df.copy())
    cfg = ex.ExperimentConfig(key="t", dataset="train", n_splits=3, tune_top_k=1,
                              tune_n_iter=2, lr_tune_n_iter=2, perm_repeats=2,
                              models=["dummy_majority", "logistic_regression", "decision_tree"])
    metrics = ex.run_experiment(cfg)
    yield cfg, metrics, df
    mp.undo()


def test_end_to_end_outputs(mini_run):
    cfg, metrics, _ = mini_run
    out = cfg.out_dir
    for f in ["config.json", "metrics.json", "selection.json", "spend_decision.json",
              "tables/cv_summary.csv", "tables/holdout_metrics.csv", "tables/cv_vs_holdout.csv",
              "tables/spend_cv.csv", "figures/holdout_roc_pr.png",
              "figures/calibration_oof.png", "figures/threshold_curve_oof.png"]:
        assert (out / f).exists(), f
    assert (cfg.model_dir / f"{metrics['final_model']}.joblib").exists()
    assert 0.05 <= metrics["threshold"] <= 0.95


def test_end_to_end_records_no_id_and_fixed_selection(mini_run):
    cfg, metrics, df = mini_run
    config = json.loads((cfg.out_dir / "config.json").read_text())
    assert "CustomerID" not in config["features"]
    assert config["split_checks"]["train_holdout_ids_disjoint"] is True
    sel = json.loads((cfg.out_dir / "selection.json").read_text())
    assert sel["chosen_model"] == metrics["final_model"]
    ho = pd.read_csv(cfg.out_dir / "tables" / "holdout_metrics.csv")
    assert ho["n"].iloc[0] == round(len(df) * cfg.holdout_size)


def test_shared_feature_rows_counts_exact_copies():
    df = _frame(50)
    X = df.drop(columns=["CustomerID", "Churn"])
    assert ex._shared_feature_rows(X.iloc[:30], X.iloc[30:]) == 0
    assert ex._shared_feature_rows(X.iloc[:30], X.iloc[25:]) == 5


def test_label_permutation_check_falls_to_chance():
    from churn import model_training as mt
    from churn import preprocessing as pp
    X, y = pp.split_features_target(_frame(600))
    pipe = mt.build_pipeline(mt.model_specs(seed=1, n_jobs=1)["logistic_regression"])
    real = mt.summarise_cv(mt.cross_validate_pipeline(pipe, X, y, pp.make_cv(3, 1)), "lr")
    perm = ex.label_permutation_check(pipe, X, y, pp.make_cv(3, 1), seed=1)
    assert real["val_roc_auc_mean"] > 0.75
    assert abs(perm["val_roc_auc_mean"] - 0.5) < 0.1


def test_end_to_end_writes_leakage_checks(mini_run):
    cfg, _, _ = mini_run
    checks = json.loads((cfg.out_dir / "leakage_checks.json").read_text())
    assert "label_permutation" in checks
    assert checks["holdout_rows_with_identical_feature_row_in_training_portion"] == 0
