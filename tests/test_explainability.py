"""Tests for src/churn/explainability.py (Phase 4, stage 1: loading checks and SHAP).

Each test builds a small fake Phase 3 output folder (a fitted random forest
pipeline plus the JSON/CSV records Phase 3 writes), so no raw files or real
models are needed, and single records can be broken on purpose.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from churn import explainability as ex
from churn import model_evaluation as me
from churn import model_training as mt
from churn import preprocessing as pp
from churn.data import ID_COL
from churn.experiment import _hash_ids
from test_model_training import _frame

TUNED = {"n_estimators": 15, "max_depth": 6, "min_samples_leaf": 2, "max_features": 0.5}


def _fake_phase3(root, key, dataset, df, model="random_forest"):
    """Write what Phase 3 would have written for one experiment."""
    split = pp.holdout_split(df, 0.2, 42)
    spec = mt.model_specs(seed=42, n_jobs=1)[model]
    pipe = mt.build_pipeline(spec, "original")
    if model == "random_forest":
        pipe.set_params(**{f"model__{k}": v for k, v in TUNED.items()})
    pipe.fit(split["X_train"], split["y_train"])
    name = f"{model}_tuned"
    rep = root / "reports" / "models" / f"experiment_{key}"
    (rep / "tables").mkdir(parents=True)
    m = me.threshold_metrics(split["y_holdout"], mt.churn_proba(pipe, split["X_holdout"]), 0.5)
    pd.DataFrame([{"model": name, **m}]).to_csv(rep / "tables" / "holdout_metrics.csv",
                                                index=False, float_format="%.6f")
    records = {
        "selection.json": {"chosen_model": name, "spend_mode": "original",
                           "tuned_params": TUNED if model == "random_forest" else {}},
        "metrics.json": {"final_model": name},
        "leakage_checks.json": {"holdout_id_md5": _hash_ids(split["id_holdout"])},
        "config.json": {"settings": {"key": key, "dataset": dataset, "seed": 42,
                                     "holdout_size": 0.2}},
    }
    for fname, obj in records.items():
        (rep / fname).write_text(json.dumps(obj))
    mdir = root / "models" / f"experiment_{key}"
    mdir.mkdir(parents=True)
    joblib.dump(pipe, mdir / f"{name}.joblib")
    return rep, mdir / f"{name}.joblib"


@pytest.fixture
def project(tmp_path, monkeypatch):
    frames = {"train": _frame(500, seed=1), "test": _frame(400, seed=2)}
    monkeypatch.setattr(ex, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(ex, "load_dataset", lambda name: frames[name].copy())
    paths = {k: _fake_phase3(tmp_path, k, ds, frames[ds]) for k, ds in [("a", "train"),
                                                                        ("b", "test")]}
    return tmp_path, frames, paths


def _cfg(key):
    return ex.ExplainConfig(key, {"a": "train", "b": "test"}[key])


# ---------------------------------------------------------- loading checks ---

def test_loader_verifies_and_excludes_customer_id(project):
    v = ex.load_verified_experiment(_cfg("a"))
    assert v.model_name == "random_forest_tuned"
    assert v.checks["holdout_reproduces_phase3"] and v.checks["customer_id_excluded"]
    assert list(v.X_holdout.columns) == pp.FEATURES and ID_COL not in v.X_train.columns


def test_experiments_stay_separate(project):
    _, frames, _ = project
    a, b = ex.load_verified_experiment(_cfg("a")), ex.load_verified_experiment(_cfg("b"))
    # Each holdout comes from its own file only (the two fake files differ in size).
    assert len(a.X_train) + len(a.X_holdout) == len(frames["train"])
    assert len(b.X_train) + len(b.X_holdout) == len(frames["test"])
    # Pointing experiment A at the other file is refused.
    with pytest.raises(ex.ModelArtefactError, match="must not be mixed"):
        ex.load_verified_experiment(ex.ExplainConfig("a", "test"))


def test_missing_model_file_stops(project):
    _, _, paths = project
    paths["a"][1].unlink()
    with pytest.raises(FileNotFoundError, match="does not retrain"):
        ex.load_verified_experiment(_cfg("a"))


def test_missing_phase3_record_stops(project):
    _, _, paths = project
    (paths["a"][0] / "selection.json").unlink()
    with pytest.raises(FileNotFoundError):
        ex.load_verified_experiment(_cfg("a"))


def test_corrupted_model_file_stops(project):
    _, _, paths = project
    paths["a"][1].write_bytes(b"not a pickle")
    with pytest.raises(ex.ModelArtefactError, match="could not be loaded"):
        ex.load_verified_experiment(_cfg("a"))


def test_wrong_model_type_stops(tmp_path, monkeypatch):
    df = _frame(300, seed=3)
    monkeypatch.setattr(ex, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(ex, "load_dataset", lambda name: df.copy())
    _fake_phase3(tmp_path, "a", "train", df, model="logistic_regression")
    with pytest.raises(ex.ModelArtefactError, match="tree classifiers"):
        ex.load_verified_experiment(_cfg("a"))


def test_settings_mismatch_stops(project):
    _, _, paths = project
    sel_path = paths["a"][0] / "selection.json"
    sel = json.loads(sel_path.read_text())
    sel["tuned_params"]["n_estimators"] = 999
    sel_path.write_text(json.dumps(sel))
    with pytest.raises(ex.ModelArtefactError, match="differ from selection.json"):
        ex.load_verified_experiment(_cfg("a"))


def test_holdout_fingerprint_mismatch_stops(project):
    _, _, paths = project
    (paths["b"][0] / "leakage_checks.json").write_text(json.dumps({"holdout_id_md5": "x"}))
    with pytest.raises(ex.ModelArtefactError, match="different rows"):
        ex.load_verified_experiment(_cfg("b"))


def test_changed_holdout_results_stop(project):
    _, _, paths = project
    p = paths["a"][0] / "tables" / "holdout_metrics.csv"
    t = pd.read_csv(p)
    t["fp"] = t["fp"] + 1
    t.to_csv(p, index=False)
    with pytest.raises(ex.ModelArtefactError, match="doesn't reproduce"):
        ex.load_verified_experiment(_cfg("a"))


# ------------------------------------------------------------------- SHAP ---

@pytest.mark.parametrize("method", ex.SHAP_METHODS)
def test_shap_shape_alignment_and_probability_scale(project, method):
    v = ex.load_verified_experiment(_cfg("a"))
    X, _ = ex.stratified_sample(v.X_holdout, v.y_holdout, 40, seed=0)
    bg, _ = ex.stratified_sample(v.X_train, v.y_train, 30, seed=0)
    r = ex.explain(v.pipe, ex.make_explainer(v.pipe, method, bg), X)
    names = me.transformed_feature_names(v.pipe)
    assert r.values.shape == (40, 15) and list(r.values.columns) == names
    assert r.values.index.equals(X.index) and ID_COL not in names
    # Probability scale: base + SHAP = predict_proba for every row.
    assert r.max_additivity_error < ex.ADDITIVITY_TOL
    assert 0 <= r.base_value <= 1 and np.isfinite(r.values.to_numpy()).all()
    np.testing.assert_allclose(r.base_value + r.values.sum(axis=1),
                               v.pipe.predict_proba(X)[:, 1], atol=1e-6)


def test_categorical_levels_are_separate_one_hot_inputs(project):
    v = ex.load_verified_experiment(_cfg("a"))
    names = me.transformed_feature_names(v.pipe)
    for level in ["Gender_Female", "Gender_Male", "Subscription Type_Basic",
                  "Subscription Type_Standard", "Subscription Type_Premium",
                  "Contract Length_Annual", "Contract Length_Monthly",
                  "Contract Length_Quarterly"]:
        assert level in names
    Xt = ex.transform(v.pipe, v.X_holdout)
    # Exactly one level of each categorical feature is "on" per row.
    for cat in ["Gender", "Subscription Type", "Contract Length"]:
        assert (Xt.filter(like=f"{cat}_").sum(axis=1) == 1).all()


def test_shap_is_reproducible(project):
    v = ex.load_verified_experiment(_cfg("b"))
    X1, _ = ex.stratified_sample(v.X_holdout, v.y_holdout, 30, seed=7)
    X2, _ = ex.stratified_sample(v.X_holdout, v.y_holdout, 30, seed=7)
    assert X1.index.equals(X2.index)
    e = ex.make_explainer(v.pipe)
    pd.testing.assert_frame_equal(ex.explain(v.pipe, e, X1).values,
                                  ex.explain(v.pipe, e, X2).values)


def test_stratified_sample_keeps_churn_rate():
    X, y = pp.split_features_target(_frame(1000, seed=4))
    Xs, ys = ex.stratified_sample(X, y, 200, seed=1)
    assert len(Xs) == 200 and abs(ys.mean() - y.mean()) < 0.01
    Xa, _ = ex.stratified_sample(X, y, 5000, seed=1)
    assert len(Xa) == len(X)


def test_explainer_argument_checks(project):
    v = ex.load_verified_experiment(_cfg("a"))
    with pytest.raises(ValueError, match="background"):
        ex.make_explainer(v.pipe, "interventional")
    with pytest.raises(ValueError, match="method"):
        ex.make_explainer(v.pipe, "kernel")


def test_interventional_uses_every_background_row(project):
    """SHAP's default masker would keep only 100 background rows."""
    v = ex.load_verified_experiment(_cfg("a"))
    bg, _ = ex.stratified_sample(v.X_train, v.y_train, 250, seed=0)
    e = ex.make_explainer(v.pipe, "interventional", bg)
    assert ex.background_rows(e) == 250
    # The base value is the model's mean prediction over exactly that background.
    assert e.expected_value[1] == pytest.approx(v.pipe.predict_proba(bg)[:, 1].mean(), abs=1e-9)


def test_check_additivity_catches_a_gap():
    vals = np.array([[0.1, 0.2], [0.0, 0.3]])
    assert ex.check_additivity(vals, 0.5, np.array([0.8, 0.8])) < 1e-12
    with pytest.raises(ex.AdditivityError):
        ex.check_additivity(vals, 0.5, np.array([0.8, 0.9]))


# ------------------------------------------------- stage 2: global SHAP ---

def _onehot_frame():
    cols = ["Age", "Tenure", "Usage Frequency", "Support Calls", "Payment Delay", "Total Spend",
            "Last Interaction", "Gender_Female", "Gender_Male", "Subscription Type_Basic",
            "Subscription Type_Premium", "Subscription Type_Standard",
            "Contract Length_Annual", "Contract Length_Monthly", "Contract Length_Quarterly"]
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(size=(50, len(cols))), columns=cols)


def test_group_onehot_sums_levels_and_keeps_totals():
    v = _onehot_frame()
    g = ex.group_onehot(v)
    assert list(g.columns) == pp.FEATURES and ID_COL not in g.columns
    np.testing.assert_allclose(g["Contract Length"], v.filter(like="Contract Length_").sum(axis=1))
    np.testing.assert_allclose(g["Age"], v["Age"])
    # Grouping only regroups the same contributions, so each row's total is unchanged.
    np.testing.assert_allclose(g.sum(axis=1), v.sum(axis=1))


def test_group_onehot_needs_the_levels():
    with pytest.raises(KeyError):
        ex.group_onehot(_onehot_frame().drop(columns=["Gender_Female", "Gender_Male"]))


def test_bootstrap_importance_values_and_ranks():
    g = ex.group_onehot(_onehot_frame())
    g["Support Calls"] *= 10                      # clearly the largest
    y = pd.Series([0, 1] * 25)
    t = ex.bootstrap_importance(g, y, n_boot=200, seed=1)
    assert t.iloc[0]["feature"] == "Support Calls" and t.iloc[0]["rank"] == 1
    assert t.iloc[0]["rank_ci_low"] == t.iloc[0]["rank_ci_high"] == 1
    assert (t["ci_low"] <= t["mean_abs_shap"]).all() and (t["mean_abs_shap"] <= t["ci_high"]).all()
    assert (t["rank_ci_low"] <= t["rank"]).all() and (t["rank"] <= t["rank_ci_high"]).all()
    assert t["share_of_total"].sum() == pytest.approx(1.0)
    pd.testing.assert_frame_equal(t, ex.bootstrap_importance(g, y, n_boot=200, seed=1))


def test_method_agreement_identical_and_different():
    g = ex.group_onehot(_onehot_frame())
    table, s = ex.method_agreement(g, g.copy())
    assert s["spearman_rank_correlation"] == pytest.approx(1.0)
    assert not table["substantial_disagreement"].any() and s["same_top3"]
    other = g.copy()
    other["Age"] = -other["Age"]                  # same size, opposite rows
    table, s = ex.method_agreement(g, other)
    row = table.set_index("feature").loc["Age"]
    assert row["substantial_disagreement"] and "row correlation" in row["disagreement_reasons"]
    with pytest.raises(ValueError):
        ex.method_agreement(g, g.iloc[:10])


def test_compare_with_permutation_ranks():
    imp = pd.DataFrame({"feature": pp.FEATURES, "mean_abs_shap": np.arange(10, 0, -1.0),
                        "rank": range(1, 11)})
    perm = pd.DataFrame({"feature": pp.FEATURES, "importance_mean": np.arange(10, 0, -1.0)})
    m, s = ex.compare_with_permutation(imp, perm)
    assert s["spearman_rank_correlation"] == pytest.approx(1.0)
    assert (m["rank_difference"] == 0).all()
    with pytest.raises(ValueError):
        ex.compare_with_permutation(imp, perm.iloc[:5])


def test_category_levels_and_direction_use_real_levels():
    X, _ = pp.split_features_target(_frame(200, seed=6))
    g = pd.DataFrame(np.random.default_rng(1).normal(size=(200, 10)), columns=pp.FEATURES,
                     index=X.index)
    g["Age"] = X["Age"] * 0.01                    # SHAP rises with Age
    lv = ex.category_levels(g, X)
    assert set(lv.loc[lv["feature"] == "Contract Length", "level"]) == {"Annual", "Monthly",
                                                                       "Quarterly"}
    assert lv.groupby("feature")["rows"].sum().eq(200).all()
    d = ex.value_direction(g, X).set_index("feature")["spearman_value_vs_shap"]
    assert d["Age"] == pytest.approx(1.0) and np.isnan(d["Gender"])


def test_run_global_shap_end_to_end(project):
    root, _, paths = project
    for key in ("a", "b"):
        rep = paths[key][0] / "tables"
        pd.DataFrame({"feature": pp.FEATURES, "importance_mean": np.linspace(0.1, 0.0, 10),
                      "importance_sd": 0.0}).to_csv(
            rep / "importance_permutation_random_forest_tuned.csv", index=False)
    outs = {}
    for key in ("a", "b"):
        cfg = ex.ExplainConfig(key, {"a": "train", "b": "test"}[key], n_explain=60,
                               n_background=40, n_robustness=30)
        s = ex.run_global_shap(cfg, n_boot=50)
        assert s["repeat_identical"] and s["settings"]["n_explain"] == 60
        assert float(s["max_additivity_error"]["path_dependent_grouped"]) < ex.ADDITIVITY_TOL
        imp = pd.read_csv(cfg.out_dir / "tables" / "shap_global_importance.csv")
        assert sorted(imp["feature"]) == sorted(pp.FEATURES)
        sample = pd.read_csv(cfg.out_dir / "tables" / "shap_values_sample.csv")
        assert ID_COL not in sample.columns and len(sample) == 60
        # base + SHAP = predicted probability, also after the CSV round trip (6 decimals).
        total = s["base_value_path_dependent"] + sample.filter(like="shap_").sum(axis=1)
        np.testing.assert_allclose(total, sample["predicted_churn_probability"], atol=1e-4)
        for f in ["shap_beeswarm.png", "shap_importance_bar.png", "shap_method_agreement.png"]:
            assert (cfg.out_dir / "figures" / f).stat().st_size > 0
        outs[key] = cfg.out_dir
    # Each experiment writes only to its own folder.
    assert outs["a"] != outs["b"] and outs["a"].name == "experiment_a"


# --------------------------------------- stage 3: dependence and cases ---

def test_mean_shap_by_value_and_step_find_a_planted_threshold():
    X, _ = pp.split_features_target(_frame(800, seed=9))
    g = pd.DataFrame(0.0, index=X.index, columns=pp.FEATURES)
    g["Age"] = np.where(X["Age"] > 50, 0.3, -0.1)          # a hard cut-off at 50 -> 51
    t = ex.mean_shap_by_value(g, X, "Age")
    assert t["rows"].sum() == 800 and (t["feature"] == "Age").all()
    s = ex.largest_shap_step(t)
    assert (s["step_from"], s["step_to"]) == (50, 51)
    assert s["shap_step"] == pytest.approx(0.4) and s["shap_range"] == pytest.approx(0.4)
    assert "shap_step" not in ex.largest_shap_step(ex.mean_shap_by_value(g, X, "Gender"))


def test_total_spend_uses_quantile_bins():
    X, _ = pp.split_features_target(_frame(800, seed=9))
    g = pd.DataFrame(0.0, index=X.index, columns=pp.FEATURES)
    g["Total Spend"] = np.where(X["Total Spend"] < 500, 0.2, -0.1)
    t = ex.mean_shap_by_value(g, X, "Total Spend")
    assert len(t) <= ex.SPEND_BINS and t["rows"].sum() == 800
    s = ex.largest_shap_step(t)
    assert s["step_from"] < s["step_boundary"] < s["step_to"]
    assert abs(s["step_boundary"] - 500) < 40            # located to within the bin widths


def test_category_values_are_real_levels():
    X, _ = pp.split_features_target(_frame(300, seed=9))
    g = pd.DataFrame(0.0, index=X.index, columns=pp.FEATURES)
    t = ex.mean_shap_by_value(g, X, "Contract Length")
    assert set(t["value"]) == {"Annual", "Monthly", "Quarterly"}


def test_interaction_scores_find_the_planted_partner():
    X, _ = pp.split_features_target(_frame(800, seed=10))
    g = pd.DataFrame(0.0, index=X.index, columns=pp.FEATURES)
    # Age's contribution depends on Support Calls at a fixed Age.
    g["Age"] = 0.01 * X["Age"] + 0.05 * X["Support Calls"]
    sc = ex.interaction_scores(g, X, "Age")
    assert sc.iloc[0]["colour_feature"] == "Support Calls"
    assert 0 <= sc["within_value_spread_explained"].min() and \
        sc["within_value_spread_explained"].max() <= 1


def test_select_cases_covers_every_error_and_threshold():
    y = np.array([1, 1, 0, 0, 1, 0, 1, 0, 0, 1])
    p = np.array([0.30, 0.995, 0.70, 0.005, 0.999, 0.001, 0.996, 0.40, 0.002, 0.45])
    c = ex.select_cases(p, y, threshold=0.42, seed=0, n_each=2)
    errs = c[c["category"].isin(["false negative", "false positive"])]
    assert sorted(errs["holdout_position"]) == [0, 2, 9]          # all errors at 0.5
    # 0.45 >= 0.42 so row 9 is right at the threshold; row 7 (0.40 < 0.42) is right too.
    assert set(c.loc[c["category"] == "confident churner", "holdout_position"]) <= {1, 4, 6}
    assert c["holdout_position"].is_unique
    assert (c.loc[c["category"] == "near threshold", "distance_to_threshold"]
            <= 0.42).all()
    assert (c["case"].str.match(r"^(FN|FP|ET|CC|CN|NT)-\d$")).all()


def test_select_cases_adds_errors_at_threshold_only():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.45, 0.01, 0.99, 0.30])           # row 0 wrong only at threshold 0.4
    c = ex.select_cases(p, y, threshold=0.4, seed=0, n_each=1)
    assert c.loc[c["category"] == "error at threshold only", "holdout_position"].tolist() == [0]


def test_case_contributions_reconcile():
    X, _ = pp.split_features_target(_frame(30, seed=11))
    g = pd.DataFrame(np.random.default_rng(3).normal(scale=0.05, size=(3, 10)),
                     columns=pp.FEATURES, index=X.index[:3])
    cases = pd.DataFrame({"case": ["FN-1", "FP-1", "CC-1"]})
    long = ex.case_contributions(g, X.loc[g.index], cases, base=0.5)
    assert len(long) == 30 and ID_COL not in long.columns
    totals = long.groupby("case")["shap"].sum()
    for c, (_, row) in zip(cases["case"], g.iterrows()):
        assert totals[c] == pytest.approx(row.sum())
    assert (long.groupby("case")["rank_in_case"].min() == 1).all()


def test_run_feature_and_local_end_to_end(project):
    root, _, paths = project
    sa_dir = root / "reports" / "statistical_analysis"
    sa_dir.mkdir(parents=True)
    for ds in ("train", "test"):
        pd.DataFrame({"feature": ["Age", "Support Calls"], "from_value": [50, 4],
                      "to_value": [51, 5], "rate_before": [0.3, 0.4], "rate_after": [1, 0.9],
                      "jump": [0.7, 0.5], "ci_low": [0.6, 0.4], "ci_high": [0.8, 0.6]}
                     ).to_csv(sa_dir / f"{ds}_largest_churn_rate_steps.csv", index=False)
    pd.DataFrame({"feature": ["Age"], "operator": [">"], "value": [50]}).to_csv(
        sa_dir / "rules_found_in_train.csv", index=False)
    for key in ("a", "b"):
        rep = paths[key][0]
        mt_ = json.loads((rep / "metrics.json").read_text())
        mt_["threshold"] = 0.4
        (rep / "metrics.json").write_text(json.dumps(mt_))
        hm = pd.read_csv(rep / "tables" / "holdout_metrics.csv")
        v = ex.load_verified_experiment(_cfg(key))
        p = mt.churn_proba(v.pipe, v.X_holdout)
        m = me.threshold_metrics(v.y_holdout, p, 0.4)
        pd.concat([hm, pd.DataFrame([{"model": "random_forest_tuned@0.40", **m}])]).to_csv(
            rep / "tables" / "holdout_metrics.csv", index=False, float_format="%.6f")
        pd.DataFrame({"feature": pp.FEATURES, "importance_mean": np.linspace(0.1, 0, 10),
                      "importance_sd": 0.0}).to_csv(
            rep / "tables" / "importance_permutation_random_forest_tuned.csv", index=False)
        cfg = ex.ExplainConfig(key, {"a": "train", "b": "test"}[key], n_explain=60,
                               n_background=30, n_robustness=30)
        ex.run_global_shap(cfg, n_boot=20)
        s = ex.run_feature_and_local(cfg)
        assert s["phase3_checks"]["every_error_selected"]
        assert float(s["max_additivity_error_cases"]) < ex.ADDITIVITY_TOL
        cases = pd.read_csv(cfg.out_dir / "tables" / "local_cases.csv")
        assert ID_COL not in cases.columns and "holdout_position" not in cases.columns
        # Waterfall totals reconcile with the predictions in the table.
        np.testing.assert_allclose(cases["base_value"] + cases["sum_of_shap"],
                                   cases["predicted_probability"], atol=1e-5)
        # The Phase 2 training-file rules are only attached to Experiment A.
        assert ("phase2_training_rules_flagging_row" in cases.columns) == (key == "a")
        assert ((cfg.out_dir / "tables" / "shap_pair_rule_contributions.csv").exists()
                == (key == "a"))
        near = s["total_spend_near_500"]
        assert near["trees"] == 15 and set(near["holdout"]) == {
            "499_to_below_500", "exactly_500", "above_500_to_501"}
        assert ((cfg.out_dir / "figures" / "dependence_age_by_support_calls.png").exists()
                == (key == "a"))
        for f in pp.FEATURES:
            assert (cfg.out_dir / "figures" /
                    f"dependence_{f.lower().replace(' ', '_')}.png").exists()
        for c in cases["case"]:
            assert (cfg.out_dir / "figures" / f"waterfall_{c.lower()}.png").exists()


def test_pair_rule_contributions_split_by_partner():
    X, _ = pp.split_features_target(_frame(600, seed=12))
    g = pd.DataFrame(0.0, index=X.index, columns=pp.FEATURES)
    both = (X["Usage Frequency"] < 10) & X["Tenure"].between(12, 24)
    g.loc[both, "Tenure"] = 0.2                      # Tenure only matters inside the pair
    t = ex.pair_rule_contributions(g, X)
    assert len(t) == len(ex.PAIR_RULES) * 2 * 4
    sel = t[(t["rule"].str.startswith("Usage")) & (t["feature"] == "Tenure")]
    hit = sel[sel["own_condition"] & sel["partner_condition"]]
    assert hit["mean_shap"].iloc[0] == pytest.approx(0.2) and hit["rows"].iloc[0] == both.sum()
    assert sel[~(sel["own_condition"] & sel["partner_condition"])]["mean_shap"].abs().max() == 0
    for _, grp in t.groupby(["rule", "feature"]):
        assert grp["rows"].sum() == len(X)            # the four cells cover every row once


def test_error_bound_is_a_power_of_ten_upper_bound():
    assert ex._error_bound(4.4e-15) == ex._error_bound(4.3e-15) == "1e-14"
    assert ex._error_bound(1e-14) == "1e-14" and ex._error_bound(0.0) == "0"
