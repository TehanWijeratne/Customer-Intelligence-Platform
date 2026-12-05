"""Tests for Phase 4 stage 4: interaction values, PDP/ICE and threshold crossing."""

import json

import numpy as np
import pandas as pd
import pytest

from churn import explainability as ex
from churn import explainability_effects as fx
from churn import model_evaluation as me
from churn import model_training as mt
from churn import preprocessing as pp
from churn.data import ID_COL
from test_explainability import _cfg, _fake_phase3, project  # noqa: F401  (fixture)
from test_model_training import _frame

F = pp.FEATURES


@pytest.fixture
def project2(tmp_path, monkeypatch):
    """Like `project`, but Total Spend on a 2-decimal grid, as in the real training file."""
    frames = {"train": _frame(500, seed=1), "test": _frame(400, seed=2)}
    frames["train"]["Total Spend"] = frames["train"]["Total Spend"].round(2)
    frames["test"]["Total Spend"] = frames["test"]["Total Spend"].round(0)
    monkeypatch.setattr(ex, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(ex, "load_dataset", lambda name: frames[name].copy())
    paths = {k: _fake_phase3(tmp_path, k, ds, frames[ds]) for k, ds in [("a", "train"),
                                                                        ("b", "test")]}
    return tmp_path, frames, paths


# ------------------------------------------------------- interaction values ---

def test_interaction_values_identities_and_chunking(project):  # noqa: F811
    v = ex.load_verified_experiment(_cfg("a"))
    X, _ = ex.stratified_sample(v.X_holdout, v.y_holdout, 24, 0)
    iv1, base, cols = fx.interaction_values(v.pipe, X, n_jobs=1)
    iv2, _, _ = fx.interaction_values(v.pipe, X, n_jobs=2)
    assert iv1.shape == (24, 15, 15) and np.array_equal(iv1, iv2)   # split doesn't matter
    res = ex.explain(v.pipe, ex.make_explainer(v.pipe), X)
    errs = fx.check_interactions(iv1, base, res.values.to_numpy(), res.proba)
    assert max(errs.values()) < 1e-9
    with pytest.raises(ex.AdditivityError):
        bad = iv1.copy()
        bad[0, 0, 1] += 0.01
        fx.check_interactions(bad, base, res.values.to_numpy(), res.proba)
    G = fx.group_interactions(iv1, cols)
    assert G.shape == (24, 10, 10)
    np.testing.assert_allclose(G.sum(axis=2), ex.group_onehot(res.values).to_numpy(), atol=1e-9)
    np.testing.assert_allclose(G.sum(axis=(1, 2)), iv1.sum(axis=(1, 2)), atol=1e-12)


def test_onehot_membership_maps_every_column_once():
    cols = ["Age", "Gender_Female", "Gender_Male", "Contract Length_Monthly"]
    M = fx.onehot_membership(cols)
    assert M.sum() == 4 and M[:, F.index("Gender")].sum() == 2
    with pytest.raises(KeyError):
        fx.onehot_membership(["Age", "Unknown"])


def test_within_feature_terms_are_the_off_diagonal_block():
    cols = ["Age", "Gender_Female", "Gender_Male", "Subscription Type_Basic",
            "Subscription Type_Premium", "Subscription Type_Standard",
            "Contract Length_Annual", "Contract Length_Monthly", "Contract Length_Quarterly"]
    iv = np.zeros((1, 9, 9))
    iv[0, 1, 2] = iv[0, 2, 1] = 0.03          # Female x Male
    iv[0, 1, 1] = 0.5                         # a diagonal term is not counted
    w = fx.within_feature_terms(iv, cols)
    assert w.loc[0, "Gender"] == pytest.approx(0.06) and w.loc[0, "Contract Length"] == 0


def _planted_G(n=400, seed=0):
    rng = np.random.default_rng(seed)
    G = np.zeros((n, 10, 10))
    a, b = F.index("Age"), F.index("Support Calls")
    G[:, a, b] = G[:, b, a] = rng.normal(0.03, 0.002, n)        # clear pair, total ~0.06
    t, u = F.index("Tenure"), F.index("Usage Frequency")
    G[:, t, u] = G[:, u, t] = rng.normal(0.002, 0.0002, n)      # weak pair, total ~0.004
    for k in range(10):
        G[:, k, k] = rng.normal(0, 0.05, n)
    return G


def test_pair_totals_and_strength_classes():
    G = _planted_G()
    pt = fx.pair_totals(G)
    assert pt.shape[1] == 45 and "Age x Support Calls" in pt
    np.testing.assert_allclose(pt["Age x Support Calls"], 2 * G[:, 0, 3])
    y = pd.Series(np.r_[np.zeros(200), np.ones(200)].astype(int))
    t = fx.interaction_pairs(G, y, n_boot=50, seed=0)
    s = t.set_index("pair")["strength"]
    assert s["Age x Support Calls"] == "clear" and s["Tenure x Usage Frequency"] == "weak"
    assert s["Gender x Contract Length"] == "negligible"
    assert t.iloc[0]["pair"] == "Age x Support Calls"


def test_interaction_by_feature_counts_each_pair_once():
    G = _planted_G()
    w = pd.DataFrame(0.0, index=range(len(G)), columns=["Gender", "Subscription Type",
                                                         "Contract Length"])
    t = fx.interaction_by_feature(G, w).set_index("feature")
    assert t.loc["Age", "strongest_partner"] == "Support Calls"
    # The feature's own half of the pair, not the full total.
    assert t.loc["Age", "mean_sum_abs_interaction_terms"] == pytest.approx(
        np.abs(G[:, 0, 3]).mean() + 0, rel=1e-9)
    assert ((t["interaction_share"] >= 0) & (t["interaction_share"] <= 1)).all()


def test_rule_cells_and_evidence():
    X, _ = pp.split_features_target(_frame(400, seed=5))
    rule = (X["Usage Frequency"] < 10) & X["Tenure"].between(12, 24)
    vals = pd.Series(np.where(rule, 0.05, 0.0), index=X.index)
    _, _, ca, cb = fx.SUSPECTED_PAIRS_A[2]
    c = fx.rule_cells(vals, X, ca, cb, n_boot=50)
    assert c["rows"].sum() == len(X) and len(c) == 4
    hit = c[c["condition_1_true"] & c["condition_2_true"]].iloc[0]
    assert hit["mean"] == pytest.approx(0.05) and hit["ci_low"] == pytest.approx(0.05)
    assert fx.evidence("clear", 0.01).startswith("clear model interaction")
    assert fx.evidence("weak", 0.01).startswith("weak model interaction")
    assert fx.evidence("clear", -0.01) == "model interaction, but not toward churn in the rule cell"
    assert fx.evidence("negligible", 0.05) == "no clear model interaction"
    assert fx.evidence("clear", np.nan) == "model interaction, but not toward churn in the rule cell"


def test_age_support_calls_breakdown_splits_the_rule_cell():
    X, _ = pp.split_features_target(_frame(400, seed=5))
    sc, age = X["Support Calls"], X["Age"]
    inside = age < 10 * sc
    vals = pd.Series(np.where(inside & sc.between(2, 5), 0.1, -0.05), index=X.index)
    t = fx.age_support_calls_breakdown(vals, X, n_boot=50)
    assert t["rows"].sum() == len(X) and t["post_hoc"].all()
    rule_cell = t[t["age_below_10x_support_calls"] & (t["support_calls_band"] != "SC 0-1")]
    assert rule_cell["rows"].sum() == int((inside & (sc >= 2)).sum())
    hit = t[(t["support_calls_band"] == "SC 2-5") & t["age_below_10x_support_calls"]].iloc[0]
    if hit["rows"]:
        assert hit["mean_pair_interaction"] == pytest.approx(0.1)


def test_sign_pattern_tells_saturation_from_reinforcement():
    n = 400
    G = np.zeros((n, 10, 10))
    a, b, c = F.index("Age"), F.index("Tenure"), F.index("Payment Delay")
    s = np.r_[np.ones(n // 2), -np.ones(n // 2)]
    G[:, a, a] = G[:, b, b] = G[:, c, c] = 0.1 * s
    G[:, a, b] = G[:, b, a] = -0.02 * s        # opposes the shared push
    G[:, a, c] = G[:, c, a] = 0.02 * s         # same direction as the shared push
    t = fx.interaction_sign_pattern(G, ["Age x Tenure", "Age x Payment Delay"]).set_index("pair")
    assert t.loc["Age x Tenure", "pattern"].startswith("opposes")
    assert t.loc["Age x Payment Delay", "pattern"] == "reinforces the shared push"


# ------------------------------------------------------------- PDP and ICE ---

def test_feature_grid_uses_real_categories_and_integer_range():
    X, _ = pp.split_features_target(_frame(300, seed=3))
    g = fx.feature_grid(X, "Contract Length")
    assert set(g) == set(X["Contract Length"]) and g.dtype == object
    a = fx.feature_grid(X, "Age")
    assert a[0] == X["Age"].min() and a[-1] == X["Age"].max() and np.all(np.diff(a) == 1)


def test_ice_matrix_matches_direct_prediction_and_batching(project):  # noqa: F811
    v = ex.load_verified_experiment(_cfg("b"))
    X = v.X_holdout.iloc[:7]
    for f in ["Age", "Contract Length"]:
        grid = fx.feature_grid(v.X_train, f)
        ice = fx.ice_matrix(v.pipe, X, f, grid)
        assert np.array_equal(ice, fx.ice_matrix(v.pipe, X, f, grid, batch=5))
        for k in (0, len(grid) - 1):
            Xk = X.copy()
            Xk[f] = grid[k]
            np.testing.assert_array_equal(ice[:, k], mt.churn_proba(v.pipe, Xk))
        if f == "Contract Length":     # every scored row has exactly one level switched on
            Xk = X.copy()
            Xk[f] = grid[0]
            oh = ex.transform(v.pipe, Xk).filter(like="Contract Length_")
            assert (oh.sum(axis=1) == 1).all()


def test_pdp_summary_on_a_planted_all_or_nothing_step():
    grid = np.arange(10)
    ice = np.zeros((100, 10))
    ice[:40, 5:] = 1.0                 # 40 rows jump by 1 at 4 -> 5, 60 rows never move
    s = fx.pdp_summary(ice, grid, "Age")
    assert (s["jump_from"], s["jump_to"]) == (4, 5) and s["pdp_jump"] == pytest.approx(0.4)
    assert s["share_rows_unaffected"] == pytest.approx(0.6)
    assert s["share_rows_same_direction"] == pytest.approx(0.4)
    assert s["share_rows_over_twice_jump"] == pytest.approx(0.4)
    assert s["pdp_conceals_variation"]
    ice2 = np.tile(np.r_[np.zeros(5), np.full(5, 0.4)], (100, 1))   # every row moves 0.4
    assert not fx.pdp_summary(ice2, grid, "Age")["pdp_conceals_variation"]


def test_partner_groups_a_rules_and_b_strongest_partner():
    X, _ = pp.split_features_target(_frame(200, seed=4))
    by = pd.DataFrame({"feature": F, "strongest_partner": ["Support Calls"] * 9 + ["Gender"]})
    steps = pd.DataFrame({"feature": F, "step_boundary": [50.5, 5.5, 9.5, 4.5, 20.5, 500, 15.5,
                                                          np.nan, np.nan, np.nan]})
    desc, g = fx.partner_groups("Gender", X, "train", by, steps)
    assert set(g) <= {"Last Interaction > 15", "Last Interaction <= 15"}
    desc, g = fx.partner_groups("Age", X, "test", by, steps)
    assert set(g) <= {"Support Calls < 4.5", "Support Calls >= 4.5"}
    desc, g = fx.partner_groups("Contract Length", X, "test", by, steps)
    assert set(g) <= {"Female", "Male"}


def test_pdp_features_criteria():
    imp = pd.DataFrame({"feature": F, "mean_abs_shap": [0.2, 0.001] + [0.05] * 8})
    a = fx.pdp_features("train", imp).set_index("feature")
    b = fx.pdp_features("test", imp).set_index("feature")
    assert a.loc["Tenure", "included"] and "pair rule" in a.loc["Tenure", "reason"]
    assert not b.loc["Tenure", "included"]


# ------------------------------------------------------ threshold crossing ---

class _StubPipe:
    """predict_proba: 0.8 when Age > 50 else 0.2; +0.25 for Monthly contracts."""

    def predict_proba(self, X):
        p = np.where(X["Age"] > 50, 0.8, 0.2) + np.where(X["Contract Length"] == "Monthly",
                                                         0.25, 0)
        p = np.clip(p, 0, 1)
        return np.c_[1 - p, p]


def test_crossing_table_finds_the_smallest_change():
    X = pd.DataFrame({"Age": [40, 60, 45], "Contract Length": ["Annual", "Annual", "Annual"]})
    p0 = mt.churn_proba(_StubPipe(), X)
    t = fx.crossing_table(_StubPipe(), X, p0, "Age", np.arange(18, 66), 0.5)
    assert t["can_cross"].all()
    assert list(t["change"]) == [11, -10, 6]
    assert list(t["nearest_crossing_value"]) == [51, 50, 51]
    assert np.isnan(t.loc[0, "smallest_decrease_that_crosses"])
    assert t.loc[0, "probability_at_crossing"] == pytest.approx(0.8)
    c = fx.crossing_table(_StubPipe(), X, p0, "Contract Length",
                          np.array(["Annual", "Monthly", "Quarterly"], dtype=object), 0.5)
    # 0.2 + 0.25 stays below 0.5; 0.8 + 0.25 is still above; nothing crosses.
    assert not c["can_cross"].any() and (c["crossing_levels"] == "").all()
    t2 = fx.crossing_table(_StubPipe(), X, p0, "Age", np.arange(18, 50), 0.5)
    assert not t2.loc[0, "can_cross"] and np.isnan(t2.loc[0, "change"])   # out of range


def test_crossing_values_cover_both_sides_of_every_split(project2):
    v = ex.load_verified_experiment(_cfg("a"))
    vals = fx.crossing_values(v, "Total Spend")
    r = fx.spend_resolution(v.X_train, v.X_holdout)
    cols = list(ex.transform(v.pipe, v.X_train.iloc[:5]).columns)
    j = cols.index("Total Spend")
    thr = np.concatenate([t.tree_.threshold[t.tree_.feature == j] for t in v.model.estimators_])
    lo, hi = v.X_train["Total Spend"].min(), v.X_train["Total Spend"].max()
    v32 = vals.astype(np.float32).astype(float)            # how the trees compare
    for t in thr[(thr > lo) & (thr < hi)]:
        below = vals[v32 <= t].max()
        above = vals[v32 > t].min()
        # Adjacent grid values: nothing valid lies between them.
        assert round(above - below, 6) == round(r, 6) and t - below < r + 1e-6
    X = v.X_holdout.iloc[:40]
    p0 = mt.churn_proba(v.pipe, X)
    assert fx.check_crossing_baseline(v.pipe, X, p0, "Total Spend", vals) == 0.0


def test_spend_resolution():
    a = pd.DataFrame({"Total Spend": [100.0, 500.01, 750.5]})
    b = pd.DataFrame({"Total Spend": [100.0, 501.0]})
    assert fx.spend_decimals(a) == 2 and fx.spend_decimals(b) == 0
    assert fx.spend_decimals(a, b) == 2 and fx.spend_resolution(b) == 1.0
    with pytest.raises(ex.ModelArtefactError):
        fx.spend_decimals(pd.DataFrame({"Total Spend": [np.pi]}))


def test_outcome_labels():
    lab = fx.outcome_labels(np.array([1, 0, 0, 1]), np.array([0.9, 0.1, 0.6, 0.2]), 0.5)
    assert list(lab) == ["churner, predicted churn", "non-churner, predicted stay",
                         "non-churner, predicted churn (FP)", "churner, predicted stay (FN)"]


# -------------------------------------------------------------- end to end ---

def _prepare_stage3(root, paths):
    sa_dir = root / "reports" / "statistical_analysis"
    sa_dir.mkdir(parents=True)
    for ds in ("train", "test"):
        pd.DataFrame({"feature": ["Age", "Support Calls"], "from_value": [50, 4],
                      "to_value": [51, 5], "rate_before": [0.3, 0.4], "rate_after": [1, 0.9],
                      "jump": [0.7, 0.5], "ci_low": [0.6, 0.4], "ci_high": [0.8, 0.6]}
                     ).to_csv(sa_dir / f"{ds}_largest_churn_rate_steps.csv", index=False)
    pd.DataFrame({"feature": ["Age"], "operator": [">"], "value": [50]}).to_csv(
        sa_dir / "rules_found_in_train.csv", index=False)
    cfgs = {}
    for key in ("a", "b"):
        rep = paths[key][0]
        m_ = json.loads((rep / "metrics.json").read_text())
        m_["threshold"] = 0.4
        (rep / "metrics.json").write_text(json.dumps(m_))
        hm = pd.read_csv(rep / "tables" / "holdout_metrics.csv")
        v = ex.load_verified_experiment(_cfg(key))
        p = mt.churn_proba(v.pipe, v.X_holdout)
        m = me.threshold_metrics(v.y_holdout, p, 0.4)
        pd.concat([hm, pd.DataFrame([{"model": "random_forest_tuned@0.40", **m}])]).to_csv(
            rep / "tables" / "holdout_metrics.csv", index=False, float_format="%.6f")
        pd.DataFrame({"feature": F, "importance_mean": np.linspace(0.1, 0, 10),
                      "importance_sd": 0.0}).to_csv(
            rep / "tables" / "importance_permutation_random_forest_tuned.csv", index=False)
        cfg = ex.ExplainConfig(key, {"a": "train", "b": "test"}[key], n_explain=60,
                               n_background=30, n_robustness=30)
        ex.run_global_shap(cfg, n_boot=20)
        ex.run_feature_and_local(cfg)
        cfgs[key] = cfg
    return cfgs


def test_stage4_end_to_end(project2):
    root, _, paths = project2
    cfgs = _prepare_stage3(root, paths)
    for key, cfg in cfgs.items():
        s = fx.run_interactions(cfg, n_boot=20)
        assert all(float(e) < ex.ADDITIVITY_TOL for e in s["checks"].values())
        assert float(s["row_sums_vs_saved_stage2_shap_max_gap"]) <= 1e-6
        assert ("suspected_pairs" in s) == (key == "a")
        p = fx.run_pdp_ice(cfg)
        assert float(p["ice_at_own_value_max_gap"]) == 0
        c = fx.run_threshold_crossing(cfg)
        assert c["cases_match_stage3"] and float(c["own_prediction_reproduced_max_gap"]) == 0
        tabs, figs = cfg.out_dir / "tables", cfg.out_dir / "figures"
        for name in ["interaction_pairs", "interaction_by_feature", "interaction_values_sample",
                     "interaction_sign_pattern", "pdp_ice_summary", "pdp_values",
                     "pdp_features", "threshold_crossing_cases", "threshold_crossing_sample",
                     "threshold_crossing_summary", "threshold_crossing_no_single_feature"]:
            t = pd.read_csv(tabs / f"{name}.csv")
            assert ID_COL not in t.columns and "holdout_position" not in t.columns
        assert len(pd.read_csv(tabs / "interaction_pairs.csv")) == 45
        assert (tabs / "interaction_suspected_pairs.csv").exists() == (key == "a")
        assert (tabs / "interaction_age_support_calls_posthoc.csv").exists() == (key == "a")
        for f in ["interaction_heatmap", "interaction_top_pairs", "interaction_detail",
                  "pdp_ice_heterogeneity", "threshold_crossing_cases",
                  "threshold_crossing_summary"]:
            assert (figs / f"{f}.png").exists()
        chosen = pd.read_csv(tabs / "pdp_features.csv")
        for f in chosen.loc[chosen["included"], "feature"]:
            assert (figs / f"pdp_ice_{f.lower().replace(' ', '_')}.png").exists()
        cases = pd.read_csv(tabs / "threshold_crossing_cases.csv")
        assert set(cases["feature"]) == set(F)
        assert list(dict.fromkeys(cases["case"])) == list(
            pd.read_csv(tabs / "local_cases.csv")["case"])
