"""Tests for src/churn/statistical_analysis.py.

Small synthetic tables with known answers. A fixed seed is used wherever
random numbers are needed.
"""

import numpy as np
import pandas as pd
import pytest

from churn import statistical_analysis as sa

RNG = np.random.default_rng(0)


# --- building blocks -------------------------------------------------------

def test_wilson_ci_known_values():
    low, high = sa.wilson_ci(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-4)
    assert high == pytest.approx(0.5962, abs=1e-4)
    low, high = sa.wilson_ci(0, 10)
    assert low == pytest.approx(0.0, abs=1e-12) and 0 < high < 0.35


def test_rate_table():
    df = pd.DataFrame({"g": ["a", "a", "b", "b"], "y": [1, 0, 1, 1]})
    t = sa.rate_table(df, "g", "y").set_index("g")
    assert t.loc["a", "rate"] == 0.5 and t.loc["b", "rate"] == 1.0
    assert (t["ci_low"] <= t["rate"]).all() and (t["ci_high"] >= t["rate"] - 1e-12).all()


def test_proportion_difference_sign_and_ci():
    d = sa.proportion_difference(60, 100, 40, 100)
    assert d["difference"] == pytest.approx(0.2)
    assert d["ci_low"] < 0.2 < d["ci_high"]


def test_chi_square_perfect_and_no_association():
    a = pd.Series([0, 1] * 500)
    perfect = sa.chi_square_test(a, a, n_boot=50)
    assert perfect["effect_size"] == pytest.approx(1.0)
    b = pd.Series(np.repeat([0, 1], 500))  # balanced against a, so V = 0
    none = sa.chi_square_test(a, b, n_boot=50)
    assert none["effect_size"] == pytest.approx(0.0, abs=1e-9)


def test_cramers_v_bootstrap_is_reproducible():
    a = pd.Series(RNG.integers(0, 3, 2000))
    b = pd.Series((a + RNG.integers(0, 2, 2000)) % 3)
    ci1 = sa.cramers_v_bootstrap_ci(a, b, n_boot=100, seed=7)
    ci2 = sa.cramers_v_bootstrap_ci(a, b, n_boot=100, seed=7)
    assert ci1 == ci2
    v = sa.chi_square_test(a, b, n_boot=100)["effect_size"]
    assert ci1[0] <= v <= ci1[1]


def test_rank_biserial_extremes():
    high, low = pd.Series(np.arange(10, 20)), pd.Series(np.arange(0, 10))
    assert sa.rank_biserial_test(high, low)["effect_size"] == pytest.approx(1.0)
    assert sa.rank_biserial_test(low, high)["effect_size"] == pytest.approx(-1.0)
    same = pd.Series([1, 2, 3, 4] * 50)
    r = sa.rank_biserial_test(same, same)
    assert r["effect_size"] == pytest.approx(0.0)
    assert r["ci_low"] < 0 < r["ci_high"]


def test_hanley_mcneil_close_to_bootstrap_on_continuous_data():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 3000)
    x = rng.normal(size=3000) + 0.5 * y
    hm = sa.rank_biserial_test(x[y == 1], x[y == 0])
    lo, hi = sa.rank_biserial_bootstrap_ci(x, y, n_boot=200, seed=1)
    assert lo < hm["effect_size"] < hi
    assert abs(hm["ci_low"] - lo) < 0.02 and abs(hm["ci_high"] - hi) < 0.02


def test_ci_method_checks_output():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"x": rng.integers(0, 10, 500), "g": rng.choice(["a", "b"], 500),
                       "y": rng.integers(0, 2, 500)})
    out = sa.ci_method_checks(df, ["x"], ["g"], "y", seeds=(1, 2), n_boot=50)
    assert set(out) == {"rank_biserial", "cramers_v_seeds"}
    assert out["cramers_v_seeds"].loc[0, "seeds"] == 2
    assert out["rank_biserial"].loc[0, "max_bound_difference"] >= 0


def test_runs_test_detects_clumping_and_alternation():
    sorted_seq = np.array([0] * 50 + [1] * 50)
    clumped = sa.runs_test(sorted_seq)
    assert clumped["runs"] == 2 and clumped["z"] < -5
    alternating = sa.runs_test(np.array([0, 1] * 50))
    assert alternating["runs"] == 100 and alternating["z"] > 5
    with pytest.raises(ValueError):
        sa.runs_test(np.ones(10))


def test_longest_runs():
    df = pd.DataFrame({"id": range(1, 11), "y": [1, 1, 0, 1, 1, 1, 1, 0, 0, 1]})
    runs = sa.longest_runs(df, "id", "y").set_index("label")
    assert runs.loc[1, "length"] == 4 and runs.loc[1, "start_id"] == 4
    assert runs.loc[0, "length"] == 2


def test_ks_and_holm():
    a = pd.Series(np.arange(100))
    assert sa.ks_test(a, a)["effect_size"] == 0.0
    adj = sa.holm_adjust(pd.Series([0.01, 0.04, 0.03]))
    # Holm: sorted p * (m - rank), then made monotone.
    assert list(adj.round(4)) == [0.03, 0.06, 0.06]


def test_magnitude_label():
    assert sa.magnitude_label(0.05, "cramers_v") == "negligible"
    assert sa.magnitude_label(-0.6, "rank_biserial") == "large"


# --- feature tests and comparisons ----------------------------------------

def _toy(n=400, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 10, n)
    return pd.DataFrame({"x": x, "g": rng.choice(["a", "b"], n),
                         "y": (x >= 5).astype(int)})


def test_feature_target_tests_shapes_and_no_mutation():
    df = _toy()
    before = df.copy()
    out = sa.feature_target_tests(df, ["x"], ["g"], "y")
    pd.testing.assert_frame_equal(df, before)
    assert set(out["feature"]) == {"x", "g"}
    assert out.set_index("feature").loc["x", "effect_size"] > 0.9
    assert (out["p_holm"] >= out["p_value"]).all()


def test_relationship_comparison_flags_reversal():
    a = pd.DataFrame({"feature": ["x"], "effect_size_name": ["rank-biserial r"],
                      "effect_size": [0.3], "ci_low": [0.2], "ci_high": [0.4]})
    b = a.assign(effect_size=[-0.3], ci_low=[-0.4], ci_high=[-0.2])
    assert bool(sa.relationship_comparison(a, b)["direction_reversed"].iloc[0])
    c = a.assign(effect_size=[0.0], ci_low=[-0.1], ci_high=[0.1])
    assert not bool(sa.relationship_comparison(a, c)["direction_reversed"].iloc[0])


def test_largest_steps_finds_the_jump():
    df = pd.DataFrame({"x": np.repeat(np.arange(10), 100)})
    df["y"] = (df["x"] >= 6).astype(int)
    top = sa.largest_steps(df, "x", "y", top=1).iloc[0]
    assert (top["from_value"], top["to_value"]) == (5, 6) and top["jump"] == 1.0


# --- investigations -------------------------------------------------------

def test_decimal_places():
    s = pd.Series([1.0, 2.5, 3.25, 602.55, 100.10])
    assert list(sa.decimal_places(s)) == [0, 1, 2, 2, 1]


def test_precision_investigation_separates_block_from_label():
    # Decimals depend only on the ID block; churn is mixed within each block.
    n = 1000
    df = pd.DataFrame({"id": np.arange(n),
                       "y": np.tile([0, 1], n // 2)})
    df["spend"] = np.where(df["id"] < 500, 100.0, 100.5)
    out = sa.precision_investigation(df, "spend", "id", "y")
    assert out["first_id_with_decimals"] == 500
    blocks = out["within_block_tests"].set_index("id_block")
    assert blocks.loc["ID >= 500", "decimal_share_churn_0"] == 1.0
    assert blocks.loc["ID >= 500", "decimal_share_churn_1"] == 1.0


def test_rounding_check_counts_threshold_crossings():
    df = pd.DataFrame({"spend": [499.4, 499.6, 600.0, 700.25], "y": [1, 1, 0, 0]})
    out = sa.rounding_check(df, "spend", "y", threshold=500)
    assert out["rows_changed"] == 3
    assert out["rows_crossing_threshold"] == 1  # 499.6 -> 500
    assert out["max_absolute_change"] == pytest.approx(0.4)


def test_find_pure_cutoffs_and_describe_segments():
    df = pd.DataFrame({"x": [1, 2, 3, 8, 9], "c": ["a", "a", "b", "b", "z"],
                       "y": [0, 0, 0, 1, 1]})
    rules = sa.find_pure_cutoffs(df, ["x"], ["c"], "y")
    assert {(r.feature, r.operator, str(r.value)) for r in rules.itertuples()} == {
        ("x", ">", "3"), ("c", "==", "z")}
    seg = sa.evaluate_rules(df, rules, "y").set_index("rule")
    union = seg.loc["ANY rule (union)"]
    assert union["churn_rate_flagged"] == 1.0 and union["label_agreement"] == 1.0
    assert union["majority_share"] == 0.6


def test_find_pure_cutoffs_returns_empty_frame_with_columns():
    df = pd.DataFrame({"x": [1, 2, 1, 2], "y": [0, 1, 1, 0]})
    out = sa.find_pure_cutoffs(df, ["x"], [], "y")
    assert out.empty and list(out.columns) == ["feature", "operator", "value"]


def test_rule_mask_rejects_unknown_operator():
    with pytest.raises(ValueError):
        sa.rule_mask(pd.DataFrame({"x": [1]}), "x", ">=", 1)


def test_pairwise_pure_cells_finds_interaction():
    # Churn only when g == "f" AND x > 5: neither feature alone is pure.
    df = pd.DataFrame({"g": np.repeat(["f", "m"], 200),
                       "x": np.tile(np.arange(10), 40)})
    df["y"] = ((df["g"] == "f") & (df["x"] > 5)).astype(int)
    out = sa.pairwise_pure_cells(df, ["g", "x"], "y", min_cell=5)
    top = out.iloc[0]
    assert top["share_of_churners"] == 1.0
    assert sa.find_pure_cutoffs(df, ["x"], ["g"], "y").empty


def test_id_investigation_on_sorted_file():
    n = 400
    df = pd.DataFrame({"id": np.arange(n), "y": np.repeat([1, 0], n // 2),
                       "f": RNG.integers(0, 10, n)})
    out = sa.id_investigation(df, "id", "y", ["f"], n_bands=4)
    assert out["id_vs_target"]["effect_size"] == pytest.approx(-1.0)
    assert out["runs"]["runs"] == 2
    # Bands come back in ID order.
    assert list(out["bands"]["rate"]) == [1.0, 1.0, 0.0, 0.0]


def test_shift_tests_detects_shift():
    a = pd.DataFrame({"x": RNG.normal(0, 1, 500), "c": ["p"] * 400 + ["q"] * 100})
    b = pd.DataFrame({"x": RNG.normal(1, 1, 500), "c": ["p"] * 100 + ["q"] * 400})
    out = sa.shift_tests(a, b, ["x"], ["c"]).set_index("feature")
    assert out.loc["x", "effect_size"] > 0.3
    assert out.loc["x", "rank_biserial_a_vs_b"] < 0  # a tends to be lower
    assert out.loc["c", "effect_size"] == pytest.approx(0.6, abs=0.01)
