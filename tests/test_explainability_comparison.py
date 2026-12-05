"""Tests for Phase 4 Stage 5 (A vs B comparison from saved outputs)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from churn import explainability_comparison as cx
from churn.preprocessing import FEATURES

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def _imp(a_order, b_order):
    rows = []
    for key, order in (("A", a_order), ("B", b_order)):
        for r, f in enumerate(order, start=1):
            v = 1.0 / r
            rows.append({"experiment": key, "feature": f, "phase2_abs_effect": v,
                         "phase3_rf_permutation_share": v, "phase4_mean_abs_shap": v})
    return pd.DataFrame(rows)


def test_rank_agreement_within_and_across_files():
    t = cx.rank_agreement(_imp(FEATURES, FEATURES[::-1])).set_index("comparison")["rho"]
    within = t[t.index.str.startswith("within")]
    across = t[t.index.str.startswith("across")]
    assert np.allclose(within, 1.0)
    assert np.allclose(across, -1.0)


def test_bar_pair_puts_first_label_on_top_with_a_above_b():
    fig, ax = plt.subplots()
    cx._bar_pair(ax, ["x", "y"], [1, 2], [3, 4])
    lo, hi = ax.get_ylim()
    assert lo > hi                                   # y axis runs downwards
    a_bar, b_bar = ax.patches[0], ax.patches[2]      # first label: A then B
    assert a_bar.get_y() < b_bar.get_y()             # A drawn above B
    plt.close(fig)


def test_step_text():
    assert cx._step_text(50.0, 51.0) == "50 -> 51"
    assert cx._step_text("Male", "Female") == "Male -> Female"


def test_missing_inputs_stop_the_run(tmp_path):
    with pytest.raises(FileNotFoundError):
        cx.run_comparison(tmp_path)
    assert not (tmp_path / "explainability" / "comparison").exists()


@pytest.mark.skipif(not (REPORTS / "explainability" / "experiment_b" / "crossing_summary.json")
                    .exists(), reason="needs the saved Phase 2-4 outputs")
def test_tables_from_saved_outputs():
    src = cx.Sources(REPORTS)
    imp = cx.importance_table(src)
    assert len(imp) == 2 * len(FEATURES)
    for key in "AB":
        t = imp[imp["experiment"] == key]
        assert sorted(t["phase4_shap_rank"]) == list(range(1, 11))
    steps = cx.steps_table(src)
    assert steps[steps["experiment"] == "A"]["shap_step_matches_phase2"].all()
    perf = cx.performance_table(src)
    assert (perf["holdout_errors"] == perf["holdout_fp"] + perf["holdout_fn"]).all()
    for t in (imp, steps, perf, cx.threshold_overview(src), cx.crossing_by_feature(src)):
        assert "CustomerID" not in t.columns and "holdout_position" not in t.columns
