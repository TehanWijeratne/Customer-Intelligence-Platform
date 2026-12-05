"""The Phase 4 charts draw without errors on small synthetic inputs."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from churn import explainability as ex
from churn import explainability_plots as xp
from churn import preprocessing as pp
from test_model_training import _frame


def _inputs():
    X, y = pp.split_features_target(_frame(150, seed=8))
    g = pd.DataFrame(np.random.default_rng(2).normal(scale=0.05, size=(150, 10)),
                     columns=pp.FEATURES, index=X.index)
    return X, y, g


def test_beeswarm_bar_and_agreement_plots_draw():
    X, y, g = _inputs()
    imp = ex.bootstrap_importance(g, y, n_boot=30, seed=0)
    table, _ = ex.method_agreement(g, g * 1.1)
    figs = [xp.plot_beeswarm(g, X, "t"), xp.plot_importance_bar(imp, "t", "#2A9D8F"),
            xp.plot_method_agreement(table, "t", "#2A9D8F")]
    for f in figs:
        assert f is not None
        plt.close(f)


def test_swarm_offsets_stay_inside_the_row():
    off = xp._swarm_offsets(np.zeros(50), np.random.default_rng(0))
    assert np.abs(off).max() <= 0.4 + 1e-12 and len(np.unique(off)) > 1


def test_stage3_plots_draw():
    X, y, g = _inputs()
    t = ex.mean_shap_by_value(g, X, "Age")
    step = ex.largest_shap_step(t)
    ref = {"from_value": 50, "to_value": 51}
    figs = [xp.plot_dependence(g, X, "Age", "Support Calls", t, step, ref, "t"),
            xp.plot_dependence(g, X, "Contract Length", "Gender",
                               ex.mean_shap_by_value(g, X, "Contract Length"),
                               {"feature": "Contract Length"}, None, "t"),
            xp.plot_dependence(g, X, "Total Spend", "Age", ex.mean_shap_by_value(g, X, "Total Spend"),
                               ex.largest_shap_step(ex.mean_shap_by_value(g, X, "Total Spend")),
                               None, "t"),
            xp.plot_age_by_support_calls(g, X, ex.SUPPORT_CALL_GROUPS, "t"),
            xp.plot_waterfall(g.iloc[0], X.iloc[0], 0.5, "t"),
            xp.plot_waterfall(g.iloc[1], X.iloc[1], 0.5, "t", threshold=0.18)]
    for f in figs:
        assert f is not None
        plt.close(f)


def test_waterfall_shows_zero_not_minus_zero_and_keeps_axes_aligned():
    c = pd.Series([-0.3, -0.2000000000000001], index=["Age", "Tenure"])   # sums to ~-1e-17
    f = xp.plot_waterfall(c, pd.Series({"Age": 1, "Tenure": 2}), 0.5, "t", threshold=0.18)
    labels = [t.get_text() for a in f.axes for t in a.get_xticklabels()]
    assert "$ = 0$" in labels and "$ = −0$" not in labels
    assert len({a.get_xlim() for a in f.axes}) == 1                  # f(x) label still aligned
    plt.close(f)
