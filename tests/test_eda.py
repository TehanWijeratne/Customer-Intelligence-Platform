"""Tests for src/churn/eda.py (tables and chart functions)."""

import numpy as np
import pandas as pd
import pytest

from churn import eda

RNG = np.random.default_rng(0)


def _frame(n=300):
    return pd.DataFrame({
        "Age": RNG.integers(18, 66, n), "Total Spend": RNG.uniform(100, 1000, n),
        "Gender": RNG.choice(["Female", "Male"], n),
        "Contract Length": RNG.choice(["Monthly", "Quarterly", "Annual"], n),
        "Subscription Type": RNG.choice(["Basic", "Standard", "Premium"], n),
        "Churn": RNG.integers(0, 2, n),
    })


NUM = ["Age", "Total Spend"]
CAT = ["Gender", "Contract Length", "Subscription Type"]


def test_encode_for_correlation_uses_ordinal_codes():
    df = _frame()
    enc = eda.encode_for_correlation(df, NUM, CAT, "Churn")
    assert set(enc["Contract Length"].unique()) <= {0, 1, 2}
    assert (enc.loc[df["Contract Length"] == "Annual", "Contract Length"] == 2).all()


def test_encode_rejects_unknown_category():
    df = _frame()
    df.loc[0, "Gender"] = "Unknown"
    with pytest.raises(ValueError, match="Gender"):
        eda.encode_for_correlation(df, NUM, CAT, "Churn")


def test_vif_independent_vs_collinear():
    x = RNG.normal(size=2000)
    df = pd.DataFrame({"a": x, "b": RNG.normal(size=2000),
                       "c": x + RNG.normal(scale=0.1, size=2000)})
    vif = eda.vif_table(df, ["a", "b", "c"]).set_index("feature")["vif"]
    assert vif["b"] == pytest.approx(1.0, abs=0.05)
    assert vif["a"] > 50 and vif["c"] > 50


def test_summary_by_target_and_iqr():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6, 7, 8, 9, 100], "Churn": [0] * 5 + [1] * 5})
    s = eda.summary_by_target(df, ["x"], "Churn").set_index("feature")
    assert s.loc["x", "mean_churn_0"] == 3 and s.loc["x", "max_churn_1"] == 100
    assert eda.iqr_outlier_counts(df, ["x"]).loc[0, "outliers"] == 1


def test_plots_return_figures_and_save_reproducibly(tmp_path):
    eda.set_style()
    df = _frame()
    data = {"train": df, "test": _frame()}
    figs = [
        eda.plot_target_distribution(data, "Churn"),
        eda.plot_numeric_histograms(df, NUM, "Churn", "t"),
        eda.plot_numeric_boxplots(df, NUM, "Churn", "t", kind="violin"),
        eda.plot_categorical(df, CAT, "Churn", "t"),
        eda.plot_churn_rate_by_value(data, NUM, "Churn"),
        eda.plot_distribution_comparison(data, NUM, CAT),
    ]
    for i, fig in enumerate(figs):
        eda.save_figure(fig, tmp_path / f"f{i}.png")
        assert (tmp_path / f"f{i}.png").stat().st_size > 1000

    # Same input -> byte-identical PNG (no timestamps in the file).
    eda.save_figure(eda.plot_target_distribution(data, "Churn"), tmp_path / "a.png")
    eda.save_figure(eda.plot_target_distribution(data, "Churn"), tmp_path / "b.png")
    assert (tmp_path / "a.png").read_bytes() == (tmp_path / "b.png").read_bytes()


def test_error_bar_helper_never_negative():
    lo, hi = eda._err([1.0, 0.5], [0.99, 0.4], [0.9999999999, 0.6])
    assert (lo >= 0).all() and (hi >= 0).all()
