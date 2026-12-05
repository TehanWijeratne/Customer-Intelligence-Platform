"""Tests for src/churn/preprocessing.py."""

import numpy as np
import pandas as pd
import pytest

from churn import preprocessing as pp
from churn.data import ID_COL, TARGET


def _frame(n=200, seed=0):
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
    df[TARGET] = np.repeat([1, 0], n // 2)  # ordered by label, like the real files
    return df


def test_spend_precision_modes():
    X = pd.DataFrame({"Total Spend": [499.6, 499.5, 500.5, 12.0]})
    assert list(pp.SpendPrecision("original").fit(X).transform(X)["Total Spend"]) == [
        499.6, 499.5, 500.5, 12.0]
    assert list(pp.SpendPrecision("truncate").fit(X).transform(X)["Total Spend"]) == [
        499, 499, 500, 12]
    # Halves round to the nearest even number.
    assert list(pp.SpendPrecision("round").fit(X).transform(X)["Total Spend"]) == [
        500, 500, 500, 12]


def test_spend_precision_does_not_change_input_and_rejects_bad_mode():
    X = pd.DataFrame({"Total Spend": [1.5, 2.5]})
    before = X.copy()
    pp.SpendPrecision("truncate").fit(X).transform(X)
    pd.testing.assert_frame_equal(X, before)
    with pytest.raises(ValueError):
        pp.SpendPrecision("ceil").fit(X)
    with pytest.raises(ValueError):
        pp.SpendPrecision("round").fit(pd.DataFrame({"x": [1.0]}))


def test_split_features_target_excludes_id():
    X, y = pp.split_features_target(_frame())
    assert ID_COL not in X.columns and TARGET not in X.columns
    assert list(X.columns) == pp.FEATURES and y.dtype == int


def test_holdout_split_is_shuffled_stratified_and_reproducible():
    df = _frame(1000)
    a = pp.holdout_split(df, test_size=0.2, seed=7)
    b = pp.holdout_split(df, test_size=0.2, seed=7)
    assert len(a["X_holdout"]) == 200
    assert a["y_holdout"].mean() == pytest.approx(0.5)      # stratified
    assert a["id_holdout"].equals(b["id_holdout"])          # reproducible
    # Shuffled: the label-ordered file still gives both classes in the holdout,
    # and the holdout rows are spread across the whole ID range.
    assert a["id_holdout"].min() < 100 and a["id_holdout"].max() > 900
    assert set(a["id_train"]).isdisjoint(set(a["id_holdout"]))


def test_preprocessor_output_shape_scaling_and_id_ignored():
    df = _frame()
    X, _ = pp.split_features_target(df)
    pre = pp.build_preprocessor(scale_numeric=True).fit(X)
    out = pre.transform(X)
    # 7 numeric + 2 + 3 + 3 one-hot columns
    assert out.shape == (len(df), 15)
    assert np.allclose(out[:, :7].mean(axis=0), 0, atol=1e-9)
    # Passing the ID column in as well changes nothing: it is dropped.
    with_id = df.drop(columns=TARGET)
    pre2 = pp.build_preprocessor(scale_numeric=True).fit(with_id)
    assert np.allclose(pre2.transform(with_id), out)
    assert "CustomerID" not in pre2.named_steps["columns"].get_feature_names_out()


def test_unseen_category_is_handled():
    df = _frame()
    X, _ = pp.split_features_target(df)
    pre = pp.build_preprocessor(scale_numeric=False).fit(X)
    new = X.head(1).copy()
    new["Contract Length"] = "Biennial"
    row = pre.transform(new)
    names = list(pre.named_steps["columns"].get_feature_names_out())
    contract_cols = [i for i, n in enumerate(names) if n.startswith("Contract Length_")]
    assert row[0, contract_cols].sum() == 0


def test_missing_values_are_imputed():
    df = _frame()
    X, _ = pp.split_features_target(df)
    X.loc[X.index[0], "Age"] = np.nan
    X.loc[X.index[1], "Gender"] = np.nan
    out = pp.build_preprocessor(scale_numeric=True).fit(X).transform(X)
    assert not np.isnan(out).any()


def test_make_cv_is_stratified_and_fixed():
    y = pd.Series([0] * 80 + [1] * 20)
    X = pd.DataFrame({"x": range(100)})
    folds1 = [v for _, v in pp.make_cv(5, seed=1).split(X, y)]
    folds2 = [v for _, v in pp.make_cv(5, seed=1).split(X, y)]
    assert all((a == b).all() for a, b in zip(folds1, folds2))
    assert all(y.iloc[v].mean() == pytest.approx(0.2) for v in folds1)


def test_spend_precision_summary():
    X = pd.DataFrame({"Total Spend": [499.6, 700.25, 800.0]})
    s = pp.spend_precision_summary(X).set_index("mode")
    assert s.loc["original", "rows_changed"] == 0
    assert s.loc["truncate", "rows_crossing_threshold"] == 0
    assert s.loc["round", "rows_crossing_threshold"] == 1
