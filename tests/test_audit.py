"""Tests for src/churn/audit.py.

Each test uses a tiny hand-made table where the right answer is obvious, so a
wrong result points to a bug in the function rather than in the data.
"""

import numpy as np
import pandas as pd
import pytest

from churn import audit


@pytest.fixture
def small():
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 4, np.nan],
            "plan": ["Basic", "basic ", "Premium", "Premium", "Premium", np.nan],
            "calls": [0, 1, 9, 10, 10, np.nan],
            "spend": [100.0, 150.5, 900.0, 950.0, 950.0, np.nan],
            "churn": [0, 0, 1, 1, 1, np.nan],
        }
    )


def test_column_profile_counts_missing(small):
    prof = audit.column_profile(small).set_index("column")
    assert prof.loc["calls", "missing"] == 1
    assert prof.loc["plan", "n_unique"] == 3


def test_fully_empty_rows(small):
    assert audit.fully_empty_rows(small) == 1


def test_duplicate_summary(small):
    d = audit.duplicate_summary(small, id_col="id")
    assert d["exact_duplicate_rows"] == 1
    assert d["repeated_ids"] == 1
    assert d["missing_ids"] == 1


def test_target_distribution_sums_to_100(small):
    dist = audit.target_distribution(small.dropna(), "churn")
    assert dist["count"].sum() == 5
    assert dist["pct"].sum() == pytest.approx(100.0)


def test_categorical_values_flags_case_and_space_variants(small):
    cats = audit.categorical_values(small)
    flagged = set(cats.loc[cats["case_or_space_variant"], "value"])
    assert flagged == {"Basic", "basic "}


def test_numeric_summary_iqr_and_non_integer():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6, 7, 8, 9, 100], "y": [0.5] + [1.0] * 9})
    s = audit.numeric_summary(df).set_index("column")
    assert s.loc["x", "iqr_outliers"] == 1
    assert s.loc["y", "non_integer_values"] == 1


def test_pure_value_share(small):
    # Every 'calls' value has only one churn class, so the share is 1.
    assert audit.pure_value_share(small, "calls", "churn") == 1.0


def test_range_by_target(small):
    r = audit.range_by_target(small.dropna(), "calls", "churn").set_index("churn")
    assert r.loc[0, "max"] == 1 and r.loc[1, "min"] == 9


def test_non_integer_share_by_target(small):
    share = audit.non_integer_share_by_target(small, "spend", "churn")
    assert share == {"0.0": 0.5, "1.0": 0.0}


def test_ks_statistic_bounds():
    a = pd.Series(np.arange(100))
    assert audit.ks_statistic(a, a) == 0.0
    assert audit.ks_statistic(a, a + 1000) == 1.0


def test_compare_schemas_detects_missing_column_and_dtype():
    train = pd.DataFrame({"a": [1.0], "b": ["x"]})
    test = pd.DataFrame({"a": [1]})
    cmp = audit.compare_schemas(train, test).set_index("column")
    assert not cmp.loc["b", "in_test"]
    assert not cmp.loc["a", "dtype_match"]


def test_shared_id_agreement():
    train = pd.DataFrame({"id": [1, 2], "age": [30, 40]})
    test = pd.DataFrame({"id": [1, 2], "age": [30, 41]})
    assert audit.shared_id_agreement(train, test, "id", ["age"]) == {"age": 0.5}


def test_exact_row_overlap_ignores_id():
    train = pd.DataFrame({"id": [1, 2], "age": [30, 40]})
    test = pd.DataFrame({"id": [9, 8], "age": [30, 50]})
    assert audit.exact_row_overlap(train, test, "id") == 1
