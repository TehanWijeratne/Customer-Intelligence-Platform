"""Tests for src/churn/data.py (loading, schema check, light cleaning)."""

import numpy as np
import pandas as pd
import pytest

from churn import data


def _raw_frame(rows=3):
    """A small frame with the real column layout."""
    df = pd.DataFrame({
        "CustomerID": np.arange(1, rows + 1, dtype=float),
        "Age": [30.0] * rows, "Gender": ["Male"] * rows, "Tenure": [10.0] * rows,
        "Usage Frequency": [5.0] * rows, "Support Calls": [1.0] * rows,
        "Payment Delay": [3.0] * rows, "Subscription Type": ["Basic"] * rows,
        "Contract Length": ["Annual"] * rows, "Total Spend": [500.25] * rows,
        "Last Interaction": [7.0] * rows, "Churn": [0.0] * rows,
    })
    return df[data.EXPECTED_COLUMNS]


def test_clean_drops_fully_empty_row_and_casts_integers():
    df = pd.concat([_raw_frame(), pd.DataFrame([[np.nan] * 12],
                                               columns=data.EXPECTED_COLUMNS)])
    out = data.clean_for_analysis(df)
    assert len(out) == 3
    assert out["Age"].dtype == "int64" and out["Churn"].dtype == "int64"
    # Total Spend keeps its decimals.
    assert out["Total Spend"].iloc[0] == 500.25


def test_clean_does_not_change_input():
    df = _raw_frame()
    before = df.copy()
    data.clean_for_analysis(df)
    pd.testing.assert_frame_equal(df, before)


def test_clean_rejects_partly_missing_rows():
    df = _raw_frame()
    df.loc[0, "Age"] = np.nan
    with pytest.raises(ValueError, match="Partly missing"):
        data.clean_for_analysis(df)


def test_clean_rejects_non_integer_in_integer_column():
    df = _raw_frame()
    df.loc[0, "Tenure"] = 10.5
    with pytest.raises(ValueError, match="Tenure"):
        data.clean_for_analysis(df)


def test_validate_schema_reports_missing_column():
    with pytest.raises(ValueError, match="Churn"):
        data.validate_schema(_raw_frame().drop(columns="Churn"))


def test_raw_path_errors(tmp_path):
    with pytest.raises(KeyError):
        data.raw_path("validation")
    with pytest.raises(FileNotFoundError, match="data/README.md"):
        data.raw_path("train", raw_dir=tmp_path)


def test_load_dataset_reads_from_given_folder(tmp_path):
    _raw_frame().to_csv(tmp_path / data.RAW_FILES["test"], index=False)
    out = data.load_dataset("test", raw_dir=tmp_path)
    assert list(out.columns) == data.EXPECTED_COLUMNS and len(out) == 3
