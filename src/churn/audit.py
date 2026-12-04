"""Data audit helpers.

Each function takes a DataFrame and returns a small DataFrame or dict, so the
results can be checked in tests and saved to reports/audit/. Nothing here
changes the data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def overview(df: pd.DataFrame) -> dict:
    """Basic size information."""
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1e6, 2),
    }


def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: dtype, missing values and number of unique values."""
    return pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing": df.isna().sum(),
            "missing_pct": (df.isna().mean() * 100).round(4),
            "n_unique": df.nunique(dropna=True),
        }
    ).rename_axis("column").reset_index()


def fully_empty_rows(df: pd.DataFrame) -> int:
    """Rows where every column is missing."""
    return int(df.isna().all(axis=1).sum())


def duplicate_summary(df: pd.DataFrame, id_col: str | None = None) -> dict:
    """Exact duplicate rows, duplicates ignoring the ID, and repeated IDs."""
    out = {"exact_duplicate_rows": int(df.duplicated().sum())}
    if id_col is not None and id_col in df.columns:
        non_id = [c for c in df.columns if c != id_col]
        ids = df[id_col].dropna()
        out["duplicate_rows_ignoring_id"] = int(df.duplicated(subset=non_id).sum())
        out["repeated_ids"] = int(ids.duplicated().sum())
        out["missing_ids"] = int(df[id_col].isna().sum())
    return out


def target_distribution(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Counts and shares of each target value (missing values shown as NaN)."""
    counts = df[target].value_counts(dropna=False).sort_index()
    return pd.DataFrame(
        {"count": counts, "pct": (counts / counts.sum() * 100).round(2)}
    ).rename_axis(target).reset_index()


def categorical_values(df: pd.DataFrame, max_unique: int = 50) -> pd.DataFrame:
    """Value counts for text columns, with a flag for values that only differ
    by case or surrounding spaces (a common source of inconsistent labels)."""
    rows = []
    for col in df.select_dtypes(include=["object", "string", "category"]).columns:
        vc = df[col].value_counts(dropna=False)
        if len(vc) > max_unique:
            continue
        cleaned = pd.Series(vc.index.astype(str)).str.strip().str.lower()
        clash = cleaned.duplicated(keep=False).to_numpy()
        for (value, count), is_clash in zip(vc.items(), clash):
            rows.append(
                {"column": col, "value": value, "count": int(count),
                 "case_or_space_variant": bool(is_clash)}
            )
    return pd.DataFrame(rows, columns=["column", "value", "count", "case_or_space_variant"])


def numeric_summary(df: pd.DataFrame, exclude: list[str] | None = None) -> pd.DataFrame:
    """Describe numeric columns and count IQR outliers (1.5 x IQR rule).

    The IQR rule only flags unusual values. It does not mean they are wrong.
    """
    exclude = exclude or []
    num = df.select_dtypes(include="number").drop(columns=exclude, errors="ignore")
    rows = []
    for col in num.columns:
        s = num[col].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        rows.append(
            {
                "column": col, "count": int(s.size), "mean": s.mean(), "std": s.std(),
                "min": s.min(), "q1": q1, "median": s.median(), "q3": q3, "max": s.max(),
                "negative_values": int((s < 0).sum()),
                "non_integer_values": int((s % 1 != 0).sum()),
                "iqr_outliers": int(((s < low) | (s > high)).sum()),
            }
        )
    return pd.DataFrame(rows)


def churn_rate_by_value(df: pd.DataFrame, feature: str, target: str,
                        bins: int | None = None) -> pd.DataFrame:
    """Target rate for each value (or bin) of one feature.

    Used to spot features that split the target almost perfectly, which can
    point to leakage or to an artificial dataset.
    """
    data = df[[feature, target]].dropna()
    key = pd.cut(data[feature], bins=bins) if bins else data[feature]
    grouped = data.groupby(key, observed=True)[target].agg(["size", "mean"])
    grouped.columns = ["n", "target_rate"]
    grouped["target_rate"] = grouped["target_rate"].round(4)
    return grouped.rename_axis(feature).reset_index()


def pure_value_share(df: pd.DataFrame, feature: str, target: str) -> float:
    """Share of rows whose feature value has a target rate of exactly 0 or 1.

    A high share means that feature alone fully decides the label for many
    customers.
    """
    data = df[[feature, target]].dropna()
    rate = data.groupby(feature)[target].transform("mean")
    return float(((rate == 0) | (rate == 1)).mean())


def compare_schemas(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Column-by-column check that two files can be used together."""
    cols = list(dict.fromkeys(list(train.columns) + list(test.columns)))
    rows = []
    for c in cols:
        rows.append(
            {
                "column": c,
                "in_train": c in train.columns,
                "in_test": c in test.columns,
                "train_dtype": str(train[c].dtype) if c in train.columns else None,
                "test_dtype": str(test[c].dtype) if c in test.columns else None,
            }
        )
    out = pd.DataFrame(rows)
    out["dtype_match"] = out["train_dtype"] == out["test_dtype"]
    return out


def compare_categories(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Categories that appear in only one of the two files."""
    rows = []
    shared = [c for c in train.columns if c in test.columns]
    for c in train[shared].select_dtypes(include=["object", "string", "category"]).columns:
        a, b = set(train[c].dropna().unique()), set(test[c].dropna().unique())
        rows.append({"column": c, "only_in_train": sorted(map(str, a - b)),
                     "only_in_test": sorted(map(str, b - a))})
    return pd.DataFrame(rows)


def ks_statistic(a: pd.Series, b: pd.Series) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (largest gap between the two
    empirical CDFs). Written with NumPy so SciPy is not needed yet.
    0 = identical distributions, 1 = no overlap at all."""
    a = np.sort(a.dropna().to_numpy())
    b = np.sort(b.dropna().to_numpy())
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / a.size
    cdf_b = np.searchsorted(b, grid, side="right") / b.size
    return float(np.max(np.abs(cdf_a - cdf_b)))


def compare_numeric(train: pd.DataFrame, test: pd.DataFrame,
                    exclude: list[str] | None = None) -> pd.DataFrame:
    """Mean, median and KS statistic for each shared numeric column."""
    exclude = exclude or []
    shared = [c for c in train.select_dtypes(include="number").columns
              if c in test.columns and c not in exclude]
    rows = []
    for c in shared:
        rows.append(
            {
                "column": c,
                "train_mean": train[c].mean(), "test_mean": test[c].mean(),
                "train_median": train[c].median(), "test_median": test[c].median(),
                "train_min": train[c].min(), "test_min": test[c].min(),
                "train_max": train[c].max(), "test_max": test[c].max(),
                "ks_statistic": round(ks_statistic(train[c], test[c]), 4),
            }
        )
    return pd.DataFrame(rows)


def id_overlap(train: pd.DataFrame, test: pd.DataFrame, id_col: str) -> dict:
    """How many IDs appear in both files, and whether the ID ranges overlap."""
    a, b = set(train[id_col].dropna()), set(test[id_col].dropna())
    return {
        "shared_ids": len(a & b),
        "train_id_range": [float(min(a)), float(max(a))],
        "test_id_range": [float(min(b)), float(max(b))],
    }


def range_by_target(df: pd.DataFrame, feature: str, target: str) -> pd.DataFrame:
    """Min and max of a numeric feature within each target class.

    If one class never goes past a value that the other class reaches, the
    label is fully decided above that value.
    """
    return (df.groupby(target)[feature].agg(["min", "max", "size"])
            .rename_axis(target).reset_index().assign(feature=feature))


def target_rate_by_id_order(df: pd.DataFrame, id_col: str, target: str,
                            n_groups: int = 10) -> pd.DataFrame:
    """Target rate across ID deciles. An ID should carry no information about
    the label; a strong trend means the rows were sorted or built by label."""
    groups = pd.qcut(df[id_col], n_groups)
    out = df.groupby(groups, observed=True)[target].agg(["size", "mean"])
    out.columns = ["n", "target_rate"]
    out["target_rate"] = out["target_rate"].round(4)
    return out.rename_axis("id_range").reset_index().astype({"id_range": str})


def non_integer_share_by_target(df: pd.DataFrame, feature: str, target: str) -> dict:
    """Share of non-integer values within each target class (checks whether
    number formatting differs by label)."""
    s = df[[feature, target]].dropna()
    share = s.groupby(target)[feature].apply(lambda x: float((x % 1 != 0).mean()))
    return {str(k): round(v, 4) for k, v in share.items()}


def shared_id_agreement(train: pd.DataFrame, test: pd.DataFrame, id_col: str,
                        columns: list[str]) -> dict:
    """For IDs found in both files, how often each column has the same value.
    Low agreement means the same ID refers to different customers."""
    m = train.merge(test, on=id_col, suffixes=("_train", "_test"))
    return {c: round(float((m[f"{c}_train"] == m[f"{c}_test"]).mean()), 4) for c in columns}


def exact_row_overlap(train: pd.DataFrame, test: pd.DataFrame, id_col: str) -> int:
    """Test rows whose non-ID values exactly match some training row."""
    cols = [c for c in train.columns if c != id_col and c in test.columns]
    train_keys = set(map(tuple, train[cols].dropna().to_numpy()))
    return int(sum(tuple(r) in train_keys for r in test[cols].dropna().to_numpy()))
