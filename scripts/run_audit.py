"""Run the initial data audit on the raw Kaggle files.

Usage (from the project root):
    .venv/Scripts/python.exe scripts/run_audit.py

Reads data/raw/, writes tables to reports/audit/ and prints a short summary.
It does not change or clean the raw files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churn import audit  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "reports" / "audit"
TRAIN_FILE = RAW / "customer_churn_dataset-training-master.csv"
TEST_FILE = RAW / "customer_churn_dataset-testing-master.csv"

# Confirmed by reading the header of both files, not assumed.
ID_COL = "CustomerID"
TARGET = "Churn"


def audit_one(name: str, df: pd.DataFrame) -> dict:
    """Run the single-file checks and save the tables."""
    audit.column_profile(df).to_csv(OUT / f"{name}_column_profile.csv", index=False)
    audit.categorical_values(df).to_csv(OUT / f"{name}_categorical_values.csv", index=False)
    audit.numeric_summary(df, exclude=[ID_COL, TARGET]).to_csv(
        OUT / f"{name}_numeric_summary.csv", index=False)
    audit.target_distribution(df, TARGET).to_csv(
        OUT / f"{name}_target_distribution.csv", index=False)

    empty = df[df.isna().any(axis=1)]
    empty.to_csv(OUT / f"{name}_rows_with_missing.csv")

    # Churn rate by each feature value (numeric features with many values are binned).
    rates = []
    features = [c for c in df.columns if c not in (ID_COL, TARGET)]
    for f in features:
        bins = 10 if df[f].nunique() > 30 else None
        t = audit.churn_rate_by_value(df, f, TARGET, bins=bins)
        t.insert(0, "feature", f)
        t = t.rename(columns={f: "value"})
        t["value"] = t["value"].astype(str)
        rates.append(t)
    pd.concat(rates).to_csv(OUT / f"{name}_churn_rate_by_value.csv", index=False)

    pure = {f: round(audit.pure_value_share(df, f, TARGET), 4) for f in features
            if df[f].nunique() <= 100}

    # Leakage checks.
    numeric = [f for f in features if pd.api.types.is_numeric_dtype(df[f])]
    pd.concat([audit.range_by_target(df, f, TARGET) for f in numeric]).to_csv(
        OUT / f"{name}_range_by_target.csv", index=False)
    audit.target_rate_by_id_order(df.dropna(), ID_COL, TARGET).to_csv(
        OUT / f"{name}_target_rate_by_id_order.csv", index=False)

    # The five conditions below come from {name}_range_by_target.csv for the
    # training file: no training non-churner falls in any of them.
    rule = ((df["Age"] > 50) | (df["Support Calls"] > 5) | (df["Payment Delay"] > 20)
            | (df["Contract Length"] == "Monthly") | (df["Total Spend"] < 500))
    valid = df[TARGET].notna()
    rule, y = rule[valid], df.loc[valid, TARGET]
    rule_check = {
        "rows_flagged": int(rule.sum()),
        "target_rate_flagged": round(float(y[rule].mean()), 4),
        "target_rate_not_flagged": round(float(y[~rule].mean()), 4),
        "accuracy_if_flagged_means_churn": round(float((rule.astype(int) == y).mean()), 4),
    }

    return {
        **audit.overview(df),
        "fully_empty_rows": audit.fully_empty_rows(df),
        "rows_with_any_missing": int(df.isna().any(axis=1).sum()),
        **audit.duplicate_summary(df, ID_COL),
        "share_of_rows_where_feature_value_has_pure_target": pure,
        "total_spend_non_integer_share_by_target":
            audit.non_integer_share_by_target(df, "Total Spend", TARGET),
        "simple_rule_check": rule_check,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)

    summary = {"train": audit_one("train", train), "test": audit_one("test", test)}

    audit.compare_schemas(train, test).to_csv(OUT / "compare_schema.csv", index=False)
    audit.compare_categories(train, test).to_csv(OUT / "compare_categories.csv", index=False)
    audit.compare_numeric(train, test, exclude=[ID_COL, TARGET]).to_csv(
        OUT / "compare_numeric.csv", index=False)
    summary["train_vs_test"] = {
        **audit.id_overlap(train, test, ID_COL),
        "test_rows_matching_a_train_row_ignoring_id": audit.exact_row_overlap(train, test, ID_COL),
        "shared_id_agreement": audit.shared_id_agreement(
            train, test, ID_COL, ["Age", "Gender", "Tenure", "Contract Length", TARGET]),
        "train_missing_id_numbers_between_min_and_max": int(
            train[ID_COL].max() - train[ID_COL].min() + 1 - train[ID_COL].nunique()),
    }

    (OUT / "audit_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nTables written to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
