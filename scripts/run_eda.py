"""Phase 2 exploratory data analysis: charts and summary tables.

Usage (from the project root):
    .venv/Scripts/python.exe scripts/run_eda.py

Each file is explored on its own, then the two are compared. Charts go to
reports/eda/figures/ and tables to reports/eda/tables/. The script recomputes
the few statistics its charts need, so it does not depend on
run_statistical_analysis.py having been run first.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churn import eda  # noqa: E402
from churn import statistical_analysis as sa  # noqa: E402
from churn.data import (CATEGORICAL_FEATURES, DATASET_LABELS, ID_COL,  # noqa: E402
                        NUMERIC_FEATURES, TARGET, load_dataset)

FIG = ROOT / "reports" / "eda" / "figures"
TAB = ROOT / "reports" / "eda" / "tables"


def save_table(df: pd.DataFrame, name: str) -> None:
    df.to_csv(TAB / f"{name}.csv", index=False, float_format="%.6g")


def explore_one(name: str, df: pd.DataFrame) -> None:
    """Charts and tables for one dataset on its own."""
    title = DATASET_LABELS[name]
    eda.save_figure(eda.plot_numeric_histograms(df, NUMERIC_FEATURES, TARGET, title),
                    FIG / f"{name}_numeric_histograms.png")
    eda.save_figure(eda.plot_numeric_boxplots(df, NUMERIC_FEATURES, TARGET, title, "box"),
                    FIG / f"{name}_numeric_boxplots.png")
    eda.save_figure(eda.plot_numeric_boxplots(df, NUMERIC_FEATURES, TARGET, title, "violin"),
                    FIG / f"{name}_numeric_violins.png")
    eda.save_figure(eda.plot_categorical(df, CATEGORICAL_FEATURES, TARGET, title),
                    FIG / f"{name}_categorical.png")

    corr = eda.spearman_matrix(df, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET)
    eda.save_figure(eda.plot_correlation_heatmap(corr, title),
                    FIG / f"{name}_correlation_heatmap.png")
    save_table(corr.reset_index(names="feature"), f"{name}_spearman_correlation")

    encoded = eda.encode_for_correlation(df, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET)
    save_table(eda.vif_table(encoded, NUMERIC_FEATURES + CATEGORICAL_FEATURES), f"{name}_vif")
    save_table(eda.summary_by_target(df, NUMERIC_FEATURES, TARGET), f"{name}_summary_by_churn")
    save_table(eda.iqr_outlier_counts(df, NUMERIC_FEATURES), f"{name}_iqr_outliers")
    for f in CATEGORICAL_FEATURES:
        t = sa.rate_table(df, f, TARGET)
        t.insert(0, "feature", f)
        t = t.rename(columns={f: "value"})
        save_table(t, f"{name}_churn_rate_{f.lower().replace(' ', '_')}")


def compare(data: dict[str, pd.DataFrame]) -> None:
    """Charts that put the two datasets side by side."""
    train, test = data["train"], data["test"]
    eda.save_figure(eda.plot_target_distribution(data, TARGET), FIG / "target_distribution.png")
    eda.save_figure(eda.plot_churn_rate_by_value(data, NUMERIC_FEATURES, TARGET),
                    FIG / "churn_rate_by_value_train_vs_test.png")
    eda.save_figure(eda.plot_distribution_comparison(data, NUMERIC_FEATURES,
                                                     CATEGORICAL_FEATURES),
                    FIG / "distribution_comparison_train_vs_test.png")
    tests = {n: sa.feature_target_tests(d, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET)
             for n, d in data.items()}
    eda.save_figure(eda.plot_effect_sizes(tests), FIG / "effect_sizes_train_vs_test.png")
    eda.save_figure(eda.plot_id_patterns(data, ID_COL, TARGET, "Total Spend"),
                    FIG / "customerid_order_patterns.png")
    prec = sa.precision_investigation(train, "Total Spend", ID_COL, TARGET)
    eda.save_figure(eda.plot_decimal_by_block(prec["within_block_tests"]),
                    FIG / "train_total_spend_decimals_by_id_block.png")
    rules = sa.find_pure_cutoffs(train, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET)
    eda.save_figure(eda.plot_rule_comparison(
        sa.describe_segments(train, sa.training_rule_masks(train, rules), TARGET),
        sa.describe_segments(test, sa.training_rule_masks(test, rules), TARGET)),
        FIG / "training_rules_in_both_files.png")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    eda.set_style()
    data = {"train": load_dataset("train"), "test": load_dataset("test")}
    for name, df in data.items():
        explore_one(name, df)
    compare(data)
    print(f"{len(list(FIG.glob('*.png')))} figures in {FIG.relative_to(ROOT)}")
    print(f"{len(list(TAB.glob('*.csv')))} tables in {TAB.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
