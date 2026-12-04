"""Phase 2 statistical analysis.

Usage (from the project root):
    .venv/Scripts/python.exe scripts/run_statistical_analysis.py

Analyses the training file (Experiment A) and testing file (Experiment B)
separately, then compares them. Writes tables to reports/statistical_analysis/
and a summary JSON. Reads the raw files only; never writes to data/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churn import statistical_analysis as sa  # noqa: E402
from churn.data import (CATEGORICAL_FEATURES, ID_COL, NUMERIC_FEATURES,  # noqa: E402
                        TARGET, load_dataset)

OUT = ROOT / "reports" / "statistical_analysis"
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
STEP_FEATURES = [f for f in NUMERIC_FEATURES if f != "Total Spend"]  # integer features


def save(df: pd.DataFrame, name: str) -> None:
    df.to_csv(OUT / f"{name}.csv", index=False, float_format="%.6g")


def prevalence(data: dict[str, pd.DataFrame]) -> dict:
    """Churn rate in each file with Wilson CIs, and the difference."""
    out = {}
    for name, df in data.items():
        k, n = int(df[TARGET].sum()), len(df)
        low, high = sa.wilson_ci(k, n)
        out[name] = {"n": n, "churners": k, "rate": k / n, "ci_low": low, "ci_high": high}
    out["difference_test_minus_train"] = sa.proportion_difference(
        out["test"]["churners"], out["test"]["n"], out["train"]["churners"], out["train"]["n"])
    return out


def per_dataset(name: str, df: pd.DataFrame, summary: dict) -> pd.DataFrame:
    """Feature tests, ID investigation, precision investigation, step changes."""
    tests = sa.feature_target_tests(df, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET)
    save(tests, f"{name}_feature_vs_churn_tests")

    idr = sa.id_investigation(df, ID_COL, TARGET, NUMERIC_FEATURES)
    save(idr["bands"], f"{name}_id_band_churn_rates")
    save(idr["longest_runs"], f"{name}_id_longest_label_runs")
    save(idr["run_vs_rest"], f"{name}_id_longest_run_vs_rest")
    save(idr["within_class_id_feature_correlation"], f"{name}_id_feature_correlation_within_class")
    summary[f"{name}_id"] = {"id_vs_churn": idr["id_vs_target"], "runs_test": idr["runs"],
                             "max_abs_within_class_spearman": float(
                                 idr["within_class_id_feature_correlation"]
                                 ["spearman_with_id"].abs().max())}

    prec = sa.precision_investigation(df, "Total Spend", ID_COL, TARGET)
    save(prec["overall_by_target"], f"{name}_spend_decimals_by_churn")
    save(prec["places_by_target"].reset_index(), f"{name}_spend_decimal_places_by_churn")
    save(prec["by_id_band_and_target"], f"{name}_spend_decimals_by_id_band_and_churn")
    if "within_block_tests" in prec:
        save(prec["within_block_tests"], f"{name}_spend_decimals_within_id_block_tests")
        summary[f"{name}_spend_precision"] = {
            "decimals_vs_churn": prec["decimals_vs_target"],
            "first_id_with_decimals": prec["first_id_with_decimals"]}
    else:
        summary[f"{name}_spend_precision"] = {"note": "no non-integer values in this file"}

    steps = pd.concat([sa.largest_steps(df, f, TARGET) for f in STEP_FEATURES])
    save(steps, f"{name}_largest_churn_rate_steps")
    return tests


def rules_section(train: pd.DataFrame, test: pd.DataFrame, summary: dict) -> None:
    """Find pure cut-offs in the training file, describe them in both files,
    then look at what is left in the training file once they are removed."""
    rules = sa.find_pure_cutoffs(train, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET)
    save(rules, "rules_found_in_train")
    save(sa.find_pure_cutoffs(test, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET),
         "rules_found_in_test")
    ev_train = sa.evaluate_rules(train, rules, TARGET)
    ev_test = sa.evaluate_rules(test, rules, TARGET)
    save(ev_train, "rules_evaluated_in_train")
    save(ev_test, "rules_evaluated_in_test")

    flagged = sa.union_mask(train, rules)
    residual = train[~flagged]
    res_tests = sa.feature_target_tests(residual, NUMERIC_FEATURES,
                                        [c for c in CATEGORICAL_FEATURES
                                         if residual[c].nunique() > 1], TARGET)
    save(res_tests, "train_residual_feature_vs_churn_tests")
    save(sa.find_pure_cutoffs(residual, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET),
         "train_residual_pure_cutoffs")
    res_rates = pd.concat([
        sa.rate_table(residual, f, TARGET).rename(columns={f: "value"}).assign(feature=f)
        for f in ["Support Calls", "Gender", "Last Interaction"]])
    save(res_rates, "train_residual_churn_rates")

    # Stage 2: pairs of features. The scan is data-driven; the four
    # combination rules in sa.training_rule_masks are my written-out
    # description of the pure cells it found.
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    bins = {"Total Spend": 50}
    save(sa.pairwise_pure_cells(residual, features, TARGET, bin_widths=bins),
         "train_residual_pairwise_pure_cells")
    save(sa.pairwise_pure_cells(test, features, TARGET, min_cell=50, bin_widths=bins),
         "test_pairwise_pure_cells")

    def all_rules(df: pd.DataFrame) -> dict[str, pd.Series]:
        return sa.training_rule_masks(df, rules)

    seg_train = sa.describe_segments(train, all_rules(train), TARGET)
    seg_test = sa.describe_segments(test, all_rules(test), TARGET)
    save(seg_train, "all_rules_described_in_train")
    save(seg_test, "all_rules_described_in_test")

    remaining = train[~pd.DataFrame(all_rules(train)).any(axis=1)]
    save(sa.pairwise_pure_cells(remaining, features, TARGET, bin_widths=bins),
         "train_remaining_pairwise_pure_cells")
    save(sa.rate_table(remaining, remaining["Tenure"] <= 5, TARGET)
         .rename(columns={"Tenure": "tenure_le_5"}), "train_remaining_churn_by_tenure_le_5")

    union_tr = ev_train.set_index("rule").loc["ANY rule (union)"]
    union_te = ev_test.set_index("rule").loc["ANY rule (union)"]
    all_tr = seg_train.set_index("rule").loc["ANY rule (union)"]
    all_te = seg_test.set_index("rule").loc["ANY rule (union)"]
    summary["rules"] = {
        "rules_found_in_train": rules.astype(str).to_dict("records"),
        "five_single_feature_rules": {"train": union_tr.to_dict(), "test": union_te.to_dict()},
        "residual_rows": int(len(residual)),
        "residual_churn_rate": float(residual[TARGET].mean()),
        "all_nine_rules": {"train": all_tr.to_dict(), "test": all_te.to_dict()},
        "remaining_rows_after_nine_rules": int(len(remaining)),
        "remaining_churn_rate": float(remaining[TARGET].mean()),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = {"train": load_dataset("train"), "test": load_dataset("test")}
    train, test = data["train"], data["test"]
    summary: dict = {"rows_after_cleaning": {k: len(v) for k, v in data.items()},
                     "churn_prevalence": prevalence(data)}

    tests = {name: per_dataset(name, df, summary) for name, df in data.items()}
    save(sa.relationship_comparison(tests["train"], tests["test"]),
         "relationship_comparison_train_vs_test")

    rc = sa.rounding_check(train, "Total Spend", TARGET, threshold=500)
    summary["train_total_spend_rounding_check"] = rc

    rules_section(train, test, summary)

    save(sa.shift_tests(train, test, NUMERIC_FEATURES, CATEGORICAL_FEATURES),
         "distribution_shift_train_vs_test")
    level_cmp = pd.concat([sa.level_rate_comparison(train, test, f, TARGET)
                           for f in CATEGORICAL_FEATURES + STEP_FEATURES])
    level_cmp["value"] = level_cmp["value"].astype(str)
    save(level_cmp, "churn_rate_by_value_train_vs_test")

    # Checks on the approximate CI methods. The rank-biserial check runs on the
    # test file only: it is the smaller file, so its intervals are the widest
    # and most sensitive to the approximation, and bootstrapping Mann-Whitney
    # on 440k rows 1,400 times would add several minutes.
    checks = sa.ci_method_checks(test, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET)
    save(checks["rank_biserial"], "ci_check_test_rank_biserial_hm_vs_bootstrap")
    save(checks["cramers_v_seeds"], "ci_check_test_cramers_v_seed_spread")
    train_seeds = sa.ci_method_checks(train, [], CATEGORICAL_FEATURES, TARGET)
    save(train_seeds["cramers_v_seeds"], "ci_check_train_cramers_v_seed_spread")
    summary["ci_checks"] = {
        "test_rank_biserial_max_bound_difference":
            float(checks["rank_biserial"]["max_bound_difference"].max()),
        "test_rank_biserial_width_ratio_range": [
            float(checks["rank_biserial"]["width_ratio_hm_to_boot"].min()),
            float(checks["rank_biserial"]["width_ratio_hm_to_boot"].max())],
        "cramers_v_max_bound_spread_across_seeds": float(max(
            checks["cramers_v_seeds"]["max_bound_spread"].max(),
            train_seeds["cramers_v_seeds"]["max_bound_spread"].max())),
    }

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))
    print(f"\nTables written to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
