"""Where the app's files are, and a registry of every saved output it reads.

No Streamlit import here, so this can be tested with plain pytest.

Each registry entry names one saved output from Phases 1-4. The app only reads files
that are listed here, and `artefacts.py` checks each one against its entry (file type,
required columns or keys) before anything is shown.

What is deliberately *not* registered (decision D4):
- the row-level sample tables (`*_sample.csv`: 2,000 or 20,000 holdout rows each);
- `audit/*_rows_with_missing.csv`, which has a `CustomerID` column;
- the raw Kaggle files in `data/`.
`DENIED_PATTERNS` below makes sure they can't be read even by mistake.

The 25 saved Stage 3 cases (`local_cases.csv`, `local_contributions.csv`) are registered
but attached to no page (`pages=()`): they are internal reference values for the model
check in `models.py`, and their feature values and probabilities are not displayed
(step 6.2 instruction).
"""

from __future__ import annotations

import fnmatch
import os
from dataclasses import dataclass
from pathlib import Path

# The repository root. CIP_ROOT lets tests point the app at a temporary copy.
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"


def project_root() -> Path:
    return Path(os.environ.get("CIP_ROOT", REPO_ROOT)).resolve()


def reports_dir() -> Path:
    return project_root() / "reports"


# The public repository, for "full report" references on the Methodology page.
REPO_URL = "https://github.com/TehanWijeratne/Customer-Intelligence-Platform"

# The two experiments (Option C). They are never pooled.
EXPERIMENTS = {
    "a": {"key": "A", "dir": "experiment_a", "file": "train",
          "label": "Experiment A", "source": "training file"},
    "b": {"key": "B", "dir": "experiment_b", "file": "test",
          "label": "Experiment B", "source": "testing file"},
}

# Files the app must never read, whatever the registry says (decision D4).
DENIED_PATTERNS = (
    "*_sample.csv",               # row-level SHAP / interaction / crossing samples
    "*rows_with_missing*",        # audit table that carries CustomerID
    "data/*",                     # raw and processed data
)

# Script that creates each output folder, shown when a file is missing.
PRODUCERS = {
    "audit": "scripts/run_audit.py",
    "eda": "scripts/run_eda.py",
    "statistical_analysis": "scripts/run_statistical_analysis.py",
    "models": "scripts/run_experiment_{key}.py",
    "models/comparison": "scripts/run_model_comparison.py",
    "explainability": "scripts/run_explainability.py",
    "explainability/comparison": "scripts/run_explainability_comparison.py",
}


@dataclass(frozen=True)
class Artefact:
    """One saved output the app reads.

    path: relative to reports/. `{exp}` becomes experiment_a / experiment_b and
          `{file}` becomes train / test.
    kind: "csv", "json" or "png".
    required: columns (CSV) or top-level keys (JSON) that must be present.
    per_experiment: True if there is one file per experiment.
    pages: which app pages use it.
    """

    id: str
    path: str
    kind: str
    required: tuple[str, ...] = ()
    per_experiment: bool = False
    pages: tuple[str, ...] = ()
    description: str = ""

    def relpath(self, exp: str | None = None) -> str:
        if self.per_experiment:
            if exp not in EXPERIMENTS:
                raise ValueError(f"{self.id} needs an experiment ('a' or 'b'), got {exp!r}")
            e = EXPERIMENTS[exp]
            return self.path.format(exp=e["dir"], file=e["file"])
        if exp is not None:
            raise ValueError(f"{self.id} is a single file; no experiment is needed")
        return self.path

    def resolve(self, exp: str | None = None) -> Path:
        return reports_dir() / self.relpath(exp)

    def display_path(self, exp: str | None = None) -> str:
        """Path as shown on the page under a chart ("reports/...")."""
        return "reports/" + self.relpath(exp)

    def experiments(self) -> tuple[str | None, ...]:
        return tuple(EXPERIMENTS) if self.per_experiment else (None,)

    def producer(self, exp: str | None = None) -> str:
        """The script that writes this output (shown when it is missing)."""
        best = ""
        for folder in PRODUCERS:
            if self.path.startswith(folder + "/") and len(folder) > len(best):
                best = folder
        script = PRODUCERS.get(best, "the Phase 1-4 scripts in scripts/")
        if "{key}" in script:
            key = EXPERIMENTS[exp]["key"].lower() if exp in EXPERIMENTS else "a"
            script = script.format(key=key)
        return script


def is_denied(relpath: str) -> bool:
    rel = relpath.replace("\\", "/")
    return any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(Path(rel).name, pat)
               for pat in DENIED_PATTERNS)


# Page IDs (match app/views modules).
OVERVIEW, DATA, PERFORMANCE, EXPLAIN, COMPARE, LAB, METHOD = (
    "overview", "data_intelligence", "model_performance", "explainability",
    "comparison", "prediction_lab", "methodology")

_ART = Artefact

# The ten model features as they appear in saved figure names ("Usage Frequency" ->
# "usage_frequency"). Two PDP/ICE figures exist only in A: in B, Last Interaction and
# Subscription Type fell below the Stage 4 inclusion rule (mean |SHAP| >= 0.01).
FEATURES = ("Age", "Tenure", "Usage Frequency", "Support Calls", "Payment Delay",
            "Total Spend", "Last Interaction", "Gender", "Subscription Type", "Contract Length")


def feature_slug(feature: str) -> str:
    return feature.lower().replace(" ", "_")


_FEATURE_SLUGS = tuple(feature_slug(f) for f in FEATURES)
_PDP_A_ONLY = ("last_interaction", "subscription_type")
_REGISTRY: tuple[Artefact, ...] = (
    # ---------- Phase 1: audit ----------
    _ART("audit.summary", "audit/audit_summary.json", "json",
         ("train", "test", "train_vs_test"), pages=(DATA, METHOD),
         description="Audit summary for both files"),
    _ART("audit.column_profile", "audit/{file}_column_profile.csv", "csv",
         ("column", "dtype", "missing", "missing_pct", "n_unique"), True, (DATA,)),
    _ART("audit.numeric_summary", "audit/{file}_numeric_summary.csv", "csv",
         ("column", "count", "mean", "std", "min", "median", "max"), True, (DATA, LAB)),
    _ART("audit.categorical_values", "audit/{file}_categorical_values.csv", "csv",
         ("column", "value", "count"), True, (DATA, LAB)),
    _ART("audit.churn_rate_by_value", "audit/{file}_churn_rate_by_value.csv", "csv",
         ("feature", "value", "n", "target_rate"), True, (DATA,)),
    _ART("audit.target_distribution", "audit/{file}_target_distribution.csv", "csv",
         ("Churn", "count", "pct"), True, (DATA,)),
    _ART("audit.target_rate_by_id_order", "audit/{file}_target_rate_by_id_order.csv", "csv",
         ("id_range", "n", "target_rate"), True, (DATA,)),

    # ---------- Phase 2: EDA and statistics ----------
    _ART("eda.churn_rate_gender", "eda/tables/{file}_churn_rate_gender.csv", "csv",
         ("feature", "value", "n", "rate", "ci_low", "ci_high"), True, (DATA,)),
    _ART("eda.churn_rate_subscription_type", "eda/tables/{file}_churn_rate_subscription_type.csv",
         "csv", ("feature", "value", "n", "rate", "ci_low", "ci_high"), True, (DATA,)),
    _ART("eda.churn_rate_contract_length", "eda/tables/{file}_churn_rate_contract_length.csv",
         "csv", ("feature", "value", "n", "rate", "ci_low", "ci_high"), True, (DATA,)),
    _ART("eda.spearman", "eda/tables/{file}_spearman_correlation.csv", "csv",
         ("feature", "Churn"), True, (DATA, COMPARE)),
    _ART("eda.vif", "eda/tables/{file}_vif.csv", "csv", ("feature", "vif"), True, (DATA,)),
    _ART("eda.fig.target_distribution", "eda/figures/target_distribution.png", "png",
         pages=(DATA,)),
    _ART("eda.fig.customerid_order", "eda/figures/customerid_order_patterns.png", "png",
         pages=(DATA,)),
    _ART("eda.fig.spend_decimals", "eda/figures/train_total_spend_decimals_by_id_block.png",
         "png", pages=(DATA,)),
    _ART("eda.fig.rules_both_files", "eda/figures/training_rules_in_both_files.png", "png",
         pages=(DATA, COMPARE)),
    # Added in step 6.4 (Data Intelligence). All are aggregates; none has a row per customer.
    _ART("eda.summary_by_churn", "eda/tables/{file}_summary_by_churn.csv", "csv",
         ("feature", "median_churn_0", "median_churn_1", "min_churn_0", "max_churn_0",
          "min_churn_1", "max_churn_1"), True, (DATA,),
         description="Numeric features summarised separately for stayed and churned"),
    _ART("eda.iqr_outliers", "eda/tables/{file}_iqr_outliers.csv", "csv",
         ("feature", "lower_fence", "upper_fence", "outliers"), True, (DATA,)),
    _ART("eda.fig.numeric_violins", "eda/figures/{file}_numeric_violins.png", "png",
         per_experiment=True, pages=(DATA,),
         description="Saved violin plots by churn class (needs row-level data to redraw)"),
    _ART("stats.id_band_rates", "statistical_analysis/{file}_id_band_churn_rates.csv", "csv",
         ("id_band", "n", "rate", "ci_low", "ci_high"), True, (DATA,),
         description="Churn rate in ten equal bands of CustomerID order; the band edges "
                     "are not displayed"),
    _ART("stats.rules_described", "statistical_analysis/all_rules_described_in_{file}.csv",
         "csv", ("rule", "rows_flagged", "coverage", "churn_rate_flagged", "ci_low", "ci_high",
                 "churn_rate_not_flagged", "label_agreement", "majority_share"),
         True, (DATA, COMPARE),
         description="The nine exploratory training-file rules, described in each file"),
    _ART("stats.spend_decimals_by_churn",
         "statistical_analysis/train_spend_decimals_by_churn.csv", "csv",
         ("Churn", "n", "positives", "rate", "ci_low", "ci_high"), pages=(DATA, COMPARE),
         description="Training file only: share of Total Spend values with decimals, by class"),
    _ART("stats.spend_decimals_within_block",
         "statistical_analysis/train_spend_decimals_within_id_block_tests.csv", "csv",
         ("id_block", "n", "churn_rate", "decimal_share_churn_0", "decimal_share_churn_1",
          "cramers_v", "ci_low", "ci_high", "p_value"), pages=(DATA, COMPARE),
         description="Training file only: decimals vs churn inside each ID block"),
    _ART("stats.churn_rate_by_value_both",
         "statistical_analysis/churn_rate_by_value_train_vs_test.csv", "csv",
         ("feature", "value", "rate_a", "rate_b"), pages=(DATA, COMPARE),
         description="Churn rate at every value; the page shows one file's column at a time"),
    _ART("stats.summary", "statistical_analysis/summary.json", "json",
         ("rows_after_cleaning", "churn_prevalence", "rules"),
         pages=(OVERVIEW, DATA, METHOD, COMPARE)),
    _ART("stats.feature_tests", "statistical_analysis/{file}_feature_vs_churn_tests.csv", "csv",
         ("feature", "test", "p_value", "effect_size_name", "effect_size", "ci_low", "ci_high",
          "magnitude"), True, (DATA,)),
    _ART("stats.largest_steps", "statistical_analysis/{file}_largest_churn_rate_steps.csv", "csv",
         ("feature", "from_value", "to_value", "rate_before", "rate_after", "jump", "ci_low",
          "ci_high"), True, (DATA,)),
    _ART("stats.rules_evaluated", "statistical_analysis/rules_evaluated_in_{file}.csv", "csv",
         ("rule", "rows_flagged", "coverage", "churn_rate_flagged", "ci_low", "ci_high"),
         True, (DATA,)),
    _ART("stats.distribution_shift", "statistical_analysis/distribution_shift_train_vs_test.csv",
         "csv", ("feature", "effect_size_name", "effect_size", "magnitude", "ci_low", "ci_high"),
         pages=(DATA, COMPARE)),
    _ART("stats.relationship_comparison",
         "statistical_analysis/relationship_comparison_train_vs_test.csv", "csv",
         ("feature", "effect_size_name", "effect_size_a", "ci_low_a", "ci_high_a",
          "effect_size_b", "ci_low_b", "ci_high_b", "direction_reversed"),
         pages=(OVERVIEW, DATA, COMPARE, METHOD)),

    # ---------- Phase 3: models ----------
    _ART("models.config", "models/{exp}/config.json", "json",
         ("experiment", "rows", "features", "excluded_columns", "versions"), True,
         (OVERVIEW, PERFORMANCE, LAB, METHOD, COMPARE)),
    _ART("models.metrics", "models/{exp}/metrics.json", "json",
         ("final_model", "threshold", "holdout_at_0.5", "holdout_at_threshold", "holdout_ece",
          "oof_ece"), True, (OVERVIEW, PERFORMANCE, LAB, METHOD, COMPARE)),
    _ART("models.selection", "models/{exp}/selection.json", "json",
         ("rule", "chosen_model", "candidates_within_1se", "tuned_params"), True,
         (PERFORMANCE, METHOD, COMPARE)),
    _ART("models.leakage_checks", "models/{exp}/leakage_checks.json", "json",
         ("customer_id_not_in_features", "train_holdout_ids_disjoint", "label_permutation"),
         True, (OVERVIEW, PERFORMANCE, METHOD)),
    _ART("models.cv_summary", "models/{exp}/tables/cv_summary.csv", "csv",
         ("model", "val_average_precision_mean", "val_average_precision_sd"), True,
         (PERFORMANCE,)),
    _ART("models.holdout_metrics", "models/{exp}/tables/holdout_metrics.csv", "csv",
         ("model", "threshold", "n", "average_precision", "roc_auc", "f1", "precision",
          "recall", "brier", "tn", "fp", "fn", "tp"), True, (PERFORMANCE, COMPARE)),
    _ART("models.cv_vs_holdout", "models/{exp}/tables/cv_vs_holdout.csv", "csv",
         ("model", "metric", "cv_val_mean", "holdout"), True, (PERFORMANCE,)),
    _ART("models.calibration_holdout",
         "models/{exp}/tables/calibration_holdout_random_forest_tuned.csv", "csv",
         ("bin", "n", "mean_predicted", "observed_rate"), True, (PERFORMANCE,)),
    _ART("models.calibration_oof", "models/{exp}/tables/calibration_oof_random_forest_tuned.csv",
         "csv", ("bin", "n", "mean_predicted", "observed_rate"), True, (PERFORMANCE,)),
    _ART("models.threshold_curve", "models/{exp}/tables/threshold_curve_oof.csv", "csv",
         ("threshold", "precision", "recall", "f1"), True, (PERFORMANCE,)),
    # Step 6.5: logistic regression calibration (for comparison with the final model),
    # out-of-fold metrics (the threshold was chosen on these) and the train-validation gaps.
    _ART("models.calibration_holdout_lr",
         "models/{exp}/tables/calibration_holdout_logistic_regression.csv", "csv",
         ("bin", "n", "mean_predicted", "observed_rate"), True, (PERFORMANCE,)),
    _ART("models.calibration_oof_lr",
         "models/{exp}/tables/calibration_oof_logistic_regression.csv", "csv",
         ("bin", "n", "mean_predicted", "observed_rate"), True, (PERFORMANCE,)),
    _ART("models.oof_metrics", "models/{exp}/tables/oof_metrics.csv", "csv",
         ("model", "threshold", "n", "precision", "recall", "f1", "tn", "fp", "fn", "tp"),
         True, (PERFORMANCE,)),
    _ART("models.fig.roc_pr", "models/{exp}/figures/holdout_roc_pr.png", "png",
         per_experiment=True, pages=(PERFORMANCE,),
         description="ROC and precision-recall curves (saved figure, decision D5)"),
    _ART("models.headline", "models/comparison/tables/headline_cv_and_holdout.csv", "csv",
         ("experiment", "model", "holdout_rows", "churn_rate", "cv_average_precision",
          "holdout_average_precision"), pages=(OVERVIEW, PERFORMANCE, METHOD, COMPARE)),
    _ART("models.train_val_gaps", "models/comparison/tables/cv_train_validation_gaps.csv",
         "csv", ("experiment", "model", "train_pr_auc", "val_pr_auc", "gap_pr_auc", "train_f1",
                 "val_f1", "gap_f1"), pages=(PERFORMANCE,)),
    _ART("models.comparison_summary", "models/comparison/comparison_summary.json", "json",
         ("final_models", "thresholds"), pages=(OVERVIEW, PERFORMANCE, COMPARE, METHOD)),

    # ---------- Phase 4: explainability, per experiment ----------
    _ART("explain.shap_summary", "explainability/{exp}/shap_summary.json", "json",
         ("experiment", "model_checks", "max_additivity_error"), True, (EXPLAIN, METHOD, COMPARE)),
    _ART("explain.global_importance", "explainability/{exp}/tables/shap_global_importance.csv",
         "csv", ("feature", "mean_abs_shap", "ci_low", "ci_high", "rank", "rank_ci_low",
                 "rank_ci_high"), True, (EXPLAIN, COMPARE)),
    _ART("explain.shap_vs_permutation", "explainability/{exp}/tables/shap_vs_permutation.csv",
         "csv", ("feature", "shap_rank", "permutation_rank"), True, (EXPLAIN, COMPARE)),
    _ART("explain.shap_by_value", "explainability/{exp}/tables/shap_by_value.csv", "csv",
         ("feature", "value", "rows", "mean_shap"), True, (EXPLAIN, COMPARE)),
    _ART("explain.shap_steps", "explainability/{exp}/tables/shap_steps.csv", "csv",
         ("feature", "step_from", "step_to", "shap_step"), True, (EXPLAIN, COMPARE)),
    _ART("explain.pdp_values", "explainability/{exp}/tables/pdp_values.csv", "csv",
         ("feature", "group", "rows", "value", "mean_predicted_probability"),
         True, (EXPLAIN, COMPARE),
         description="PDP average and subgroup curves (aggregates, no rows)"),
    _ART("explain.pdp_ice_summary", "explainability/{exp}/tables/pdp_ice_summary.csv", "csv",
         ("feature", "pdp_range", "pdp_jump", "row_change_sd"), True, (EXPLAIN, COMPARE)),
    _ART("explain.local_cases", "explainability/{exp}/tables/local_cases.csv", "csv",
         ("case", "category", "actual", "predicted_probability", "base_value", "sum_of_shap"),
         True, (),
         description="The 25 saved Stage 3 cases: internal reference values for the model "
                     "check (models.py). Not displayed."),
    _ART("explain.local_contributions", "explainability/{exp}/tables/local_contributions.csv",
         "csv", ("case", "feature", "value", "shap", "base_value"), True, (),
         description="Saved SHAP values of the 25 cases: internal, not displayed."),
    _ART("explain.interaction_pairs", "explainability/{exp}/tables/interaction_pairs.csv", "csv",
         ("pair", "mean_abs_interaction", "ci_low", "ci_high", "rank", "strength"), True,
         (EXPLAIN, COMPARE)),
    _ART("explain.interaction_by_feature", "explainability/{exp}/tables/interaction_by_feature.csv",
         "csv", ("feature", "interaction_share", "strongest_partner"), True, (EXPLAIN, COMPARE)),
    _ART("explain.method_agreement", "explainability/{exp}/tables/shap_method_agreement.csv",
         "csv", ("feature", "rank_path_dependent", "rank_interventional", "row_correlation",
                 "substantial_disagreement"), True, (EXPLAIN, COMPARE)),
    _ART("explain.crossing_summary", "explainability/{exp}/tables/threshold_crossing_summary.csv",
         "csv", ("feature", "outcome_at_threshold", "rows", "share_can_cross"),
         True, (EXPLAIN, COMPARE)),
    _ART("explain.fig.beeswarm", "explainability/{exp}/figures/shap_beeswarm.png", "png",
         per_experiment=True, pages=(EXPLAIN,)),
    _ART("explain.fig.pdp_ice_heterogeneity",
         "explainability/{exp}/figures/pdp_ice_heterogeneity.png", "png",
         per_experiment=True, pages=(EXPLAIN,)),
    _ART("explain.fig.interaction_heatmap", "explainability/{exp}/figures/interaction_heatmap.png",
         "png", per_experiment=True, pages=(EXPLAIN,)),
    _ART("explain.fig.method_agreement", "explainability/{exp}/figures/shap_method_agreement.png",
         "png", per_experiment=True, pages=(EXPLAIN,)),
    _ART("explain.fig.crossing_summary",
         "explainability/{exp}/figures/threshold_crossing_summary.png", "png",
         per_experiment=True, pages=(EXPLAIN,)),

    # ---------- Phase 4, added for the Model Explainability page (step 6.6) ----------
    _ART("explain.category_levels", "explainability/{exp}/tables/shap_category_levels.csv",
         "csv", ("feature", "level", "rows", "mean_shap", "share_positive"), True, (EXPLAIN,),
         description="Mean SHAP per category level, one-hot columns grouped (aggregates)"),
    _ART("explain.colour_choice", "explainability/{exp}/tables/shap_colour_choice.csv", "csv",
         ("feature", "colour_feature", "within_value_spread_explained", "choice"), True,
         (EXPLAIN,), description="How the dependence-plot colour feature was picked"),
    _ART("explain.local_summary", "explainability/{exp}/local_summary.json", "json",
         ("threshold", "sample_rows", "case_counts", "max_additivity_error_cases",
          "total_spend_near_500", "dependence_colour_rule"), True, (EXPLAIN, COMPARE),
         description="Stage 3 settings and aggregate counts (no case values are shown)"),
    _ART("explain.interaction_summary", "explainability/{exp}/interaction_summary.json", "json",
         ("rows", "method", "base_value", "checks", "criteria", "strength_counts",
          "top_pairs"), True, (EXPLAIN, COMPARE)),
    _ART("explain.sign_pattern", "explainability/{exp}/tables/interaction_sign_pattern.csv",
         "csv", ("pair", "both_push_up_rows", "both_push_down_rows", "push_opposite_ways_rows",
                 "pattern"), True, (EXPLAIN,)),
    _ART("explain.pdp_summary", "explainability/{exp}/pdp_summary.json", "json",
         ("rows", "threshold", "features", "ice_at_own_value_max_gap", "criteria",
          "pdp_conceals_variation"), True, (EXPLAIN, COMPARE)),
    _ART("explain.pdp_features", "explainability/{exp}/tables/pdp_features.csv", "csv",
         ("feature", "stage2_mean_abs_shap", "included", "reason"), True, (EXPLAIN, COMPARE)),
    _ART("explain.crossing_checks", "explainability/{exp}/crossing_summary.json", "json",
         ("threshold", "sample_rows", "own_prediction_reproduced_max_gap",
          "sample_no_single_feature_crosses"), True, (EXPLAIN, COMPARE)),
    _ART("explain.crossing_no_single",
         "explainability/{exp}/tables/threshold_crossing_no_single_feature.csv", "csv",
         ("outcome_at_threshold", "rows", "rows_no_single_feature_crosses"),
         True, (EXPLAIN, COMPARE)),
    # Experiment A only: the Phase 2 pair rules were found in the training file (Option C).
    _ART("explain.suspected_pairs",
         "explainability/experiment_a/tables/interaction_suspected_pairs.csv", "csv",
         ("pair", "phase2_rule", "rank_of_45", "strength", "rule_cell_rows",
          "rule_cell_mean_interaction", "rule_cell_ci_low", "rule_cell_ci_high"),
         pages=(EXPLAIN,)),
    _ART("explain.posthoc_age_support_calls",
         "explainability/experiment_a/tables/interaction_age_support_calls_posthoc.csv", "csv",
         ("support_calls_band", "age_below_10x_support_calls", "rows", "mean_pair_interaction",
          "ci_low", "ci_high", "post_hoc"), pages=(EXPLAIN,)),
    _ART("explain.fig.dependence_age_by_support_calls",
         "explainability/experiment_a/figures/dependence_age_by_support_calls.png", "png",
         pages=(EXPLAIN,)),
    *(_ART(f"explain.fig.dependence.{_slug}",
           f"explainability/{{exp}}/figures/dependence_{_slug}.png", "png",
           per_experiment=True, pages=(EXPLAIN,)) for _slug in _FEATURE_SLUGS),
    *(_ART(f"explain.fig.pdp_ice.{_slug}",
           f"explainability/{{exp}}/figures/pdp_ice_{_slug}.png", "png",
           per_experiment=True, pages=(EXPLAIN,)) for _slug in _FEATURE_SLUGS
      if _slug not in _PDP_A_ONLY),
    *(_ART(f"explain.fig.pdp_ice.{_slug}",
           f"explainability/experiment_a/figures/pdp_ice_{_slug}.png", "png",
           pages=(EXPLAIN,)) for _slug in _PDP_A_ONLY),

    # ---------- Phase 4 Stage 5: A vs B comparison ----------
    _ART("compare.summary", "explainability/comparison/comparison_summary.json", "json",
         ("rows", "churn_rate", "rank_agreement", "top3_shap"),
         pages=(OVERVIEW, COMPARE, EXPLAIN, METHOD)),
    _ART("compare.dataset", "explainability/comparison/tables/dataset_a_vs_b.csv", "csv",
         ("feature", "shift_measure", "shift_size", "effect_size_a", "effect_size_b",
          "direction_reversed"), pages=(COMPARE,)),
    _ART("compare.performance", "explainability/comparison/tables/performance_a_vs_b.csv", "csv",
         ("experiment", "model", "holdout_rows", "holdout_average_precision", "holdout_fp",
          "holdout_fn", "holdout_errors"), pages=(OVERVIEW, COMPARE)),
    _ART("compare.importance", "explainability/comparison/tables/importance_a_vs_b.csv", "csv",
         ("experiment", "feature", "phase2_rank", "phase3_rf_permutation_rank",
          "phase4_shap_rank"), pages=(COMPARE, EXPLAIN)),
    _ART("compare.rank_agreement", "explainability/comparison/tables/rank_agreement.csv", "csv",
         ("comparison", "rho", "features"), pages=(OVERVIEW, COMPARE, EXPLAIN, METHOD)),
    _ART("compare.steps", "explainability/comparison/tables/steps_a_vs_b.csv", "csv",
         ("experiment", "feature", "shap_step_matches_phase2", "pdp_step_matches_phase2"),
         pages=(COMPARE, EXPLAIN)),
    _ART("compare.pdp_ice", "explainability/comparison/tables/pdp_ice_a_vs_b.csv", "csv",
         ("experiment", "feature", "pdp_jump", "pdp_conceals_variation"), pages=(COMPARE, EXPLAIN)),
    _ART("compare.method_agreement",
         "explainability/comparison/tables/shap_method_agreement_a_vs_b.csv", "csv",
         ("experiment", "feature", "row_correlation", "substantial_disagreement"),
         pages=(COMPARE,)),
    _ART("compare.interaction_by_feature",
         "explainability/comparison/tables/interaction_by_feature_a_vs_b.csv", "csv",
         ("experiment", "feature", "interaction_share", "strongest_partner"), pages=(COMPARE,)),
    _ART("compare.threshold_overview",
         "explainability/comparison/tables/threshold_overview_a_vs_b.csv", "csv",
         ("experiment", "threshold", "holdout_rows"), pages=(COMPARE, EXPLAIN)),
    _ART("compare.crossing_by_feature",
         "explainability/comparison/tables/threshold_crossing_by_feature_a_vs_b.csv", "csv",
         ("experiment", "feature", "outcome_at_threshold", "rows", "share_can_cross"),
         pages=(COMPARE,)),
    _ART("compare.interactions", "explainability/comparison/tables/interactions_a_vs_b.csv",
         "csv", ("experiment", "pairs_clear", "pairs_weak", "pairs_negligible", "top_pair",
                 "top_pair_mean_abs"), pages=(EXPLAIN, COMPARE)),
    _ART("compare.fig.importance", "explainability/comparison/figures/importance_a_vs_b.png",
         "png", pages=(COMPARE,)),
    _ART("compare.fig.rank_consistency",
         "explainability/comparison/figures/rank_consistency_within_each_experiment.png", "png",
         pages=(COMPARE,)),
)

# Registered but shown on no page: internal reference values for the model check.
INTERNAL = ("explain.local_cases", "explain.local_contributions")

REGISTRY: dict[str, Artefact] = {a.id: a for a in _REGISTRY}
if len(REGISTRY) != len(_REGISTRY):  # pragma: no cover - guards against copy-paste slips
    raise RuntimeError("Duplicate artefact IDs in the registry")


def get(artefact_id: str) -> Artefact:
    try:
        return REGISTRY[artefact_id]
    except KeyError:
        raise KeyError(f"'{artefact_id}' is not a registered artefact") from None


def for_page(page: str) -> list[Artefact]:
    return [a for a in REGISTRY.values() if page in a.pages]
