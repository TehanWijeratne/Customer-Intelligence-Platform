"""Headline numbers for the Executive Overview, each read from its saved source.

No Streamlit import here. Nothing in this module is typed in by hand: every value is read
from a registered output through `artefacts.py`, and each `Fact` carries
- the file it came from (`source`, shown under the number on the page),
- where in that file (`locator`: a JSON key path or a table row and column),
- its evidence label (O / S / M / H), copied from the Stage 5 evidence register
  (`reports/explainability/stage5_comparative_report.md`, section 13).

Where two saved files hold the same number (for example the threshold in `metrics.json`
and in the comparison summary), both are read and must agree. If they don't, a
`FactError` is raised and the page shows "not available" instead of either number.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.core import artefacts, evidence, paths


class FactError(artefacts.ArtefactError):
    """A headline number can't be shown: its source is missing, broken or contradicted."""


@dataclass(frozen=True)
class Fact:
    id: str
    value: object
    evidence: str            # O, S, M or H (Stage 5 evidence register)
    source: str              # "reports/..." path, shown as the source line
    locator: str             # where in the file: JSON key path or "row ... / column ..."
    exp: str | None = None
    note: str = ""

    def __post_init__(self):
        evidence.label(self.evidence)   # raises on an unknown label


# --------------------------------------------------------------------------- helpers

def _file(exp: str) -> str:
    if exp not in paths.EXPERIMENTS:
        raise ValueError(f"Unknown experiment {exp!r}; use 'a' or 'b'.")
    return paths.EXPERIMENTS[exp]["file"]


def _key(exp: str) -> str:
    return paths.EXPERIMENTS[exp]["key"]


def _dig(loaded: artefacts.Loaded, *keys):
    """Follow a key path in a loaded JSON object; a missing key is a FactError."""
    node = loaded.data
    for k in keys:
        if not isinstance(node, dict) or k not in node:
            raise FactError(f"`{loaded.source}` has no value at "
                            f"{' > '.join(map(str, keys))}.")
        node = node[k]
    return node


def _number(value, where: str) -> float:
    """A finite int or float (NumPy numbers from pandas included); bools are refused."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)) \
            or not math.isfinite(value):
        raise FactError(f"{where} should be a finite number, found {value!r}.")
    return value.item() if isinstance(value, np.generic) else value


def _row(loaded: artefacts.Loaded, **match) -> pd.Series:
    """Exactly one table row matching every column=value pair."""
    df = loaded.data
    mask = pd.Series(True, index=df.index)
    for col, val in match.items():
        mask &= df[col].astype(str) == str(val)
    rows = df[mask]
    where = ", ".join(f"{c} = {v}" for c, v in match.items())
    if len(rows) != 1:
        raise FactError(f"`{loaded.source}` should have exactly one row with {where}; "
                        f"found {len(rows)}.")
    return rows.iloc[0]


def _agree(a, b, what: str, src_a: str, src_b: str, tol: float = 0.0) -> None:
    same = abs(a - b) <= tol if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
        else a == b
    if not same:
        raise FactError(f"The saved sources disagree on {what}: {a!r} in `{src_a}` but "
                        f"{b!r} in `{src_b}`. Nothing is shown until this is checked.")


def _load(artefact_id: str, exp: str | None = None) -> artefacts.Loaded:
    try:
        return artefacts.load(artefact_id, exp)
    except artefacts.ArtefactError as err:
        raise FactError(str(err), err.artefact, err.exp) from err


# --------------------------------------------------------------------------- datasets

def rows(exp: str) -> Fact:
    """Rows in the file after removing the one empty row."""
    s = _load("stats.summary")
    value = int(_number(_dig(s, "rows_after_cleaning", _file(exp)), s.source))
    cfg = _load("models.config", exp)
    _agree(value, int(_dig(cfg, "rows", "file")), "the number of rows", s.source, cfg.source)
    return Fact(f"rows_{exp}", value, "O", s.source, f"rows_after_cleaning > {_file(exp)}", exp)


def churn_rate(exp: str) -> Fact:
    """Churn rate with its 95% confidence interval: {'rate', 'ci_low', 'ci_high'}."""
    s = _load("stats.summary")
    node = _dig(s, "churn_prevalence", _file(exp))
    value = {k: float(_number(node.get(k), f"{s.source} churn_prevalence > {k}"))
             for k in ("rate", "ci_low", "ci_high")}
    if not value["ci_low"] <= value["rate"] <= value["ci_high"]:
        raise FactError(f"`{s.source}`: the churn rate lies outside its own interval.")
    return Fact(f"churn_rate_{exp}", value, "S", s.source,
                f"churn_prevalence > {_file(exp)} > rate, ci_low, ci_high", exp,
                "95% confidence interval")


def features(exp: str) -> Fact:
    """The model's input features (a list of 10 names) and the excluded identifier."""
    cfg = _load("models.config", exp)
    names = _dig(cfg, "features")
    excluded = _dig(cfg, "excluded_columns")
    if not isinstance(names, list) or not names:
        raise FactError(f"`{cfg.source}` > features should be a non-empty list.")
    if any(artefacts.identifier_columns(names)):
        raise FactError(f"`{cfg.source}` lists an identifier among the model features.")
    return Fact(f"features_{exp}", {"features": list(names), "excluded": sorted(excluded)},
                "O", cfg.source, "features; excluded_columns", exp)


# --------------------------------------------------------------------------- models

_FINAL_ROW = "final: {model}"
_FINAL_AT_THRESHOLD_ROW = "final @ {threshold:g}"


def final_model(exp: str) -> Fact:
    m = _load("models.metrics", exp)
    value = _dig(m, "final_model")
    cs = _load("models.comparison_summary")
    _agree(value, _dig(cs, "final_models", _key(exp)), "the final model", m.source, cs.source)
    return Fact(f"final_model_{exp}", value, "O", m.source, "final_model", exp)


def threshold(exp: str) -> Fact:
    """The decision threshold chosen in Phase 3 (maximum F1 on out-of-fold predictions)."""
    m = _load("models.metrics", exp)
    value = float(_number(_dig(m, "threshold"), f"{m.source} threshold"))
    if not 0.0 < value < 1.0:
        raise FactError(f"`{m.source}` > threshold should lie between 0 and 1, found {value}.")
    cs = _load("models.comparison_summary")
    _agree(value, float(_dig(cs, "thresholds", _key(exp))), "the threshold", m.source,
           cs.source)
    _agree(value, float(_dig(m, "holdout_at_threshold", "threshold")), "the threshold",
           m.source + " > threshold", m.source + " > holdout_at_threshold > threshold")
    return Fact(f"threshold_{exp}", value, "O", m.source, "threshold", exp,
                "Chosen in Phase 3 to maximise F1 on out-of-fold predictions; not set "
                "from business costs.")


def _headline_row(exp: str, at: str) -> tuple[artefacts.Loaded, pd.Series, str]:
    h = _load("models.headline")
    model = final_model(exp).value
    label = (_FINAL_ROW.format(model=model) if at == "0.5"
             else _FINAL_AT_THRESHOLD_ROW.format(threshold=threshold(exp).value))
    return h, _row(h, experiment=_key(exp), model=label), label


def holdout_rows(exp: str) -> Fact:
    h, row, label = _headline_row(exp, "0.5")
    value = int(_number(row["holdout_rows"], f"{h.source} holdout_rows"))
    m = _load("models.metrics", exp)
    _agree(value, int(_dig(m, "holdout_at_0.5", "n")), "the holdout size", h.source, m.source)
    return Fact(f"holdout_rows_{exp}", value, "O", h.source,
                f"row experiment = {_key(exp)}, model = {label} / column holdout_rows", exp)


def holdout_errors(exp: str, at: str = "0.5") -> Fact:
    """Wrong holdout predictions of the final model (false positives + false negatives).

    at = "0.5" (the default cut-off) or "threshold" (the experiment's own threshold).
    """
    if at not in ("0.5", "threshold"):
        raise ValueError("at must be '0.5' or 'threshold'")
    h, row, label = _headline_row(exp, at)
    fp = int(_number(row["holdout_fp"], f"{h.source} holdout_fp"))
    fn = int(_number(row["holdout_fn"], f"{h.source} holdout_fn"))
    m = _load("models.metrics", exp)
    key = "holdout_at_0.5" if at == "0.5" else "holdout_at_threshold"
    _agree(fp + fn, int(_dig(m, key, "fp")) + int(_dig(m, key, "fn")),
           "the number of holdout errors", h.source, m.source)
    return Fact(f"holdout_errors_{exp}_at_{at}", {"errors": fp + fn, "fp": fp, "fn": fn},
                "O", h.source,
                f"row experiment = {_key(exp)}, model = {label} / columns holdout_fp + "
                "holdout_fn", exp)


def holdout_pr_auc(exp: str) -> Fact:
    h, row, label = _headline_row(exp, "0.5")
    value = float(_number(row["holdout_average_precision"], f"{h.source} PR-AUC"))
    return Fact(f"holdout_pr_auc_{exp}", value, "O", h.source,
                f"row experiment = {_key(exp)}, model = {label} / column "
                "holdout_average_precision", exp)


# --------------------------------------------------------------------------- findings

def rules_label_agreement(exp: str) -> Fact:
    """Share of the file's labels that the nine training-file rules reproduce."""
    s = _load("stats.summary")
    node = _dig(s, "rules", "all_nine_rules", _file(exp))
    value = {"agreement": float(_number(node.get("label_agreement"), s.source)),
             "majority_share": float(_number(node.get("majority_share"), s.source))}
    return Fact(f"rules_label_agreement_{exp}", value, "O", s.source,
                f"rules > all_nine_rules > {_file(exp)} > label_agreement, majority_share",
                exp, "Exploratory rules found by searching the training file; not validated "
                     "business rules.")


RANK_COMPARISONS = {
    "phase2_effect": "across files: Phase 2 |effect|, A vs B",
    "phase3_permutation": "across files: Phase 3 permutation, A vs B",
    "phase4_shap": "across files: Phase 4 mean |SHAP|, A vs B",
}


def rank_rho_across(measure: str) -> Fact:
    """Spearman rank correlation of one importance measure between A and B (descriptive)."""
    if measure not in RANK_COMPARISONS:
        raise ValueError(f"measure must be one of {sorted(RANK_COMPARISONS)}")
    t = _load("compare.rank_agreement")
    row = _row(t, comparison=RANK_COMPARISONS[measure])
    value = {"rho": float(_number(row["rho"], t.source)),
             "features": int(_number(row["features"], t.source))}
    return Fact(f"rank_rho_across_{measure}", value, "M", t.source,
                f"row comparison = {RANK_COMPARISONS[measure]} / columns rho, features", None,
                "Descriptive, over 10 features; not a formal statistical test.")


def top3_shap(exp: str) -> Fact:
    c = _load("compare.summary")
    value = _dig(c, "top3_shap", _key(exp))
    if not isinstance(value, list) or len(value) != 3:
        raise FactError(f"`{c.source}` > top3_shap > {_key(exp)} should list three features.")
    return Fact(f"top3_shap_{exp}", list(value), "M", c.source, f"top3_shap > {_key(exp)}",
                exp, "Describes the model, not customers.")


# ------------------------------------------------- step 6.3: Overview and Methodology

def raw_rows(exp: str) -> Fact:
    """Rows in the raw file, and the fully empty rows removed in cleaning (Phase 1)."""
    a = _load("audit.summary")
    node = _dig(a, _file(exp))
    value = {"rows": int(_number(node.get("rows"), f"{a.source} rows")),
             "empty_rows": int(_number(node.get("fully_empty_rows"), f"{a.source} empty")),
             "duplicate_rows": int(_number(node.get("exact_duplicate_rows"),
                                           f"{a.source} duplicates"))}
    _agree(value["rows"] - value["empty_rows"], rows(exp).value,
           "the rows left after cleaning", a.source, "reports/statistical_analysis/summary.json")
    return Fact(f"raw_rows_{exp}", value, "O", a.source,
                f"{_file(exp)} > rows, fully_empty_rows, exact_duplicate_rows", exp)


def id_order(exp: str) -> Fact:
    """How strongly CustomerID order relates to churn (rank-biserial r with 95% CI)."""
    s = _load("stats.summary")
    node = _dig(s, f"{_file(exp)}_id", "id_vs_churn")
    value = {k: float(_number(node.get(k), f"{s.source} {_file(exp)}_id > {k}"))
             for k in ("effect_size", "ci_low", "ci_high")}
    return Fact(f"id_order_{exp}", value, "S", s.source,
                f"{_file(exp)}_id > id_vs_churn > effect_size, ci_low, ci_high", exp,
                "Rank-biserial r between CustomerID and churn: the rows are sorted by label.")


def relationship(feature: str) -> Fact:
    """One feature's relationship with churn in each file (effect size and 95% CI)."""
    t = _load("stats.relationship_comparison")
    row = _row(t, feature=feature)
    value = {"measure": str(row["effect_size_name"])}
    for exp in paths.EXPERIMENTS:
        for col in ("effect_size", "ci_low", "ci_high"):
            value[f"{col}_{exp}"] = float(_number(row[f"{col}_{exp}"], f"{t.source} {col}"))
    value["reversed"] = str(row["direction_reversed"]).strip().lower() == "true"
    return Fact(f"relationship_{feature}", value, "S", t.source,
                f"row feature = {feature} / effect_size, CI and direction_reversed for a and b")


# Rows of the headline table, by the short names used here.
_HEADLINE_MODELS = {"majority": "dummy_majority", "linear": "logistic_regression"}


def holdout_error_rate(exp: str, model: str) -> Fact:
    """Holdout errors and error rate at 0.5 for 'majority', 'linear' or 'final'.

    Read from the Phase 3 headline table and checked against the Stage 5 copy, which
    stores the same counts and the rate.
    """
    if model not in ("majority", "linear", "final"):
        raise ValueError("model must be 'majority', 'linear' or 'final'")
    h = _load("models.headline")
    label = (_FINAL_ROW.format(model=final_model(exp).value) if model == "final"
             else _HEADLINE_MODELS[model])
    row = _row(h, experiment=_key(exp), model=label)
    n = int(_number(row["holdout_rows"], f"{h.source} holdout_rows"))
    errors = int(_number(row["holdout_fp"], h.source)) + int(_number(row["holdout_fn"], h.source))
    p = _load("compare.performance")
    prow = _row(p, experiment=_key(exp), model=label)
    _agree(errors, int(_number(prow["holdout_errors"], p.source)), "the holdout errors",
           h.source, p.source)
    _agree(errors / n, float(_number(prow["holdout_error_rate"], p.source)),
           "the holdout error rate", h.source, p.source, tol=5e-7)
    return Fact(f"holdout_error_rate_{exp}_{model}", {"errors": errors, "rows": n,
                                                       "rate": errors / n, "model": label},
                "O", h.source,
                f"row experiment = {_key(exp)}, model = {label} / holdout_fp + holdout_fn, "
                "holdout_rows", exp)


def label_permutation(exp: str) -> Fact:
    """Shuffled-label check: validation scores of the final model refitted on shuffled labels."""
    lc = _load("models.leakage_checks", exp)
    node = _dig(lc, "label_permutation")
    value = {k: float(_number(node.get(k), f"{lc.source} label_permutation > {k}"))
             for k in ("val_roc_auc_mean", "val_average_precision_mean", "churn_rate")}
    cs = _load("models.comparison_summary")
    _agree(value["val_roc_auc_mean"],
           float(_dig(cs, "label_permutation", _key(exp), "val_roc_auc_mean")),
           "the shuffled-label ROC-AUC", lc.source, cs.source)
    return Fact(f"label_permutation_{exp}", value, "O", lc.source,
                "label_permutation > val_roc_auc_mean, val_average_precision_mean, "
                "churn_rate", exp)


def leakage(exp: str) -> Fact:
    """The yes/no leakage checks written by Phase 3."""
    lc = _load("models.leakage_checks", exp)
    value = {"id_not_in_features": _dig(lc, "customer_id_not_in_features") is True,
             "ids_disjoint": _dig(lc, "train_holdout_ids_disjoint") is True,
             "identical_feature_rows": int(_number(
                 _dig(lc, "holdout_rows_with_identical_feature_row_in_training_portion"),
                 lc.source))}
    return Fact(f"leakage_{exp}", value, "O", lc.source,
                "customer_id_not_in_features; train_holdout_ids_disjoint; "
                "holdout_rows_with_identical_feature_row_in_training_portion", exp)


def experiment_setup(exp: str) -> Fact:
    """Split, cross-validation and tuning settings, and the size of each part."""
    cfg = _load("models.config", exp)
    st_ = _dig(cfg, "settings")
    r = _dig(cfg, "rows")
    value = {
        "seed": int(_number(st_.get("seed"), cfg.source)),
        "holdout_share": float(_number(st_.get("holdout_size"), cfg.source)),
        "folds": int(_number(st_.get("n_splits"), cfg.source)),
        "tune_top_k": int(_number(st_.get("tune_top_k"), cfg.source)),
        "tree_candidates": int(_number(st_.get("tune_n_iter"), cfg.source)),
        "linear_candidates": int(_number(st_.get("lr_tune_n_iter"), cfg.source)),
        "threshold_metric": str(st_.get("threshold_metric")),
        "calibration_bins": int(_number(st_.get("calibration_bins"), cfg.source)),
        "models": list(st_.get("models") or []),
        "training_portion": int(_number(r.get("training_portion"), cfg.source)),
        "holdout": int(_number(r.get("holdout"), cfg.source)),
    }
    if value["training_portion"] + value["holdout"] != int(_dig(cfg, "rows", "file")):
        raise FactError(f"`{cfg.source}`: the training portion and holdout don't add up to "
                        "the file's rows.")
    _agree(value["holdout"], holdout_rows(exp).value, "the holdout size", cfg.source,
           "reports/models/comparison/tables/headline_cv_and_holdout.csv")
    return Fact(f"setup_{exp}", value, "O", cfg.source,
                "settings (seed, holdout_size, n_splits, tune_*, threshold_metric, models); "
                "rows", exp)


def selection(exp: str) -> Fact:
    """The final-model choice written before the holdout was scored."""
    s = _load("models.selection", exp)
    value = {"chosen": _dig(s, "chosen_model"),
             "best_mean": _dig(s, "best_mean_model"),
             "within_1se": list(_dig(s, "candidates_within_1se")),
             "tuned_params": dict(_dig(s, "tuned_params")),
             "spend_mode": _dig(s, "spend_mode")}
    _agree(value["chosen"], final_model(exp).value, "the final model", s.source,
           f"reports/models/{paths.EXPERIMENTS[exp]['dir']}/metrics.json")
    return Fact(f"selection_{exp}", value, "O", s.source,
                "chosen_model; best_mean_model; candidates_within_1se; tuned_params; "
                "spend_mode", exp)


def shap_settings(exp: str) -> Fact:
    """Phase 4 SHAP settings and checks, from the experiment's SHAP summary."""
    s = _load("explain.shap_summary", exp)
    st_ = _dig(s, "settings")
    err = _dig(s, "max_additivity_error")
    value = {"seed": int(_number(st_.get("seed"), s.source)),
             "rows_explained": int(_number(st_.get("n_explain"), s.source)),
             "background_rows": int(_number(st_.get("n_background"), s.source)),
             "bootstrap": int(_number(st_.get("n_bootstrap"), s.source)),
             "additivity_error": str(err.get("path_dependent_onehot")),
             "additivity_tolerance": str(err.get("tolerance")),
             "repeat_identical": _dig(s, "repeat_identical") is True}
    _agree(dict(_dig(s, "model_checks", "tuned_params")), selection(exp).value["tuned_params"],
           "the tuned settings", s.source,
           f"reports/models/{paths.EXPERIMENTS[exp]['dir']}/selection.json")
    return Fact(f"shap_settings_{exp}", value, "O", s.source,
                "settings (seed, n_explain, n_background, n_bootstrap); max_additivity_error; "
                "repeat_identical", exp)


def rank_rho_within(exp: str) -> Fact:
    """Range of the three within-experiment rank correlations (Phase 2, 3 and 4 rankings)."""
    t = _load("compare.rank_agreement")
    prefix = f"within {_key(exp)}:"
    rows_ = t.data[t.data["comparison"].astype(str).str.startswith(prefix)]
    if len(rows_) != 3:
        raise FactError(f"`{t.source}` should have three rows starting '{prefix}'; "
                        f"found {len(rows_)}.")
    rhos = [float(_number(v, t.source)) for v in rows_["rho"]]
    feats = {int(_number(v, t.source)) for v in rows_["features"]}
    if len(feats) != 1:
        raise FactError(f"`{t.source}`: the '{prefix}' rows use different feature counts.")
    return Fact(f"rank_rho_within_{exp}", {"low": min(rhos), "high": max(rhos),
                                           "features": feats.pop()},
                "M", t.source, f"rows comparison = {prefix} ... / columns rho, features", exp,
                "Descriptive, over 10 features; not a formal statistical test.")


def steps_matching(exp: str) -> Fact:
    """Numeric features whose largest SHAP and PDP steps sit on the file's churn-rate step."""
    c = _load("compare.summary")
    node = _dig(c, "steps_matching_phase2", _key(exp))
    value = {k: int(_number(node.get(k), f"{c.source} steps_matching_phase2"))
             for k in ("shap", "pdp", "features")}
    return Fact(f"steps_matching_{exp}", value, "M", c.source,
                f"steps_matching_phase2 > {_key(exp)} > shap, pdp, features", exp,
                "Describes the model, not customers.")


def shap_method_disagreement(exp: str) -> Fact:
    """Features on which path-dependent and interventional SHAP disagree substantially."""
    c = _load("compare.summary")
    value = _dig(c, "method_agreement", _key(exp), "features_with_substantial_disagreement")
    if not isinstance(value, list):
        raise FactError(f"`{c.source}`: the disagreeing features should be a list.")
    s = _load("explain.shap_summary", exp)
    _agree(sorted(value), sorted(_dig(s, "method_agreement",
                                      "features_with_substantial_disagreement")),
           "the features where the SHAP methods disagree", c.source, s.source)
    return Fact(f"shap_method_disagreement_{exp}", list(value), "S", c.source,
                f"method_agreement > {_key(exp)} > features_with_substantial_disagreement", exp)


def model_check_settings() -> Fact:
    """What the app checks before using a model (from `app/model_manifest.json`).

    Only counts and settings: the internal cases themselves stay internal.
    """
    from app.core import models     # imported here: models.py imports this module
    try:
        man = models.read_manifest()
        value = {"scikit_learn": str(man["environment"]["scikit-learn"]),
                 "tolerance": float(_number(man["tolerance"]["probability"], "manifest")),
                 "checks": len(models.CHECK_NAMES),
                 "required_checks": len(models.CHECK_NAMES) - len(models.OPTIONAL_CHECKS),
                 "reference_inputs": {
                     exp: int(_number(man["models"][exp]["reference_inputs"]["count"],
                                      "manifest")) for exp in paths.EXPERIMENTS},
                 "internal_cases": {
                     exp: int(_number(man["models"][exp]["internal_cases"]["count"],
                                      "manifest")) for exp in paths.EXPERIMENTS}}
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise FactError(f"The model manifest can't be read: {err}") from err
    return Fact("model_check_settings", value, "O", "app/model_manifest.json",
                "environment > scikit-learn; tolerance > probability; "
                "models > * > reference_inputs > count; models > * > internal_cases > count")


# --------------------------------------------------------------------------- overview set

PER_EXPERIMENT = (rows, churn_rate, features, final_model, threshold, holdout_rows,
                  holdout_pr_auc, rules_label_agreement, top3_shap)


def overview() -> tuple[list[Fact], list[FactError]]:
    """Every headline number for the Executive Overview, plus any that failed.

    A failing fact never stops the others: the page shows what it can and a "not
    available" note for the rest.
    """
    calls = [(f, (exp,)) for exp in paths.EXPERIMENTS for f in PER_EXPERIMENT]
    calls += [(holdout_errors, (exp, at)) for exp in paths.EXPERIMENTS
              for at in ("0.5", "threshold")]
    calls += [(rank_rho_across, (m,)) for m in RANK_COMPARISONS]
    ok, failed = [], []
    for fn, args in calls:
        try:
            ok.append(fn(*args))
        except FactError as err:
            failed.append(err)
    return ok, failed
