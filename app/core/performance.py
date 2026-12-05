"""Tables for the Model Performance page, read from the saved Phase 3 outputs.

No Streamlit import here. Each function reads registered outputs through `artefacts.py`,
reshapes them for display and returns a `Table` (data plus the files it came from) or a
dict with a "sources" entry. Nothing is recomputed for display; the arithmetic below is
only used to cross-check saved values against each other:

- the final model's holdout rows equal `metrics.json` (both thresholds);
- every confusion matrix adds up to its row count, and precision, recall, specificity
  and accuracy recomputed from its four counts equal the saved values;
- the chosen threshold is the one the saved out-of-fold curve gives under the rule in
  `docs/03_model_development.md` (highest F1, ties to the value closest to 0.5);
- each calibration table's rows add up to its row count, and the expected calibration
  error recomputed from its bins equals the saved ECE;
- the CV means in the comparison tables equal `cv_summary.csv`.

A disagreement raises `facts.FactError`, so the page shows "not available" for that
block instead of a number that might be wrong.

Rows, IDs and the hash of the holdout IDs in `leakage_checks.json` are never returned.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from app.core import artefacts, facts, paths

BASELINES = ("dummy_majority", "logistic_regression", "decision_tree", "random_forest",
             "hist_gradient_boosting", "xgboost")
TUNED = ("logistic_regression_tuned", "hist_gradient_boosting_tuned", "random_forest_tuned")
CV_MODELS = BASELINES + TUNED
HOLDOUT_MODELS = ("dummy_majority", "logistic_regression", "random_forest_tuned")

# Metric code in the saved tables -> name on the page. PR-AUC is "average_precision".
METRICS = {"average_precision": "PR-AUC", "roc_auc": "ROC-AUC", "f1": "F1",
           "precision": "Precision", "recall": "Recall",
           "balanced_accuracy": "Balanced accuracy", "accuracy": "Accuracy",
           "brier_score": "Brier score"}

# Recomputed values are compared with values saved to 6 decimals.
TOL = 5e-6


@dataclass(frozen=True)
class Table:
    data: pd.DataFrame
    sources: tuple[str, ...]


def _load(artefact_id: str, exp: str | None = None) -> artefacts.Loaded:
    try:
        return artefacts.load(artefact_id, exp)
    except facts.FactError:
        raise
    except artefacts.ArtefactError as err:
        raise facts.FactError(str(err), err.artefact, err.exp) from err


def _letter(exp: str) -> str:
    return exp.upper()


# --------------------------------------------------------------------------- overview

def setup(exp: str) -> dict:
    """Final model, its settings, the selection rule and the split, cross-checked."""
    sel = facts.selection(exp)            # checks selection.json against metrics.json
    fm = facts.final_model(exp)
    thr = facts.threshold(exp)
    ex = facts.experiment_setup(exp)
    feats = facts.features(exp)
    s = _load("models.selection", exp)
    cs = _load("models.comparison_summary")
    facts._agree(cs.data["final_models"][_letter(exp)], fm.value, "the final model",
                 cs.source, fm.source)
    facts._agree(float(cs.data["thresholds"][_letter(exp)]), float(thr.value),
                 "the threshold", cs.source, thr.source)
    facts._agree(ex.value["training_portion"] + ex.value["holdout"], facts.rows(exp).value,
                 "the rows split into training portion and holdout", ex.source,
                 "reports/statistical_analysis/summary.json")
    return {
        "final_model": fm.value, "threshold": float(thr.value),
        "tuned_params": dict(sel.value["tuned_params"]),
        "spend_mode": sel.value["spend_mode"],
        "rule": str(s.data["rule"]), "best_mean_model": str(s.data["best_mean_model"]),
        "best_mean_pr_auc": float(s.data["best_mean_pr_auc"]),
        "one_se": float(s.data["one_se"]), "cutoff": float(s.data["cutoff"]),
        "within_1se": list(s.data["candidates_within_1se"]),
        "chosen_cv_pr_auc": float(s.data["chosen_cv_pr_auc"]),
        "features": list(feats.value["features"]), "excluded": list(feats.value["excluded"]),
        **{k: ex.value[k] for k in ("seed", "holdout_share", "folds", "tune_top_k",
                                    "tree_candidates", "linear_candidates", "models",
                                    "training_portion", "holdout")},
        "sources": tuple(dict.fromkeys((fm.source, s.source, ex.source, cs.source))),
    }


# --------------------------------------------------------------------------- model comparison

def cv_summary(exp: str) -> Table:
    """Mean validation score (and fold SD) and mean training score for every model."""
    t = _load("models.cv_summary", exp)
    df = t.data.set_index("model")
    missing = [m for m in CV_MODELS if m not in df.index]
    if missing:
        raise facts.FactError(f"`{t.source}` has no row for {', '.join(missing)}.")
    df = df.loc[list(CV_MODELS)].reset_index()
    m = _load("models.metrics", exp)
    final = m.data["final_model"]
    for key in ("val_average_precision_mean", "val_f1_mean", "val_brier_score_mean"):
        facts._agree(float(df.loc[df["model"] == final, key].iloc[0]),
                     float(m.data["cv"][key]), f"the final model's {key}", t.source,
                     m.source, tol=TOL)
    s = _load("models.selection", exp)
    facts._agree(float(df.loc[df["model"] == final, "val_average_precision_mean"].iloc[0]),
                 float(s.data["chosen_cv_pr_auc"]), "the chosen model's CV PR-AUC",
                 t.source, s.source, tol=TOL)
    return Table(df, (t.source, m.source))


def train_val_gaps(exp: str) -> Table:
    """Training minus validation PR-AUC and F1 for every model (Phase 3 comparison table),
    checked against this experiment's cv_summary."""
    t = _load("models.train_val_gaps")
    df = t.data[t.data["experiment"] == _letter(exp)].set_index("model")
    if set(df.index) != set(CV_MODELS):
        raise facts.FactError(f"`{t.source}` should list the nine models for Experiment "
                              f"{_letter(exp)}.")
    cv = cv_summary(exp).data.set_index("model")
    for model in CV_MODELS:
        facts._agree(float(df.loc[model, "val_pr_auc"]),
                     float(cv.loc[model, "val_average_precision_mean"]),
                     f"{model}'s validation PR-AUC", t.source, "cv_summary.csv", tol=TOL)
        facts._agree(float(df.loc[model, "train_f1"]), float(cv.loc[model, "train_f1_mean"]),
                     f"{model}'s training F1", t.source, "cv_summary.csv", tol=TOL)
    df = df.loc[list(CV_MODELS)].reset_index().drop(columns="experiment")
    return Table(df, (t.source + f" (Experiment {_letter(exp)} rows only)",))


# --------------------------------------------------------------------------- holdout

def _check_confusion(row: pd.Series, where: str) -> None:
    tn, fp, fn, tp = (int(row[k]) for k in ("tn", "fp", "fn", "tp"))
    n = int(row["n"])
    if tn + fp + fn + tp != n:
        raise facts.FactError(f"`{where}`: the confusion matrix for {row['model']} adds up "
                              f"to {tn + fp + fn + tp:,}, not {n:,} rows.")
    checks = {"accuracy": (tp + tn) / n,
              "recall": tp / (tp + fn) if tp + fn else 0.0,
              "precision": tp / (tp + fp) if tp + fp else 0.0,
              "specificity": tn / (tn + fp) if tn + fp else 0.0}
    for key, value in checks.items():
        if key in row and abs(float(row[key]) - value) > TOL:
            raise facts.FactError(f"`{where}`: {row['model']}'s saved {key} "
                                  f"({float(row[key]):.6f}) doesn't match its confusion "
                                  f"matrix ({value:.6f}).")


def _scored(artefact_id: str, exp: str, n_expected: int) -> Table:
    t = _load(artefact_id, exp)
    m = _load("models.metrics", exp)
    thr = float(m.data["threshold"])
    final = m.data["final_model"]
    df = t.data.copy()
    df["model"] = df["model"].astype(str)
    at_thr = f"{final}@{thr:g}"
    expected = list(HOLDOUT_MODELS) + [at_thr]
    if list(df["model"]) != expected:
        raise facts.FactError(f"`{t.source}` should list {', '.join(expected)}; found "
                              f"{', '.join(df['model'])}.")
    facts._agree(float(df.loc[df["model"] == at_thr, "threshold"].iloc[0]), thr,
                 "the tuned threshold", t.source, m.source, tol=1e-9)
    for _, row in df.iterrows():
        _check_confusion(row, t.source)
        facts._agree(int(row["n"]), n_expected, f"the rows scored for {row['model']}",
                     t.source, "config.json")
    df["at_threshold"] = df["model"] == at_thr
    return Table(df.reset_index(drop=True), (t.source,))


def holdout(exp: str) -> Table:
    """Holdout scores of the dummy, logistic regression and final model (at 0.5 and at
    the tuned threshold), checked against metrics.json and their confusion matrices."""
    ex = facts.experiment_setup(exp).value
    t = _scored("models.holdout_metrics", exp, ex["holdout"])
    m = _load("models.metrics", exp)
    final = m.data["final_model"]
    df = t.data
    for key, node in ((final, "holdout_at_0.5"), (None, "holdout_at_threshold")):
        row = df[df["model"] == final].iloc[0] if key else df[df["at_threshold"]].iloc[0]
        for metric in ("accuracy", "balanced_accuracy", "precision", "recall", "f1",
                       "roc_auc", "average_precision", "brier", "tn", "fp", "fn", "tp"):
            facts._agree(float(row[metric]), float(m.data[node][metric]),
                         f"the final model's holdout {metric} ({node})", t.sources[0], m.source,
                         tol=TOL)
    return Table(df, t.sources + (m.source,))


def oof(exp: str) -> Table:
    """The same models scored out-of-fold on the training portion (threshold chosen here)."""
    ex = facts.experiment_setup(exp).value
    return _scored("models.oof_metrics", exp, ex["training_portion"])


# --------------------------------------------------------------------------- threshold

def threshold_curve(exp: str) -> dict:
    """Out-of-fold precision, recall and F1 of the final model at each threshold, and a
    check that the saved threshold follows the selection rule."""
    t = _load("models.threshold_curve", exp)
    m = _load("models.metrics", exp)
    df = t.data.sort_values("threshold").reset_index(drop=True)
    thr = float(m.data["threshold"])
    best = df[df["f1"] == df["f1"].max()]
    rule_pick = float(best.loc[(best["threshold"] - 0.5).abs().idxmin(), "threshold"])
    facts._agree(round(rule_pick, 6), round(thr, 6),
                 "the threshold given by the highest out-of-fold F1", t.source, m.source)
    return {"data": df, "threshold": thr, "ties": [float(x) for x in best["threshold"]],
            "metric": str(facts.experiment_setup(exp).value["threshold_metric"]),
            "sources": (t.source, m.source)}


# --------------------------------------------------------------------------- calibration

CALIBRATION = {("random_forest_tuned", "holdout"): "models.calibration_holdout",
               ("random_forest_tuned", "oof"): "models.calibration_oof",
               ("logistic_regression", "holdout"): "models.calibration_holdout_lr",
               ("logistic_regression", "oof"): "models.calibration_oof_lr"}


def calibration(exp: str, model: str, part: str) -> dict:
    """Reliability bins for one model on the holdout or out-of-fold, with the saved ECE
    and Brier score, checked against each other."""
    t = _load(CALIBRATION[(model, part)], exp)
    m = _load("models.metrics", exp)
    ex = facts.experiment_setup(exp).value
    df = t.data.sort_values("bin").reset_index(drop=True)
    n_expected = ex["holdout"] if part == "holdout" else ex["training_portion"]
    facts._agree(int(df["n"].sum()), n_expected, f"the rows in the {part} calibration bins",
                 t.source, "config.json")
    ece = float(m.data[f"{part}_ece"][model])
    recomputed = float((df["n"] * (df["mean_predicted"] - df["observed_rate"]).abs()).sum()
                       / df["n"].sum())
    facts._agree(round(recomputed, 5), round(ece, 5), f"{model}'s {part} ECE", t.source,
                 m.source, tol=2e-5)
    scored = (holdout(exp) if part == "holdout" else oof(exp)).data
    brier = float(scored.loc[scored["model"] == model, "brier"].iloc[0])
    return {"data": df, "ece": ece, "brier": brier,
            "middle_share": float(df.loc[(df["lower"] >= 0.1) & (df["upper"] <= 0.9), "n"]
                                  .sum() / df["n"].sum()),
            "sources": (t.source, m.source)}


# --------------------------------------------------------------------------- generalisation

def cv_vs_holdout(exp: str) -> Table:
    """Mean CV validation score against the holdout score, checked against both tables."""
    t = _load("models.cv_vs_holdout", exp)
    df = t.data.copy()
    hold = holdout(exp).data.set_index("model")
    cv = cv_summary(exp).data.set_index("model")
    for _, r in df.iterrows():
        key = "brier" if r["metric"] == "brier_score" else r["metric"]
        facts._agree(float(r["holdout"]), float(hold.loc[r["model"], key]),
                     f"{r['model']}'s holdout {r['metric']}", t.source, "holdout_metrics.csv",
                     tol=TOL)
        facts._agree(float(r["cv_val_mean"]), float(cv.loc[r["model"], f"val_{r['metric']}_mean"]),
                     f"{r['model']}'s CV {r['metric']}", t.source, "cv_summary.csv", tol=TOL)
    return Table(df.reset_index(drop=True), (t.source,))


def checks(exp: str) -> dict:
    """Leakage checks and the shuffled-label refit (no IDs or ID hash)."""
    lk = facts.leakage(exp)
    lp = facts.label_permutation(exp)
    raw = _load("models.leakage_checks", exp).data
    return {**lk.value, "rows_accounted_for": bool(raw.get("rows_accounted_for")),
            "churn_rate_gap": float(raw.get("churn_rate_gap_train_vs_holdout")),
            "permutation": {**lp.value,
                            "train_roc_auc_mean": float(raw["label_permutation"]
                                                        ["train_roc_auc_mean"])},
            "sources": (lk.source,)}


def headline() -> Table:
    """Phase 3's side-by-side table of CV and holdout scores, one row per experiment and
    model (each experiment on its own holdout). Checked against each experiment's files."""
    t = _load("models.headline")
    df = t.data.copy()
    for exp in paths.EXPERIMENTS:
        part = df[df["experiment"] == _letter(exp)]
        hold = holdout(exp).data
        if len(part) != len(hold):
            raise facts.FactError(f"`{t.source}` should have {len(hold)} rows for "
                                  f"Experiment {_letter(exp)}.")
        for (_, h), (_, r) in zip(hold.iterrows(), part.iterrows()):
            facts._agree(float(r["holdout_average_precision"]), float(h["average_precision"]),
                         f"Experiment {_letter(exp)}'s holdout PR-AUC", t.source,
                         "holdout_metrics.csv", tol=TOL)
            facts._agree(int(r["holdout_fp"]), int(h["fp"]), "a holdout false-positive count",
                         t.source, "holdout_metrics.csv")
    return Table(df, (t.source,))
