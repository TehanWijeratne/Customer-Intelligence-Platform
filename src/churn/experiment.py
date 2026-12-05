"""One complete modelling experiment on one file.

Experiment A runs on the training CSV, Experiment B on the testing CSV. They
are separate studies (Option C): each file is split into its own training
portion and holdout, and nothing from one experiment is used in the other.
In particular, the testing CSV is *not* a test set for Experiment A.

Order of work inside `run_experiment` (each step only uses what the earlier
steps were allowed to see):

1. Shuffled, stratified split -> training portion (80%) and holdout (20%).
   The holdout is set aside and not touched until step 7.
2. Total Spend sensitivity (training portion, cross-validation only).
3. Baseline comparison of all models with default settings (CV).
4. Randomized hyperparameter search for the strongest candidates (CV).
5. Final model chosen by a fixed rule, and the choice is written to disk.
6. Decision threshold and calibration from out-of-fold predictions.
7. Holdout evaluation, once, of the chosen model and the two baselines.
8. Feature importance (coefficients, built-in, permutation on the holdout).
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import spearmanr

from churn import model_evaluation as me
from churn import model_training as mt
from churn import preprocessing as pp
from churn.data import ID_COL, PROJECT_ROOT, RAW_FILES, load_dataset
from churn.eda import save_figure, set_style
from churn.statistical_analysis import rate_table

log = logging.getLogger(__name__)

# Simplest first. Used to break near-ties in the selection rule.
COMPLEXITY_ORDER = ["dummy_majority", "logistic_regression", "decision_tree",
                    "random_forest", "hist_gradient_boosting", "xgboost"]
FILE_WORDS = {"train": "training", "test": "testing"}
SENSITIVITY_MODELS = ["logistic_regression", "decision_tree", "hist_gradient_boosting", "xgboost"]


@dataclass
class ExperimentConfig:
    key: str                       # "a" or "b"
    dataset: str                   # "train" or "test" (which raw CSV)
    seed: int = 42
    holdout_size: float = 0.2
    n_splits: int = 5
    tune_top_k: int = 2            # tree models tuned, plus logistic regression
    tune_n_iter: int = 15
    lr_tune_n_iter: int = 10
    threshold_metric: str = "f1"
    calibration_bins: int = 10
    perm_repeats: int = 5
    perm_max_rows: int = 20_000
    spend_threshold: float = 500.0
    models: list[str] = field(default_factory=lambda: list(COMPLEXITY_ORDER))

    @property
    def name(self) -> str:
        return f"experiment_{self.key}"

    @property
    def out_dir(self) -> Path:
        return PROJECT_ROOT / "reports" / "models" / self.name

    @property
    def model_dir(self) -> Path:
        return PROJECT_ROOT / "models" / self.name


# --------------------------------------------------------------- helpers ---

def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6f", lineterminator="\n")


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if np.isnan(v) else round(v, 6)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


def _write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_to_jsonable(obj), indent=2) + "\n", encoding="utf-8")


def _hash_ids(ids: pd.Series) -> str:
    """Fingerprint of a set of IDs, so a rerun can prove it used the same split."""
    joined = ",".join(map(str, np.sort(ids.to_numpy())))
    return hashlib.md5(joined.encode()).hexdigest()


def _shared_feature_rows(X_a: pd.DataFrame, X_b: pd.DataFrame) -> int:
    """Rows of X_b whose ten feature values all appear as one row of X_a.
    Exact copies across the split would make the holdout look easier."""
    keys_a = set(pd.util.hash_pandas_object(X_a, index=False))
    return int(pd.util.hash_pandas_object(X_b, index=False).isin(keys_a).sum())


def label_permutation_check(pipe, X: pd.DataFrame, y: pd.Series, cv, seed: int,
                            n_jobs: int = 1) -> dict:
    """Leakage check: refit the same pipeline on shuffled labels. With no
    leak, validation ROC-AUC should fall to about 0.5 and PR-AUC to about
    the churn rate. A high score here would mean the pipeline is finding
    the answer somewhere other than the feature-label relationship."""
    y_perm = pd.Series(np.random.default_rng(seed).permutation(y.to_numpy()), index=y.index)
    folds = mt.cross_validate_pipeline(pipe, X, y_perm, cv, n_jobs=n_jobs)
    return {"val_roc_auc_mean": folds["val_roc_auc"].mean(),
            "val_average_precision_mean": folds["val_average_precision"].mean(),
            "train_roc_auc_mean": folds["train_roc_auc"].mean(),
            "churn_rate": float(y.mean())}


def _space_to_text(space: dict) -> dict:
    """Readable description of a search space for config.json."""
    out = {}
    for k, v in space.items():
        k = k.removeprefix("model__")
        if isinstance(v, list):
            out[k] = v
        else:
            dist, (a, b) = v.dist.name, v.args[:2]
            if dist == "randint":            # randint(a, b) draws a..b-1
                out[k] = f"integer in [{int(a)}, {int(b) - 1}]"
            elif dist == "uniform":          # uniform(loc, scale)
                out[k] = f"uniform in [{a:g}, {a + b:g}]"
            else:
                out[k] = f"log-uniform in [{a:g}, {b:g}]"
    return out


# ---------------------------------------------------------- step functions ---

def split_and_check(df: pd.DataFrame, cfg: ExperimentConfig) -> tuple[dict, dict, pd.DataFrame]:
    split = pp.holdout_split(df, cfg.holdout_size, cfg.seed)
    parts = {"training_portion": (split["y_train"], split["id_train"]),
             "holdout": (split["y_holdout"], split["id_holdout"])}
    summary = pd.DataFrame([{
        "part": k, "rows": len(y), "churners": int(y.sum()), "churn_rate": float(y.mean()),
        "min_customer_id": int(ids.min()), "max_customer_id": int(ids.max())}
        for k, (y, ids) in parts.items()])
    checks = {
        "customer_id_not_in_features": ID_COL not in split["X_train"].columns,
        "feature_columns": list(split["X_train"].columns),
        "train_holdout_ids_disjoint": set(split["id_train"]).isdisjoint(split["id_holdout"]),
        "train_holdout_index_disjoint": split["X_train"].index.intersection(
            split["X_holdout"].index).empty,
        "rows_accounted_for": len(split["X_train"]) + len(split["X_holdout"]) == len(df),
        "holdout_id_md5": _hash_ids(split["id_holdout"]),
        "holdout_rows_with_identical_feature_row_in_training_portion":
            _shared_feature_rows(split["X_train"], split["X_holdout"]),
        "churn_rate_gap_train_vs_holdout": abs(float(split["y_train"].mean()
                                                     - split["y_holdout"].mean())),
    }
    if not all(checks[k] for k in ("customer_id_not_in_features", "train_holdout_ids_disjoint",
                                   "train_holdout_index_disjoint", "rows_accounted_for")):
        raise RuntimeError(f"Split integrity check failed: {checks}")
    return split, checks, summary


def spend_sensitivity(X: pd.DataFrame, y: pd.Series, cfg: ExperimentConfig, specs: dict,
                      cv) -> tuple[str, dict[str, pd.DataFrame], dict]:
    """Compare original / truncate / round Total Spend on the training portion.

    Decision rule (fixed before running): keep "original" unless another
    mode raises mean validation PR-AUC by more than the fold SD of the
    original for at least 3 of the 4 models. If both alternatives qualify,
    prefer "truncate" (it keeps every "< 500"-style comparison exact).
    """
    tables: dict[str, pd.DataFrame] = {}
    tables["changes"] = pp.spend_precision_summary(X, cfg.spend_threshold)

    # How Total Spend relates to churn under each mode (training portion only).
    rel = []
    for mode in pp.SPEND_MODES:
        s = pp.SpendPrecision(mode).fit(X).transform(X)[pp.SPEND_COL]
        rho = spearmanr(s, y).statistic
        below = s < cfg.spend_threshold
        rel.append({"mode": mode, "spearman_rho_with_churn": rho,
                    "rows_below_threshold": int(below.sum()),
                    "churn_rate_below_threshold": float(y[below].mean()) if below.any() else np.nan,
                    "churn_rate_at_or_above": float(y[~below].mean()) if (~below).any() else np.nan,
                    "distinct_values": int(s.nunique())})
    tables["relationship"] = pd.DataFrame(rel)

    # Diagnostic only (not a model feature): does "has decimals" alone track churn?
    has_dec = (X[pp.SPEND_COL] % 1 != 0).rename("has_decimals")
    probe = rate_table(pd.DataFrame({"has_decimals": has_dec, "y": y}), "has_decimals", "y")
    tables["decimal_probe"] = probe

    rows, fold_rows = [], []
    for mode in pp.SPEND_MODES:
        for name in SENSITIVITY_MODELS:
            if name not in specs:
                continue
            log.info("sensitivity: %s / %s", mode, name)
            folds = mt.cross_validate_pipeline(mt.build_pipeline(specs[name], mode), X, y, cv,
                                               n_jobs=specs[name].cv_n_jobs)
            s = mt.summarise_cv(folds, name)
            s["spend_mode"] = mode
            rows.append(s)
            fold_rows.append(folds.assign(model=name, spend_mode=mode))
    cvt = pd.DataFrame(rows)
    keep = ["spend_mode", "model"] + [c for c in cvt.columns if c.startswith("val_")
                                      and (c.endswith("_mean") or c.endswith("_sd"))]
    tables["cv"] = cvt[keep]

    rule_text = spend_sensitivity.__doc__.split("Decision rule (fixed before running):")[1]
    decision = {"rule": " ".join(rule_text.split())}
    base = cvt[cvt["spend_mode"] == "original"].set_index("model")
    qualifies = {}
    for mode in ("truncate", "round"):
        alt = cvt[cvt["spend_mode"] == mode].set_index("model")
        diff = alt["val_average_precision_mean"] - base["val_average_precision_mean"]
        better = diff > base["val_average_precision_sd"]
        decision[f"{mode}_minus_original_pr_auc"] = diff.to_dict()
        decision[f"{mode}_models_better_by_more_than_1sd"] = int(better.sum())
        qualifies[mode] = int(better.sum()) >= 3
    chosen = "truncate" if qualifies["truncate"] else ("round" if qualifies["round"] else "original")
    decision["chosen_mode"] = chosen
    return chosen, tables, decision


def compare_models(X, y, cfg, specs, cv, spend_mode) -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries, all_folds = [], []
    for name in cfg.models:
        log.info("baseline CV: %s", name)
        folds = mt.cross_validate_pipeline(mt.build_pipeline(specs[name], spend_mode), X, y, cv,
                                           n_jobs=specs[name].cv_n_jobs)
        summaries.append(mt.summarise_cv(folds, name))
        all_folds.append(folds.assign(model=name))
    return pd.DataFrame(summaries), pd.concat(all_folds, ignore_index=True)


def choose_tuning_candidates(summary: pd.DataFrame, cfg: ExperimentConfig) -> list[str]:
    """Logistic regression (the interpretable baseline) plus the top-k other
    models by validation PR-AUC."""
    others = summary[~summary["model"].isin(["dummy_majority", "logistic_regression"])]
    top = others.sort_values(["val_average_precision_mean", "model"],
                             ascending=[False, True])["model"].head(cfg.tune_top_k).tolist()
    return ["logistic_regression"] + top


def select_final(summary: pd.DataFrame, n_splits: int) -> dict:
    """One-standard-error rule on validation PR-AUC.

    Take the best mean PR-AUC; every candidate within one standard error
    (fold SD / sqrt(k)) of it counts as equally good, and the simplest of
    those is chosen (order in COMPLEXITY_ORDER; an untuned model counts as
    simpler than its tuned version).
    """
    s = summary[summary["model"] != "dummy_majority"].copy()
    best = s.loc[s["val_average_precision_mean"].idxmax()]
    se = best["val_average_precision_sd"] / np.sqrt(n_splits)
    cutoff = best["val_average_precision_mean"] - se
    s["within_1se"] = s["val_average_precision_mean"] >= cutoff
    s["complexity"] = [COMPLEXITY_ORDER.index(m.removesuffix("_tuned")) * 2
                       + m.endswith("_tuned") for m in s["model"]]
    pick = s[s["within_1se"]].sort_values(["complexity", "val_average_precision_mean"],
                                         ascending=[True, False]).iloc[0]
    return {"rule": " ".join(select_final.__doc__.split("\n\n")[1].split()),
            "best_mean_model": best["model"],
            "best_mean_pr_auc": best["val_average_precision_mean"],
            "one_se": se, "cutoff": cutoff,
            "candidates_within_1se": s.loc[s["within_1se"], "model"].tolist(),
            "chosen_model": pick["model"],
            "chosen_cv_pr_auc": pick["val_average_precision_mean"]}


# -------------------------------------------------------------- main run ---

def run_experiment(cfg: ExperimentConfig) -> dict:
    t0 = time.time()
    set_style()
    out, figs, tabs = cfg.out_dir, cfg.out_dir / "figures", cfg.out_dir / "tables"
    label = f"Experiment {cfg.key.upper()} ({FILE_WORDS.get(cfg.dataset, cfg.dataset)} file)"
    log.info("=== %s: %s ===", label, RAW_FILES[cfg.dataset])

    # 1. split ------------------------------------------------------------
    df = load_dataset(cfg.dataset)
    split, checks, split_summary = split_and_check(df, cfg)
    X, y = split["X_train"], split["y_train"]
    X_ho, y_ho = split["X_holdout"], split["y_holdout"]
    _write_csv(split_summary, tabs / "split_summary.csv")
    log.info("training portion %d rows, holdout %d rows (held back)", len(X), len(X_ho))

    specs = mt.model_specs(cfg.seed)
    specs = {k: v for k, v in specs.items() if k in cfg.models}
    cv = pp.make_cv(cfg.n_splits, cfg.seed)

    # 2. Total Spend sensitivity -----------------------------------------
    spend_mode, sens, spend_decision = spend_sensitivity(X, y, cfg, specs, cv)
    for k, t in sens.items():
        _write_csv(t, tabs / f"spend_{k}.csv")
    _write_json(spend_decision, out / "spend_decision.json")
    log.info("Total Spend mode chosen: %s", spend_mode)

    # 3. baseline comparison ----------------------------------------------
    base_summary, base_folds = compare_models(X, y, cfg, specs, cv, spend_mode)
    _write_csv(base_folds, tabs / "cv_folds_baseline.csv")

    # 4. tuning -------------------------------------------------------------
    tuned_params, tuned_rows, tuned_folds, tuned_pipes = {}, [], [], {}
    for name in choose_tuning_candidates(base_summary, cfg):
        n_iter = cfg.lr_tune_n_iter if name == "logistic_regression" else cfg.tune_n_iter
        log.info("tuning %s (%d candidates x %d folds)", name, n_iter, cfg.n_splits)
        pipe, best, table = mt.tune(specs[name], X, y, cv, n_iter, cfg.seed, spend_mode)
        _write_csv(table, tabs / f"tuning_{name}.csv")
        tuned_params[name] = best
        tuned_pipes[f"{name}_tuned"] = pipe
        # Re-score the best setting on the same folds with every metric.
        folds = mt.cross_validate_pipeline(pipe, X, y, cv, n_jobs=specs[name].cv_n_jobs)
        tuned_rows.append(mt.summarise_cv(folds, f"{name}_tuned"))
        tuned_folds.append(folds.assign(model=f"{name}_tuned"))
    _write_csv(pd.concat(tuned_folds, ignore_index=True), tabs / "cv_folds_tuned.csv")
    cv_summary = pd.concat([base_summary, pd.DataFrame(tuned_rows)], ignore_index=True)
    _write_csv(cv_summary, tabs / "cv_summary.csv")

    for metric in ("average_precision", "roc_auc", "f1"):
        save_figure(me.plot_cv_train_val(cv_summary, metric,
                                         f"{label}: CV {metric.replace('_', ' ')}, "
                                         "training vs validation folds"),
                    figs / f"cv_train_vs_val_{metric}.png")

    # 5. selection, written before the holdout is opened --------------------
    selection = select_final(cv_summary, cfg.n_splits)
    final_name = selection["chosen_model"]
    selection["spend_mode"] = spend_mode
    selection["tuned_params"] = tuned_params.get(final_name.removesuffix("_tuned"))\
        if final_name.endswith("_tuned") else None
    _write_json(selection, out / "selection.json")
    log.info("final model (chosen before holdout): %s", final_name)

    def pipeline_for(name: str):
        if name in tuned_pipes:
            return tuned_pipes[name]
        return mt.build_pipeline(specs[name], spend_mode)

    log.info("leakage check: %s refitted on shuffled labels", final_name)
    checks["label_permutation"] = label_permutation_check(
        pipeline_for(final_name), X, y, cv, cfg.seed,
        n_jobs=specs[final_name.removesuffix("_tuned")].cv_n_jobs)
    _write_json(checks, out / "leakage_checks.json")

    # 6. out-of-fold threshold and calibration --------------------------------
    compare = ["dummy_majority", "logistic_regression", final_name]
    compare = list(dict.fromkeys(compare))
    oof = {}
    for name in compare:
        log.info("out-of-fold probabilities: %s", name)
        oof[name] = mt.out_of_fold_proba(pipeline_for(name), X, y, cv,
                                         n_jobs=specs[name.removesuffix("_tuned")].cv_n_jobs)
    curve = me.threshold_curve(y, oof[final_name])
    threshold = me.best_threshold(curve, cfg.threshold_metric)
    _write_csv(curve, tabs / "threshold_curve_oof.csv")
    save_figure(me.plot_threshold_curve(curve, threshold,
                                        f"{label}: threshold vs score\n(out-of-fold, "
                                        f"training portion; {final_name})"),
                figs / "threshold_curve_oof.png")
    oof_metrics = pd.DataFrame(
        [{"model": n, **me.threshold_metrics(y, p, 0.5)} for n, p in oof.items()]
        + [{"model": f"{final_name}@{threshold:.2f}", **me.threshold_metrics(y, oof[final_name],
                                                                            threshold)}])
    _write_csv(oof_metrics, tabs / "oof_metrics.csv")
    cal_oof = {n: me.calibration_table(y, p, cfg.calibration_bins) for n, p in oof.items()
               if n != "dummy_majority"}
    for n, t in cal_oof.items():
        _write_csv(t, tabs / f"calibration_oof_{n}.csv")
    save_figure(me.plot_calibration(cal_oof, f"{label}: calibration\n(out-of-fold, training portion)"),
                figs / "calibration_oof.png")

    # 7. holdout, once ----------------------------------------------------------
    log.info("fitting final models on the whole training portion and scoring the holdout")
    fitted, ho_proba = {}, {}
    for name in compare:
        pipe = pipeline_for(name)
        if name not in tuned_pipes:  # tuned pipelines are already refitted by the search
            pipe.fit(X, y)
        fitted[name] = pipe
        ho_proba[name] = mt.churn_proba(pipe, X_ho)
        mt.save_model(pipe, cfg.model_dir / f"{name}.joblib")

    ho_rows = [{"model": n, **me.threshold_metrics(y_ho, p, 0.5)} for n, p in ho_proba.items()]
    ho_rows.append({"model": f"{final_name}@{threshold:.2f}",
                    **me.threshold_metrics(y_ho, ho_proba[final_name], threshold)})
    holdout = pd.DataFrame(ho_rows)
    _write_csv(holdout, tabs / "holdout_metrics.csv")
    _write_csv(me.classification_report_table(y_ho, ho_proba[final_name], 0.5),
               tabs / "holdout_classification_report.csv")
    _write_csv(me.classification_report_table(y_ho, ho_proba[final_name], threshold),
               tabs / "holdout_classification_report_tuned_threshold.csv")
    cal_ho = {n: me.calibration_table(y_ho, p, cfg.calibration_bins) for n, p in ho_proba.items()
              if n != "dummy_majority"}
    for n, t in cal_ho.items():
        _write_csv(t, tabs / f"calibration_holdout_{n}.csv")

    save_figure(me.plot_roc_pr({n: (y_ho, p) for n, p in ho_proba.items()},
                               f"{label}: holdout ROC and precision-recall"),
                figs / "holdout_roc_pr.png")
    save_figure(me.plot_calibration(cal_ho, f"{label}: calibration (holdout)"),
                figs / "calibration_holdout.png")
    cms = {f"{n} @0.50": me.threshold_metrics(y_ho, p, 0.5) for n, p in ho_proba.items()
           if n != "dummy_majority"}
    cms[f"{final_name} @{threshold:.2f}"] = me.threshold_metrics(y_ho, ho_proba[final_name],
                                                                 threshold)
    save_figure(me.plot_confusion(cms, f"{label}: holdout confusion matrices"),
                figs / "holdout_confusion_matrices.png")

    # CV vs holdout for the compared models
    cvh = []
    for n in compare:
        c = cv_summary.set_index("model").loc[n]
        h = holdout.set_index("model").loc[n]
        for m in ("average_precision", "roc_auc", "f1", "balanced_accuracy", "accuracy", "brier_score"):
            hm = "brier" if m == "brier_score" else m
            cvh.append({"model": n, "metric": m, "cv_train_mean": c[f"train_{m}_mean"],
                        "cv_val_mean": c[f"val_{m}_mean"], "cv_val_sd": c[f"val_{m}_sd"],
                        "holdout": h[hm], "holdout_minus_cv": h[hm] - c[f"val_{m}_mean"]})
    _write_csv(pd.DataFrame(cvh), tabs / "cv_vs_holdout.csv")

    # 8. feature importance -------------------------------------------------------
    lr_name = "logistic_regression"
    coefs = me.lr_coefficients(fitted[lr_name])
    _write_csv(coefs, tabs / "importance_lr_coefficients.csv")
    save_figure(me.plot_importance(coefs, "coefficient",
                                   f"{label}: logistic regression coefficients\n"
                                   "(log-odds per SD / per category; not causal)"),
                figs / "importance_lr_coefficients.png")
    builtin = me.model_importances(fitted[final_name])
    if builtin is not None:
        _write_csv(builtin, tabs / f"importance_builtin_{final_name}.csv")
        save_figure(me.plot_importance(builtin, "importance",
                                       f"{label}: {final_name} built-in importance\n"
                                       "(training portion; not causal)"),
                    figs / "importance_builtin_final.png")
    perm = {}
    for n in dict.fromkeys([lr_name, final_name]):
        log.info("permutation importance on the holdout: %s", n)
        perm[n] = me.permutation_importance_table(fitted[n], X_ho, y_ho, seed=cfg.seed,
                                                  n_repeats=cfg.perm_repeats,
                                                  max_rows=cfg.perm_max_rows)
        _write_csv(perm[n], tabs / f"importance_permutation_{n}.csv")
        save_figure(me.plot_importance(perm[n], "importance_mean",
                                       f"{label}: permutation importance, {n}\n"
                                       "(drop in holdout PR-AUC when a column is shuffled)",
                                       err="importance_sd"),
                    figs / f"importance_permutation_{n}.png")

    # config and summary ------------------------------------------------------------
    config = {
        "experiment": cfg.name, "label": label, "raw_file": RAW_FILES[cfg.dataset],
        "settings": asdict(cfg),
        "rows": {"file": len(df), "training_portion": len(X), "holdout": len(X_ho)},
        "features": pp.FEATURES, "excluded_columns": {ID_COL: "ordering artefact (Phase 2)"},
        "split_checks": checks,
        "model_defaults": {n: {k: _to_jsonable(v) for k, v in s.estimator.get_params().items()
                               if not callable(v)} for n, s in specs.items()},
        "search_spaces": {n: _space_to_text(s.search_space) for n, s in specs.items()
                          if s.search_space},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__,
                     "scikit-learn": sklearn.__version__,
                     "xgboost": __import__("xgboost").__version__ if mt.HAS_XGBOOST else None},
    }
    _write_json(config, out / "config.json")
    final_ho = holdout.set_index("model")
    metrics = {
        "spend_mode": spend_mode, "final_model": final_name, "threshold": threshold,
        "cv": cv_summary.set_index("model").loc[final_name].to_dict(),
        "holdout_at_0.5": final_ho.loc[final_name].to_dict(),
        "holdout_at_threshold": final_ho.loc[f"{final_name}@{threshold:.2f}"].to_dict(),
        "holdout_ece": {n: me.expected_calibration_error(t) for n, t in cal_ho.items()},
        "oof_ece": {n: me.expected_calibration_error(t) for n, t in cal_oof.items()},
    }
    _write_json(metrics, out / "metrics.json")
    log.info("done in %.0fs", time.time() - t0)
    return metrics


def setup_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    for h in (logging.StreamHandler(), logging.FileHandler(log_path, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        root.addHandler(h)
