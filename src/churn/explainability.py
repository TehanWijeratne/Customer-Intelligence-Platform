"""Phase 4: explaining the saved Phase 3 models.

This module never trains or tunes a model. It loads the final model each
experiment chose in Phase 3, checks that it really is that model and that the
holdout can be rebuilt exactly, and then explains its predictions.

Experiments A and B stay separate (Option C): each one's model is only ever
explained on rows from its own file.

SHAP output scale
-----------------
The Phase 3 final models are random forest classifiers. In scikit-learn, each
tree stores the class fractions of the training rows in each leaf, and
`predict_proba` is the average of those fractions over the trees. TreeSHAP's
"raw" output for these models is that same average. So the SHAP values here
are on the **probability scale**: for every row,

    base value + sum of the row's SHAP values = predicted churn probability.

`check_additivity` tests this against `predict_proba` on every explained row
and fails if any row is off by more than `ADDITIVITY_TOL`. One consequence of
the probability scale: contributions are additive in probability, not in
log-odds, so the same feature change can move a prediction less when it is
already near 0 or 1.

Two TreeSHAP variants are supported, and their agreement is measured, not
assumed:

* "path_dependent": uses how many training rows passed through each branch
  (stored in the trees) as the reference distribution. No background sample.
* "interventional": uses an explicit background sample, here drawn from the
  experiment's own training portion. Features are changed independently of
  each other, so it can visit feature combinations the data doesn't contain.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.stats import kendalltau, spearmanr
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from churn import model_evaluation as me
from churn import model_training as mt
from churn import preprocessing as pp
from churn.data import CATEGORICAL_FEATURES, ID_COL, PROJECT_ROOT, load_dataset
from churn.experiment import _hash_ids

# Models whose TreeSHAP "raw" output is the predicted probability.
PROBABILITY_TREE_MODELS = (RandomForestClassifier, ExtraTreesClassifier, DecisionTreeClassifier)
SHAP_METHODS = ("path_dependent", "interventional")
ADDITIVITY_TOL = 1e-6


class ModelArtefactError(RuntimeError):
    """A saved model or its Phase 3 records are missing, unreadable or don't match."""


class AdditivityError(RuntimeError):
    """SHAP values don't add up to the model's predicted probability."""


@dataclass
class ExplainConfig:
    key: str                         # "a" or "b"
    dataset: str                     # "train" or "test"
    seed: int = 42
    n_explain: int = 2000            # holdout rows for global SHAP and PDP
    n_background: int = 500          # training-portion rows for interventional SHAP
    n_robustness: int = 500          # holdout rows explained both ways

    @property
    def name(self) -> str:
        return f"experiment_{self.key}"

    @property
    def phase3_dir(self) -> Path:
        return PROJECT_ROOT / "reports" / "models" / self.name

    @property
    def model_dir(self) -> Path:
        return PROJECT_ROOT / "models" / self.name

    @property
    def out_dir(self) -> Path:
        return PROJECT_ROOT / "reports" / "explainability" / self.name


@dataclass
class VerifiedExperiment:
    """A Phase 3 final model plus its own experiment's data, after every check passed."""
    key: str
    dataset: str
    model_name: str
    pipe: Pipeline
    X_train: pd.DataFrame
    y_train: pd.Series
    X_holdout: pd.DataFrame
    y_holdout: pd.Series
    checks: dict = field(default_factory=dict)

    @property
    def model(self):
        return self.pipe.named_steps["model"]


# --------------------------------------------------------- loading checks ---

def _read_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run the Phase 3 experiment script first.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_pipeline(path: Path) -> Pipeline:
    """Load a saved pipeline and check it has the Phase 3 shape. Never refits."""
    if not path.exists():
        raise FileNotFoundError(f"No saved model at {path}; run the Phase 3 experiment script "
                                "first. Phase 4 does not retrain models.")
    try:
        pipe = joblib.load(path)
    except Exception as exc:  # corrupted file, wrong library version, not a pickle
        raise ModelArtefactError(f"{path} could not be loaded: {exc}") from exc
    if not isinstance(pipe, Pipeline) or [n for n, _ in pipe.steps] != ["preprocess", "model"]:
        raise ModelArtefactError(f"{path} is not a Phase 3 pipeline (preprocess -> model).")
    if not isinstance(pipe.named_steps["model"], PROBABILITY_TREE_MODELS):
        raise ModelArtefactError(
            f"{path} holds a {type(pipe.named_steps['model']).__name__}; this module explains "
            "scikit-learn tree classifiers on the probability scale only.")
    if not hasattr(pipe.named_steps["model"], "estimators_") and \
            not hasattr(pipe.named_steps["model"], "tree_"):
        raise ModelArtefactError(f"{path} holds a model that was never fitted.")
    return pipe


def load_verified_experiment(cfg: ExplainConfig) -> VerifiedExperiment:
    """Load the Phase 3 final model for one experiment and prove it's the right one.

    Checks, in order; any failure stops with an error and nothing is retrained:
    1. The Phase 3 records exist and agree on which model was chosen.
    2. The model file loads and is a fitted tree pipeline.
    3. Its settings and Total Spend mode match `selection.json`.
    4. Its inputs are the ten Phase 3 features, without CustomerID.
    5. The holdout rebuilt from the Phase 3 seed has the recorded ID fingerprint.
    6. Rescoring that holdout reproduces the Phase 3 holdout results.
    """
    selection = _read_json(cfg.phase3_dir / "selection.json")
    metrics = _read_json(cfg.phase3_dir / "metrics.json")
    leakage = _read_json(cfg.phase3_dir / "leakage_checks.json")
    settings = _read_json(cfg.phase3_dir / "config.json")["settings"]
    name = selection["chosen_model"]
    if metrics["final_model"] != name:
        raise ModelArtefactError(f"selection.json chose {name} but metrics.json says "
                                 f"{metrics['final_model']}.")
    if settings["dataset"] != cfg.dataset:
        raise ModelArtefactError(f"{cfg.name} was run on '{settings['dataset']}', not "
                                 f"'{cfg.dataset}'; the experiments must not be mixed.")

    pipe = load_pipeline(cfg.model_dir / f"{name}.joblib")
    model = pipe.named_steps["model"]
    params = model.get_params()
    wrong = {k: (params.get(k), v) for k, v in selection.get("tuned_params", {}).items()
             if params.get(k) != v}
    if wrong:
        raise ModelArtefactError(f"Saved model settings differ from selection.json: {wrong}")
    spend_mode = pipe.named_steps["preprocess"].named_steps["spend_precision"].mode
    if spend_mode != selection["spend_mode"]:
        raise ModelArtefactError(f"Saved Total Spend mode '{spend_mode}' differs from "
                                 f"selection.json '{selection['spend_mode']}'.")
    inputs = list(pipe.feature_names_in_)
    if inputs != pp.FEATURES or ID_COL in inputs:
        raise ModelArtefactError(f"Saved model inputs {inputs} are not the Phase 3 features.")

    split = pp.holdout_split(load_dataset(cfg.dataset), settings["holdout_size"], settings["seed"])
    fingerprint = _hash_ids(split["id_holdout"])
    if fingerprint != leakage["holdout_id_md5"]:
        raise ModelArtefactError("The rebuilt holdout has different rows from Phase 3.")

    proba = mt.churn_proba(pipe, split["X_holdout"])
    now = me.threshold_metrics(split["y_holdout"], proba, 0.5)
    then = pd.read_csv(cfg.phase3_dir / "tables" / "holdout_metrics.csv").set_index("model").loc[name]
    same = (int(now["fp"]) == int(then["fp"]) and int(now["fn"]) == int(then["fn"])
            and abs(round(now["average_precision"], 6) - then["average_precision"]) < 1e-9
            and abs(round(now["brier"], 6) - then["brier"]) < 1e-9)
    if not same:
        raise ModelArtefactError(f"Rescoring the holdout doesn't reproduce Phase 3 for {name}.")

    checks = {"model": name, "model_class": type(model).__name__,
              "tuned_params": selection.get("tuned_params", {}), "spend_mode": spend_mode,
              "features": inputs, "customer_id_excluded": ID_COL not in inputs,
              "holdout_id_md5": fingerprint, "holdout_rows": len(split["y_holdout"]),
              "holdout_fp_fn_at_0.5": [int(now["fp"]), int(now["fn"])],
              "holdout_reproduces_phase3": True}
    return VerifiedExperiment(cfg.key, cfg.dataset, name, pipe,
                              split["X_train"], split["y_train"],
                              split["X_holdout"], split["y_holdout"], checks)


# ------------------------------------------------------------- sampling ---

def stratified_sample(X: pd.DataFrame, y: pd.Series, n: int, seed: int
                      ) -> tuple[pd.DataFrame, pd.Series]:
    """A seeded sample of n rows with the same churn rate as (X, y)."""
    if n >= len(X):
        return X, y
    idx, _ = train_test_split(X.index, train_size=n, stratify=y, random_state=seed)
    return X.loc[idx], y.loc[idx]


# ----------------------------------------------------------------- SHAP ---

def transform(pipe: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """The 15 model inputs (one-hot columns named like 'Contract Length_Monthly')."""
    Xt = pipe.named_steps["preprocess"].transform(X)
    return pd.DataFrame(Xt, columns=me.transformed_feature_names(pipe), index=X.index)


def make_explainer(pipe: Pipeline, method: str = "path_dependent",
                   background: pd.DataFrame | None = None) -> shap.TreeExplainer:
    """TreeSHAP explainer on the probability scale (see the module docstring).

    `background` is raw (untransformed) rows and is required for
    "interventional"; it should come from the experiment's training portion.
    """
    if method not in SHAP_METHODS:
        raise ValueError(f"method must be one of {SHAP_METHODS}, got {method!r}")
    model = pipe.named_steps["model"]
    if not isinstance(model, PROBABILITY_TREE_MODELS):
        raise ModelArtefactError(f"{type(model).__name__} is not supported.")
    if method == "path_dependent":
        return shap.TreeExplainer(model, feature_perturbation="tree_path_dependent",
                                  model_output="raw")
    if background is None or len(background) == 0:
        raise ValueError("interventional SHAP needs a background sample")
    # Passing a DataFrame as `data` makes SHAP wrap it in a masker that keeps
    # only 100 rows (max_samples=100) and drops the rest at random, with only
    # a printed message. An explicit masker keeps every background row chosen.
    bg = transform(pipe, background)
    masker = shap.maskers.Independent(bg, max_samples=len(bg))
    return shap.TreeExplainer(model, data=masker, feature_perturbation="interventional",
                              model_output="raw")


def background_rows(explainer: shap.TreeExplainer) -> int:
    """How many background rows an interventional explainer really uses."""
    data = getattr(explainer, "data", None)
    return 0 if data is None else int(np.shape(data)[0])


@dataclass
class ShapResult:
    values: pd.DataFrame       # rows x 15 model inputs, churn class, probability scale
    base_value: float          # the explainer's expected churn probability
    proba: np.ndarray          # the model's predicted churn probability (unrounded)
    max_additivity_error: float


def explain(pipe: Pipeline, explainer: shap.TreeExplainer, X: pd.DataFrame,
            tol: float = ADDITIVITY_TOL) -> ShapResult:
    """SHAP values for the churn class, checked against predict_proba row by row."""
    model = pipe.named_steps["model"]
    Xt = transform(pipe, X)
    raw = explainer.shap_values(Xt, check_additivity=False)
    churn = int(np.flatnonzero(model.classes_ == 1)[0])
    if isinstance(raw, list):                      # older SHAP: one array per class
        vals = np.asarray(raw[churn])
    elif np.ndim(raw) == 3:                        # newer SHAP: rows x features x classes
        vals = np.asarray(raw)[:, :, churn]
    else:
        raise AdditivityError(f"Unexpected SHAP output shape {np.shape(raw)}")
    base = float(np.ravel(explainer.expected_value)[churn])
    proba = model.predict_proba(Xt.to_numpy())[:, churn]
    err = check_additivity(vals, base, proba, tol)
    return ShapResult(pd.DataFrame(vals, columns=Xt.columns, index=X.index), base, proba, err)


def check_additivity(values: np.ndarray, base: float, proba: np.ndarray,
                     tol: float = ADDITIVITY_TOL) -> float:
    """Largest |base + sum(SHAP) - predicted probability| over the rows; raises above tol."""
    err = float(np.max(np.abs(base + np.asarray(values).sum(axis=1) - np.asarray(proba))))
    if not np.isfinite(err) or err > tol:
        raise AdditivityError(f"SHAP values miss the predicted probability by up to {err:.2e} "
                              f"(tolerance {tol:.0e}).")
    return err


# ------------------------------------------------ grouping one-hot columns ---

def group_onehot(values: pd.DataFrame) -> pd.DataFrame:
    """SHAP values for the 10 original features.

    A categorical feature reaches the model as one 0/1 column per level, and
    every column gets its own SHAP value, including the "off" levels (for a
    Monthly customer, Contract Length_Annual = 0 still moves the prediction,
    because the trees split on it). SHAP values add up, so the sum over a
    feature's columns is the exact contribution of that feature as a whole:
    the effect of this customer having *their* category rather than the
    reference mix. Only that sum is interpreted; a single one-hot column's
    value is not read as the effect of one level on its own.
    """
    out = pd.DataFrame(index=values.index)
    for f in pp.FEATURES:
        if f in CATEGORICAL_FEATURES:
            cols = [c for c in values.columns if c.startswith(f"{f}_")]
            if not cols:
                raise KeyError(f"No one-hot columns found for {f}")
            out[f] = values[cols].sum(axis=1)
        else:
            out[f] = values[f]
    return out


# ------------------------------------------------------ global importance ---

def _ranks(mean_abs: np.ndarray) -> np.ndarray:
    """Rank 1 = largest mean |SHAP|; ties share the better rank."""
    return pd.Series(mean_abs).rank(ascending=False, method="min").to_numpy().astype(int)


def bootstrap_importance(grouped: pd.DataFrame, y: pd.Series, n_boot: int = 1000,
                         seed: int = 42) -> pd.DataFrame:
    """Mean |SHAP| per feature with stratified bootstrap 95% CIs for the value and the rank.

    Rows are resampled with replacement inside each churn class, so every
    resample keeps the sample's churn rate. The intervals describe how much
    the importance would move with a different sample of explained rows from
    this holdout. They don't describe uncertainty in the model itself (it is
    fixed) or in how it would behave on another population.
    """
    absv = grouped.abs().to_numpy()
    rng = np.random.default_rng(seed)
    yv = np.asarray(y)
    groups = [np.flatnonzero(yv == c) for c in np.unique(yv)]
    means = np.empty((n_boot, absv.shape[1]))
    ranks = np.empty_like(means, dtype=int)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        means[b] = absv[idx].mean(axis=0)
        ranks[b] = _ranks(means[b])
    point = absv.mean(axis=0)
    out = pd.DataFrame({
        "feature": grouped.columns,
        "mean_abs_shap": point,
        "ci_low": np.percentile(means, 2.5, axis=0),
        "ci_high": np.percentile(means, 97.5, axis=0),
        "rank": _ranks(point),
        "rank_ci_low": np.percentile(ranks, 2.5, axis=0, method="lower").astype(int),
        "rank_ci_high": np.percentile(ranks, 97.5, axis=0, method="higher").astype(int),
        "share_resamples_same_rank": (ranks == _ranks(point)).mean(axis=0),
        "mean_shap": grouped.mean(axis=0).to_numpy(),
    })
    out["share_of_total"] = out["mean_abs_shap"] / out["mean_abs_shap"].sum()
    return out.sort_values("rank", kind="stable").reset_index(drop=True)


def value_direction(grouped: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """For numeric features: Spearman correlation between the feature value and
    its SHAP value in the sample (positive = higher values push the churn
    prediction up). Categorical features have no order, so they get NaN here
    and are described level by level in `category_levels` instead."""
    rows = []
    for f in pp.FEATURES:
        rho = np.nan
        if f not in CATEGORICAL_FEATURES and X[f].nunique() > 1 and grouped[f].nunique() > 1:
            rho = spearmanr(X[f], grouped[f]).statistic
        rows.append({"feature": f, "spearman_value_vs_shap": rho})
    return pd.DataFrame(rows)


def category_levels(grouped: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Grouped SHAP of each categorical feature, split by the customer's own level."""
    rows = []
    for f in CATEGORICAL_FEATURES:
        for level, s in grouped[f].groupby(X[f], observed=True):
            rows.append({"feature": f, "level": level, "rows": len(s), "mean_shap": s.mean(),
                         "sd_shap": s.std(ddof=1) if len(s) > 1 else 0.0,
                         "share_positive": (s > 0).mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------- method robustness check ---

# Decided before looking at the results. A feature counts as a *substantial*
# disagreement between the two SHAP methods if any of these holds:
DISAGREE_RANK_SHIFT = 2         # its rank moves by 2 or more places
DISAGREE_REL_DIFF = 0.25        # mean |SHAP| differs by more than 25% of the path-dependent value
DISAGREE_ROW_CORR = 0.90        # per-row SHAP values correlate below 0.90


def method_agreement(path: pd.DataFrame, interv: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compare grouped SHAP values from the two methods on the same rows."""
    if not path.index.equals(interv.index) or list(path.columns) != list(interv.columns):
        raise ValueError("Both methods must explain the same rows and features.")
    ma_p, ma_i = path.abs().mean().to_numpy(), interv.abs().mean().to_numpy()
    r_p, r_i = _ranks(ma_p), _ranks(ma_i)
    rows = []
    for j, f in enumerate(path.columns):
        a, b = path[f].to_numpy(), interv[f].to_numpy()
        corr = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan
        rel = abs(ma_i[j] - ma_p[j]) / ma_p[j] if ma_p[j] > 0 else np.nan
        reasons = []
        if abs(r_i[j] - r_p[j]) >= DISAGREE_RANK_SHIFT:
            reasons.append("rank")
        if np.isfinite(rel) and rel > DISAGREE_REL_DIFF:
            reasons.append("size")
        if np.isfinite(corr) and corr < DISAGREE_ROW_CORR:
            reasons.append("row correlation")
        rows.append({"feature": f, "mean_abs_path_dependent": ma_p[j],
                     "mean_abs_interventional": ma_i[j],
                     "difference_interv_minus_path": ma_i[j] - ma_p[j],
                     "relative_difference": rel, "rank_path_dependent": r_p[j],
                     "rank_interventional": r_i[j], "row_correlation": corr,
                     "mean_abs_row_difference": np.abs(a - b).mean(),
                     "max_abs_row_difference": np.abs(a - b).max(),
                     "substantial_disagreement": bool(reasons),
                     "disagreement_reasons": "; ".join(reasons)})
    table = pd.DataFrame(rows).sort_values("rank_path_dependent", kind="stable")
    top_p = path.abs().to_numpy().argmax(axis=1)
    top_i = interv.abs().to_numpy().argmax(axis=1)
    summary = {
        "rows": len(path),
        "spearman_rank_correlation": float(spearmanr(ma_p, ma_i).statistic),
        "kendall_tau": float(kendalltau(ma_p, ma_i).statistic),
        "same_top3": set(path.columns[np.argsort(-ma_p)[:3]]) ==
                     set(path.columns[np.argsort(-ma_i)[:3]]),
        "share_rows_same_top_feature": float((top_p == top_i).mean()),
        "features_with_substantial_disagreement":
            table.loc[table["substantial_disagreement"], "feature"].tolist(),
        "criteria": {"rank_shift_at_least": DISAGREE_RANK_SHIFT,
                     "relative_difference_above": DISAGREE_REL_DIFF,
                     "row_correlation_below": DISAGREE_ROW_CORR},
    }
    return table.reset_index(drop=True), summary


def compare_with_permutation(importance: pd.DataFrame, permutation: pd.DataFrame) -> tuple[
        pd.DataFrame, dict]:
    """SHAP ranking next to the Phase 3 permutation-importance ranking (same experiment)."""
    p = permutation[["feature", "importance_mean"]].rename(
        columns={"importance_mean": "permutation_pr_auc_drop"})
    m = importance[["feature", "mean_abs_shap", "rank"]].rename(
        columns={"rank": "shap_rank"}).merge(p, on="feature", how="outer")
    if m.isna().any().any() or len(m) != len(pp.FEATURES):
        raise ValueError("SHAP and permutation tables don't cover the same features.")
    m["permutation_rank"] = _ranks(m["permutation_pr_auc_drop"].to_numpy())
    m["rank_difference"] = m["permutation_rank"] - m["shap_rank"]
    rho = spearmanr(m["mean_abs_shap"], m["permutation_pr_auc_drop"]).statistic
    return (m.sort_values("shap_rank", kind="stable").reset_index(drop=True),
            {"spearman_rank_correlation": float(rho)})


# ------------------------------------------------------- stage 2 runner ---

FILE_LABELS = {"train": "Experiment A (training file)", "test": "Experiment B (testing file)"}


def run_global_shap(cfg: ExplainConfig, n_boot: int = 1000) -> dict:
    """Stage 2 for one experiment: global SHAP, bootstrap CIs, method check.

    Everything uses this experiment's own model and rows only. Nothing here
    changes or refits the model, and nothing is used to choose a model.
    """
    from churn import explainability_plots as xp  # local import keeps plotting optional
    from churn.eda import save_figure, set_style
    from churn.experiment import _write_csv, _write_json

    v = load_verified_experiment(cfg)
    label = FILE_LABELS[cfg.dataset]
    tabs, figs = cfg.out_dir / "tables", cfg.out_dir / "figures"

    # 1. Explanation sample: stratified rows from the untouched holdout.
    X, y = stratified_sample(v.X_holdout, v.y_holdout, cfg.n_explain, cfg.seed)
    explainer = make_explainer(v.pipe, "path_dependent")
    res = explain(v.pipe, explainer, X)
    grouped = group_onehot(res.values)
    grouped_err = check_additivity(grouped.to_numpy(), res.base_value, res.proba)

    # Reproducibility: same seed -> same rows; a fresh explainer -> identical values.
    X_again, _ = stratified_sample(v.X_holdout, v.y_holdout, cfg.n_explain, cfg.seed)
    again = explain(v.pipe, make_explainer(v.pipe, "path_dependent"), X_again)
    repeat_identical = X_again.index.equals(X.index) and again.values.equals(res.values)

    # 2. Global importance with stratified bootstrap CIs.
    importance = bootstrap_importance(grouped, y, n_boot=n_boot, seed=cfg.seed)
    importance = importance.merge(value_direction(grouped, X), on="feature", how="left")
    levels = category_levels(grouped, X)

    # 3. Robustness: interventional SHAP on a subset of the same rows, against a
    #    background drawn from this experiment's training portion.
    Xr, _ = stratified_sample(X, y, cfg.n_robustness, cfg.seed)
    bg, _ = stratified_sample(v.X_train, v.y_train, cfg.n_background, cfg.seed)
    interv_explainer = make_explainer(v.pipe, "interventional", bg)
    if background_rows(interv_explainer) != len(bg):
        raise RuntimeError("SHAP did not use the full background sample.")
    interv = explain(v.pipe, interv_explainer, Xr)
    agreement, agreement_summary = method_agreement(grouped.loc[Xr.index],
                                                    group_onehot(interv.values))

    # 4. Phase 3 permutation importance for the same model (same experiment).
    perm = pd.read_csv(cfg.phase3_dir / "tables" / f"importance_permutation_{v.model_name}.csv")
    vs_perm, vs_perm_summary = compare_with_permutation(importance, perm)

    # Tables. Rows are numbered 0..n-1; no CustomerIDs are written.
    sample = X.reset_index(drop=True).copy()
    sample.insert(0, "sample_row", range(len(sample)))
    sample.insert(1, "churn", y.to_numpy())
    sample.insert(2, "predicted_churn_probability", res.proba)
    shap_cols = grouped.reset_index(drop=True).add_prefix("shap_")
    _write_csv(pd.concat([sample, shap_cols], axis=1), tabs / "shap_values_sample.csv")
    onehot = res.values.reset_index(drop=True).add_prefix("shap_")
    onehot.insert(0, "sample_row", range(len(onehot)))
    _write_csv(onehot, tabs / "shap_values_onehot_sample.csv")
    _write_csv(importance, tabs / "shap_global_importance.csv")
    _write_csv(levels, tabs / "shap_category_levels.csv")
    _write_csv(agreement, tabs / "shap_method_agreement.csv")
    _write_csv(vs_perm, tabs / "shap_vs_permutation.csv")

    # Charts.
    set_style()
    color = xp.EXP_COLORS[cfg.key]
    save_figure(xp.plot_beeswarm(grouped, X, f"{label}: SHAP values, {len(X):,} holdout rows\n"
                                 f"({v.model_name}, path-dependent TreeSHAP)", seed=cfg.seed),
                figs / "shap_beeswarm.png")
    save_figure(xp.plot_importance_bar(importance, f"{label}: mean |SHAP|, {len(X):,} holdout "
                                       f"rows\n({v.model_name})", color),
                figs / "shap_importance_bar.png")
    save_figure(xp.plot_method_agreement(
        agreement, f"{label}: path-dependent vs interventional SHAP on the same "
                   f"{len(Xr)} holdout rows\n(interventional background: {len(bg)} "
                   "training-portion rows)", color),
        figs / "shap_method_agreement.png")

    summary = {
        "experiment": cfg.name, "label": label, "model": v.model_name,
        "model_checks": v.checks,
        "output_scale": "probability (TreeSHAP raw output of a random forest = mean of the "
                        "trees' leaf class fractions = predict_proba)",
        "settings": {"seed": cfg.seed, "n_explain": len(X), "n_robustness": len(Xr),
                     "n_background": len(bg), "n_bootstrap": n_boot,
                     "sample_from": "holdout (stratified by churn)",
                     "background_from": "training portion (stratified by churn)"},
        "sample_churn_rate": float(y.mean()), "holdout_churn_rate": float(v.y_holdout.mean()),
        "base_value_path_dependent": res.base_value,
        "base_value_interventional": interv.base_value,
        "max_additivity_error": {"path_dependent_onehot": f"{res.max_additivity_error:.1e}",
                                 "path_dependent_grouped": f"{grouped_err:.1e}",
                                 "interventional_onehot": f"{interv.max_additivity_error:.1e}",
                                 "tolerance": f"{ADDITIVITY_TOL:.0e}"},
        "repeat_identical": bool(repeat_identical),
        "ranking": importance["feature"].tolist(),
        "method_agreement": agreement_summary,
        "shap_vs_permutation": vs_perm_summary,
    }
    _write_json(summary, cfg.out_dir / "shap_summary.json")
    return summary


# ------------------------------------------- stage 3: feature-level SHAP ---
#
# Everything in this section measures SHAP *contributions*: how much a feature
# moves one row's predicted churn probability away from the base value, given
# that row's other features. A contribution is not a predicted probability and
# not a churn rate. Phase 2's churn-rate jumps (data) and Stage 4's partial
# dependence (model predictions) are separate measurements.

INTEGER_FEATURES = [f for f in pp.FEATURES if f not in CATEGORICAL_FEATURES + ["Total Spend"]]
SPEND_BINS = 40
# Phase 2 single rule found in the training file only (Experiment A).
PHASE2_SPEND_RULE = (500.0, "Phase 2 rule, training file: Total Spend < 500")           # Total Spend has ~68k distinct values in A: use quantile bins
MIN_ROWS_PER_VALUE = 10   # values with fewer sampled rows are shown but not used for steps
MIN_LISTED_SHAP = 0.001   # smaller contributions are not listed as a "largest push" in local_cases.csv


def value_groups(X: pd.DataFrame, feature: str, n_bins: int = SPEND_BINS) -> pd.Series:
    """The grouping used for per-value summaries: each integer value or category
    on its own, and Total Spend in equal-count (quantile) bins."""
    if feature == "Total Spend":
        return pd.qcut(X[feature], q=n_bins, duplicates="drop")
    return X[feature]


def mean_shap_by_value(grouped: pd.DataFrame, X: pd.DataFrame, feature: str) -> pd.DataFrame:
    """Mean SHAP contribution of `feature` at each of its values (or Spend bins)."""
    g = value_groups(X, feature)
    t = grouped[feature].groupby(g, observed=True).agg(["size", "mean", "std"]).reset_index()
    t.columns = ["value", "rows", "mean_shap", "sd_shap"]
    if feature == "Total Spend":
        t["value_low"] = [iv.left for iv in t["value"]]
        t["value_high"] = [iv.right for iv in t["value"]]
        t["value"] = X[feature].groupby(g, observed=True).median().to_numpy()
    else:
        t["value_low"] = t["value_high"] = t["value"]
    t.insert(0, "feature", feature)
    t["sd_shap"] = t["sd_shap"].fillna(0.0)
    return t


def largest_shap_step(table: pd.DataFrame, min_rows: int = MIN_ROWS_PER_VALUE) -> dict:
    """Largest change in mean SHAP contribution between neighbouring values.

    Definition: among values with at least `min_rows` sampled rows, ordered by
    value, the largest absolute difference in mean SHAP between one value and
    the next. Reported with the full range (max minus min of the mean SHAP
    over the same values) so a step can be judged against the whole curve. No
    "share of the effect" is computed: the range and the step are just shown
    side by side. Categorical features have no order, so they get no step.
    """
    feature = table["feature"].iloc[0]
    if feature in CATEGORICAL_FEATURES:
        return {"feature": feature}
    t = table[table["rows"] >= min_rows].sort_values("value").reset_index(drop=True)
    if len(t) < 2:
        return {"feature": feature}
    d = t["mean_shap"].diff().iloc[1:]
    i = int(d.abs().idxmax())
    # step_from / step_to are the two neighbouring values (for Total Spend, the
    # medians of two neighbouring quantile bins); step_boundary is the point
    # between them (for Total Spend, the shared bin edge), so the location of a
    # Total Spend step is only known to within the width of those two bins.
    boundary = (t.loc[i - 1, "value_high"] + t.loc[i, "value_low"]) / 2
    return {"feature": feature, "step_from": t.loc[i - 1, "value"],
            "step_to": t.loc[i, "value"], "step_boundary": boundary,
            "mean_shap_before": t.loc[i - 1, "mean_shap"],
            "mean_shap_after": t.loc[i, "mean_shap"], "shap_step": float(d.loc[i]),
            "shap_range": float(t["mean_shap"].max() - t["mean_shap"].min()),
            "values_used": len(t)}


def interaction_scores(grouped: pd.DataFrame, X: pd.DataFrame, feature: str,
                       n_bins: int = 10) -> pd.DataFrame:
    """Which other feature best explains the spread of `feature`'s SHAP values
    among rows with the *same* value of `feature`.

    If a feature acted alone, rows sharing its value would get the same SHAP
    value. Spread at a fixed value comes from the trees combining it with
    other features. For each other feature, the score is the share of that
    within-value spread explained by the other feature's groups (categories, or
    up to `n_bins` quantile bins). This is a heuristic used to pick a colour
    for the dependence plot, not an estimate of an interaction effect (Stage 4
    covers interactions properly).
    """
    s = grouped[feature]
    resid = s - s.groupby(value_groups(X, feature), observed=True).transform("mean")
    total = float((resid ** 2).sum())
    rows = []
    for other in pp.FEATURES:
        if other == feature:
            continue
        g = (X[other] if other in CATEGORICAL_FEATURES or X[other].nunique() <= n_bins
             else pd.qcut(X[other], q=n_bins, duplicates="drop"))
        within = float(((resid - resid.groupby(g, observed=True).transform("mean")) ** 2).sum())
        rows.append({"feature": feature, "colour_feature": other,
                     "within_value_spread_explained": 1 - within / total if total > 0 else 0.0})
    return (pd.DataFrame(rows).sort_values("within_value_spread_explained", ascending=False,
                                           kind="stable").reset_index(drop=True))


def phase2_reference_steps(dataset: str, root: Path | None = None) -> pd.DataFrame:
    """Each feature's largest churn-rate jump between neighbouring values, as
    measured on *this experiment's own file* in Phase 2 (a data finding)."""
    root = root or PROJECT_ROOT
    t = pd.read_csv(root / "reports" / "statistical_analysis" /
                    f"{dataset}_largest_churn_rate_steps.csv")
    t = t.loc[t.groupby("feature")["jump"].apply(lambda s: s.abs().idxmax())]
    return t.reset_index(drop=True)


# ------------------------------------------------ stage 3: local cases ---

CASE_SHORT = {"false negative": "FN", "false positive": "FP",
              "error at threshold only": "ET",
              "confident churner": "CC", "confident non-churner": "CN",
              "near threshold": "NT"}


def select_cases(proba: np.ndarray, y: np.ndarray, threshold: float, seed: int,
                 n_each: int = 2, confident: float = 0.99) -> pd.DataFrame:
    """Holdout rows to explain one by one.

    * every error at the default 0.5 cut-off (all false negatives and positives);
    * every further error at the experiment's own Phase 3 threshold;
    * `n_each` correctly classified churners with probability >= `confident`
      and non-churners with probability <= 1 - `confident`, drawn at random
      with the seed (many rows qualify; a random draw avoids hand-picking);
    * the `n_each` remaining rows whose probability is closest to the
      experiment's own Phase 3 threshold (ties broken by holdout position).
    Positions refer to the holdout's row order; no IDs are used.
    """
    proba, y = np.asarray(proba), np.asarray(y)
    rng = np.random.default_rng(seed)
    parts = [("false negative", np.flatnonzero((y == 1) & (proba < 0.5))),
             ("false positive", np.flatnonzero((y == 0) & (proba >= 0.5))),
             ("error at threshold only",
              np.flatnonzero(((proba >= threshold) != (y == 1)) & ((proba >= 0.5) == (y == 1))))]
    for name, mask in [("confident churner", (y == 1) & (proba >= confident)),
                       ("confident non-churner", (y == 0) & (proba <= 1 - confident))]:
        pool = np.flatnonzero(mask)
        parts.append((name, np.sort(rng.choice(pool, size=min(n_each, len(pool)),
                                               replace=False))))
    taken = np.concatenate([p for _, p in parts])
    rest = np.setdiff1d(np.arange(len(y)), taken)
    order = np.lexsort((rest, np.abs(proba[rest] - threshold)))
    parts.append(("near threshold", rest[order[:n_each]]))
    rows = []
    for name, pos in parts:
        for k, i in enumerate(pos, start=1):
            rows.append({"case": f"{CASE_SHORT[name]}-{k}", "category": name,
                         "holdout_position": int(i), "actual": int(y[i]),
                         "predicted_probability": float(proba[i]),
                         "predicted_at_0.5": int(proba[i] >= 0.5),
                         "predicted_at_threshold": int(proba[i] >= threshold),
                         "distance_to_threshold": float(abs(proba[i] - threshold))})
    out = pd.DataFrame(rows)
    out["error_at_0.5"] = out["predicted_at_0.5"] != out["actual"]
    out["error_at_threshold"] = out["predicted_at_threshold"] != out["actual"]
    return out


def case_contributions(grouped: pd.DataFrame, X: pd.DataFrame, cases: pd.DataFrame,
                       base: float) -> pd.DataFrame:
    """Long table: one row per case and feature, largest |contribution| first."""
    rows = []
    for c, (_, r) in zip(cases["case"], grouped.iterrows()):
        x = X.loc[r.name]
        for f in grouped.columns:
            rows.append({"case": c, "feature": f, "value": x[f], "shap": r[f]})
    out = pd.DataFrame(rows)
    out["abs_shap"] = out["shap"].abs()
    out = out.sort_values(["case", "abs_shap"], ascending=[True, False], kind="stable")
    out["rank_in_case"] = out.groupby("case").cumcount() + 1
    out["base_value"] = base
    return out.drop(columns="abs_shap").reset_index(drop=True)


# ------------------------------------------------------- stage 3 runner ---

SUPPORT_CALL_GROUPS = [("0-1", 0, 1), ("2", 2, 2), ("3", 3, 3), ("4", 4, 4), ("5", 5, 5),
                       ("6+", 6, 99)]


def _fmt_value(x) -> str:
    if isinstance(x, str):
        return x
    x = float(x)
    return f"{int(x)}" if x.is_integer() else f"{x:.2f}"


def age_by_support_calls(grouped: pd.DataFrame, X: pd.DataFrame, min_rows: int = 1
                         ) -> pd.DataFrame:
    """Mean SHAP contribution of Age at each Age, within Support Calls groups."""
    rows = []
    for name, lo, hi in SUPPORT_CALL_GROUPS:
        m = X["Support Calls"].between(lo, hi)
        t = grouped.loc[m, "Age"].groupby(X.loc[m, "Age"]).agg(["size", "mean"])
        for age, r in t[t["size"] >= min_rows].iterrows():
            rows.append({"support_calls_group": name, "age": int(age), "rows": int(r["size"]),
                         "mean_shap_age": r["mean"]})
    return pd.DataFrame(rows)


def _phase2_rule_flags(X: pd.DataFrame, root: Path) -> pd.DataFrame:
    """Which of the nine Phase 2 training-file rules flag each row.

    Only used for Experiment A: the rules were found in the training file and
    are not applied to the testing file (Experiment B).
    """
    from churn.statistical_analysis import training_rule_masks
    rules = pd.read_csv(root / "reports" / "statistical_analysis" / "rules_found_in_train.csv")
    rules["value"] = [v if not str(v).replace(".", "", 1).isdigit() else float(v)
                      for v in rules["value"]]
    return pd.DataFrame(training_rule_masks(X, rules))


# Phase 2 pair rules from the training file whose two conditions are separate
# (Support Calls >= 2 & Age < 10 x Support Calls is not; it has its own table).
PAIR_RULES = [
    ("Gender = Female & Last Interaction > 15",
     ("Gender", lambda X: X["Gender"] == "Female"),
     ("Last Interaction", lambda X: X["Last Interaction"] > 15)),
    ("Usage Frequency < 10 & Tenure 12-24",
     ("Usage Frequency", lambda X: X["Usage Frequency"] < 10),
     ("Tenure", lambda X: X["Tenure"].between(12, 24))),
    ("Subscription Type = Basic & Tenure <= 5",
     ("Subscription Type", lambda X: X["Subscription Type"] == "Basic"),
     ("Tenure", lambda X: X["Tenure"] <= 5)),
]


def pair_rule_contributions(grouped: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Mean SHAP of each feature in a Phase 2 pair rule, with its own condition
    true or false, split by whether the partner condition holds.

    If the model uses the pair, a feature's contribution inside its own
    condition should differ depending on the partner condition. Descriptive
    only: SHAP values carry interaction effects split between the two features.
    """
    rows = []
    for rule, a, b in PAIR_RULES:
        for (f, own), (g, partner) in [(a, b), (b, a)]:
            m_own, m_partner = own(X), partner(X)
            for own_true in (True, False):
                for partner_true in (True, False):
                    m = (m_own == own_true) & (m_partner == partner_true)
                    rows.append({"rule": rule, "feature": f, "partner": g,
                                 "own_condition": own_true, "partner_condition": partner_true,
                                 "rows": int(m.sum()),
                                 "mean_shap": float(grouped.loc[m, f].mean()) if m.any()
                                 else np.nan})
    return pd.DataFrame(rows)


def _error_bound(err: float) -> str:
    """Smallest power of ten at or above `err`, e.g. 4.4e-15 -> '1e-14'."""
    if err <= 0:
        return "0"
    return f"1e{int(np.ceil(np.log10(err)))}"


def total_spend_near_500(v: "VerifiedExperiment", lo: float = 495, hi: float = 506) -> dict:
    """Where the forest splits Total Spend near 500, and the churn mix around it.

    Phase 2 found "Total Spend < 500" as a training-file rule. This records the
    split thresholds the saved trees actually use in (lo, hi), plus churn rates
    just below, at exactly, and just above 500 in the training portion and the
    holdout (counts only, no row identifiers).
    """
    names = list(transform(v.pipe, v.X_train.iloc[:5]).columns)
    j = names.index("Total Spend")
    thr = np.concatenate([t.tree_.threshold[t.tree_.feature == j] for t in v.model.estimators_])
    near = np.round(thr[(thr > lo) & (thr < hi)], 3)
    vals, cnt = np.unique(near, return_counts=True)
    order = np.argsort(-cnt, kind="stable")[:3]

    def mix(X, y):
        s = X["Total Spend"]
        out = {}
        for name, m in [("499_to_below_500", (s >= 499) & (s < 500)), ("exactly_500", s == 500),
                        ("above_500_to_501", (s > 500) & (s <= 501))]:
            out[name] = {"rows": int(m.sum()), "churners": int(y[m].sum()),
                         "churn_rate": round(float(y[m].mean()), 4) if m.any() else None}
        return out

    return {"trees": len(v.model.estimators_),
            "splits_between": [lo, hi],
            "most_common_split_thresholds": [{"threshold": float(vals[i]), "splits": int(cnt[i])}
                                             for i in order],
            "training_portion": mix(v.X_train, v.y_train),
            "holdout": mix(v.X_holdout, v.y_holdout)}


def run_feature_and_local(cfg: ExplainConfig) -> dict:
    """Stage 3 for one experiment: dependence plots and single-row explanations."""
    from churn import explainability_plots as xp
    from churn.eda import save_figure, set_style
    from churn.experiment import _write_csv, _write_json

    v = load_verified_experiment(cfg)
    label = FILE_LABELS[cfg.dataset]
    tabs, figs = cfg.out_dir / "tables", cfg.out_dir / "figures"
    metrics = _read_json(cfg.phase3_dir / "metrics.json")
    threshold = float(metrics["threshold"])
    set_style()

    # --- feature level: the Stage 2 sample, recomputed and checked against its saved values.
    X, y = stratified_sample(v.X_holdout, v.y_holdout, cfg.n_explain, cfg.seed)
    res = explain(v.pipe, make_explainer(v.pipe, "path_dependent"), X)
    grouped = group_onehot(res.values)
    saved = pd.read_csv(tabs / "shap_values_sample.csv")
    gap = float(np.abs(saved[[f"shap_{f}" for f in pp.FEATURES]].to_numpy()
                       - grouped.to_numpy()).max())
    if gap > 1e-6:
        raise RuntimeError(f"Stage 3 SHAP values differ from the saved Stage 2 values by {gap}")

    reference = phase2_reference_steps(cfg.dataset, PROJECT_ROOT).set_index("feature")
    by_value, steps, colours = [], [], []
    for f in pp.FEATURES:
        t = mean_shap_by_value(grouped, X, f)
        by_value.append(t)
        step = largest_shap_step(t)
        ref = reference.loc[f].to_dict() if f in reference.index else None
        if ref is not None:
            step.update({"phase2_jump_from": ref["from_value"], "phase2_jump_to": ref["to_value"],
                         "phase2_churn_rate_jump": ref["jump"]})
        steps.append(step)
        sc = interaction_scores(grouped, X, f)
        colours.append(sc.head(3).assign(choice=[1, 2, 3][:len(sc.head(3))]))
        save_figure(xp.plot_dependence(
            grouped, X, f, sc.iloc[0]["colour_feature"], t, step, ref,
            rule=PHASE2_SPEND_RULE if (f == "Total Spend" and cfg.dataset == "train") else None,
            title=f"{label}: SHAP dependence, {f} ({len(X):,} holdout rows)", seed=cfg.seed),
            figs / f"dependence_{f.lower().replace(' ', '_')}.png")
    by_value = pd.concat(by_value, ignore_index=True)
    # value = the integer value or category; for Total Spend the bin's median,
    # with the bin edges in value_low / value_high.
    by_value["value"] = [_fmt_value(x) for x in by_value["value"]]
    _write_csv(by_value, tabs / "shap_by_value.csv")
    _write_csv(pd.DataFrame(steps), tabs / "shap_steps.csv")
    _write_csv(pd.concat(colours, ignore_index=True), tabs / "shap_colour_choice.csv")

    age_table = None
    if cfg.dataset == "train":     # the Age x Support Calls pair rule was found in this file only
        age_table = age_by_support_calls(grouped, X)
        _write_csv(age_table, tabs / "shap_age_by_support_calls.csv")
        _write_csv(pair_rule_contributions(grouped, X), tabs / "shap_pair_rule_contributions.csv")
        save_figure(xp.plot_age_by_support_calls(
            grouped, X, SUPPORT_CALL_GROUPS,
            f"{label}: SHAP contribution of Age, split by Support Calls "
            f"({len(X):,} holdout rows)\nmodel explanation, not churn rates", seed=cfg.seed),
            figs / "dependence_age_by_support_calls.png")

    # --- local cases from the whole holdout.
    proba = mt.churn_proba(v.pipe, v.X_holdout)
    yh = v.y_holdout.to_numpy()
    cases = select_cases(proba, yh, threshold, cfg.seed)
    p3 = pd.read_csv(cfg.phase3_dir / "tables" / "holdout_metrics.csv").set_index("model")
    at05, atthr = p3.loc[v.model_name], p3.loc[f"{v.model_name}@{threshold:.2f}"]
    n_fn = int(((yh == 1) & (proba < 0.5)).sum())
    n_fp = int(((yh == 0) & (proba >= 0.5)).sum())
    err_thr = int(((proba >= threshold) != (yh == 1)).sum())
    checks = {
        "fn_fp_at_0.5": [n_fn, n_fp],
        "phase3_fn_fp_at_0.5": [int(at05["fn"]), int(at05["fp"])],
        "errors_at_threshold": err_thr,
        "phase3_errors_at_threshold": int(atthr["fn"] + atthr["fp"]),
        "every_error_selected": bool(cases["error_at_0.5"].sum() == n_fn + n_fp and
                                     (cases["error_at_0.5"] | cases["error_at_threshold"]).sum()
                                     >= err_thr),
    }
    if (checks["fn_fp_at_0.5"] != checks["phase3_fn_fp_at_0.5"]
            or checks["errors_at_threshold"] != checks["phase3_errors_at_threshold"]
            or not checks["every_error_selected"]):
        raise ModelArtefactError(f"Selected cases don't match the Phase 3 holdout results: {checks}")

    Xc = v.X_holdout.iloc[cases["holdout_position"].to_numpy()]
    rc = explain(v.pipe, make_explainer(v.pipe, "path_dependent"), Xc)
    gc = group_onehot(rc.values)
    rounded_gap = float(np.abs(rc.base_value + gc.sum(axis=1).to_numpy()
                               - cases["predicted_probability"].to_numpy()).max())
    if rounded_gap > ADDITIVITY_TOL:
        raise AdditivityError(f"Waterfalls miss the saved predictions by {rounded_gap:.1e}")
    contrib = case_contributions(gc, Xc, cases, rc.base_value)

    cases = cases.copy()
    cases.insert(0, "experiment", cfg.key.upper())
    cases["base_value"] = rc.base_value
    cases["sum_of_shap"] = gc.sum(axis=1).to_numpy()
    cases["additivity_error"] = np.abs(cases["base_value"] + cases["sum_of_shap"]
                                       - rc.proba)
    for sign, name in [(1, "largest_push_up"), (-1, "largest_push_down")]:
        cases[name] = [", ".join(f"{f} ({gc.iloc[i][f]:+.3f})" for f in
                                 (sign * gc.iloc[i]).sort_values(ascending=False).index[:2]
                                 if sign * gc.iloc[i][f] >= MIN_LISTED_SHAP) or "none"
                       for i in range(len(gc))]
    if cfg.dataset == "train":
        flags = _phase2_rule_flags(Xc, PROJECT_ROOT)
        cases["phase2_training_rules_flagging_row"] = [
            "; ".join(flags.columns[flags.iloc[i].to_numpy()]) or "none" for i in range(len(flags))]
    feature_values = Xc.reset_index(drop=True)
    cases = pd.concat([cases.reset_index(drop=True), feature_values], axis=1)
    _write_csv(cases.drop(columns=["holdout_position"]), tabs / "local_cases.csv")
    _write_csv(contrib, tabs / "local_contributions.csv")

    for i, r in cases.iterrows():
        outcome = "churned" if r["actual"] else "stayed"
        title = (f"{label}, case {cfg.key.upper()}-{r['case']} ({r['category']}): actually "
                 f"{outcome}, predicted {r['predicted_probability']:.3f}\n"
                 f"(cut-offs: 0.5 and the Phase 3 threshold {threshold:.2f})")
        save_figure(xp.plot_waterfall(gc.iloc[i], Xc.iloc[i], rc.base_value, title,
                                      threshold=threshold),
                    figs / f"waterfall_{r['case'].lower()}.png")

    summary = {
        "experiment": cfg.name, "label": label, "model": v.model_name,
        "threshold": threshold, "sample_rows": len(X),
        "stage2_values_reproduced_max_gap": f"{gap:.1e}",
        "dependence_colour_rule": "colour feature = the one explaining most of the "
                                  "within-value spread of the SHAP values (heuristic)",
        "min_rows_per_value_for_steps": MIN_ROWS_PER_VALUE,
        "total_spend_bins": SPEND_BINS,
        "case_selection": {"errors": "all at 0.5 plus any further error at the threshold",
                           "confident": ">= 0.99 (churners) / <= 0.01 (non-churners), 2 each, "
                                        "random with the seed",
                           "near_threshold": "2 rows closest to the threshold"},
        "case_counts": cases["category"].value_counts().to_dict(),
        "near_threshold_distance": cases.loc[cases["category"] == "near threshold",
                                             "distance_to_threshold"].tolist(),
        "phase3_checks": checks,
        # Rounded up to a power of ten: the exact value moves by ~1e-16 between
        # runs (multi-threaded forest prediction), the bound does not.
        "max_additivity_error_cases": _error_bound(float(cases["additivity_error"].max())),
        "max_gap_to_saved_predictions": f"{rounded_gap:.1e}",
        "total_spend_near_500": total_spend_near_500(v),
    }
    _write_json(summary, cfg.out_dir / "local_summary.json")
    return summary
