"""Side-by-side comparison of Experiment A and Experiment B.

This module only *reads* the saved outputs of the two experiments. It fits
nothing and scores no model on the other experiment's data: A's model is
never applied to B's rows or the other way round (Option C). The comparison
is between two separate studies: how well each one worked inside its own
file, and whether the two files lead to the same model behaviour.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from churn.data import CATEGORICAL_FEATURES, PROJECT_ROOT  # noqa: E402

MODELS_DIR = PROJECT_ROOT / "reports" / "models"
EXP_COLORS = {"A": "#2A9D8F", "B": "#8E5EA2"}   # same as the Phase 2 dataset colours


def load_experiment(key: str, root: Path = MODELS_DIR) -> dict:
    d = root / f"experiment_{key}"
    if not (d / "metrics.json").exists():
        raise FileNotFoundError(f"{d} has no results; run scripts/run_experiment_{key}.py first.")
    t = d / "tables"
    read = lambda name: json.loads((d / name).read_text(encoding="utf-8"))  # noqa: E731
    out = {"key": key.upper(), "metrics": read("metrics.json"), "selection": read("selection.json"),
           "spend": read("spend_decision.json"), "leakage": read("leakage_checks.json"),
           "config": read("config.json"),
           "cv_summary": pd.read_csv(t / "cv_summary.csv"),
           "holdout": pd.read_csv(t / "holdout_metrics.csv"),
           "cv_vs_holdout": pd.read_csv(t / "cv_vs_holdout.csv"),
           "split": pd.read_csv(t / "split_summary.csv"),
           "lr_coef": pd.read_csv(t / "importance_lr_coefficients.csv")}
    final = out["metrics"]["final_model"]
    out["perm_lr"] = pd.read_csv(t / "importance_permutation_logistic_regression.csv")
    out["perm_final"] = pd.read_csv(t / f"importance_permutation_{final}.csv")
    return out


def headline_table(exps: list[dict]) -> pd.DataFrame:
    """One row per experiment x model (dummy, LR, final at 0.5, final at its
    CV-chosen threshold): CV validation mean and holdout score."""
    rows = []
    for e in exps:
        final, thr = e["metrics"]["final_model"], e["metrics"]["threshold"]
        cv = e["cv_summary"].set_index("model")
        ho = e["holdout"].set_index("model")
        for label, cv_name, ho_name in [("dummy_majority", "dummy_majority", "dummy_majority"),
                                        ("logistic_regression", "logistic_regression",
                                         "logistic_regression"),
                                        (f"final: {final}", final, final),
                                        (f"final @ {thr:.2f}", None, f"{final}@{thr:.2f}")]:
            r = {"experiment": e["key"], "model": label,
                 "holdout_rows": int(ho.loc[ho_name, "n"]),
                 "churn_rate": ho.loc[ho_name, "churn_rate"]}
            for m in ("average_precision", "roc_auc", "f1", "precision", "recall",
                      "balanced_accuracy", "accuracy"):
                r[f"cv_{m}"] = cv.loc[cv_name, f"val_{m}_mean"] if cv_name else np.nan
                r[f"holdout_{m}"] = ho.loc[ho_name, m]
            r["holdout_brier"] = ho.loc[ho_name, "brier"]
            r["holdout_fp"] = int(ho.loc[ho_name, "fp"])
            r["holdout_fn"] = int(ho.loc[ho_name, "fn"])
            rows.append(r)
    return pd.DataFrame(rows)


def overfitting_table(exps: list[dict]) -> pd.DataFrame:
    """Training-fold minus validation-fold score for every model (CV)."""
    rows = []
    for e in exps:
        for _, r in e["cv_summary"].iterrows():
            rows.append({"experiment": e["key"], "model": r["model"],
                         "train_pr_auc": r["train_average_precision_mean"],
                         "val_pr_auc": r["val_average_precision_mean"],
                         "gap_pr_auc": r["gap_average_precision"],
                         "train_f1": r["train_f1_mean"], "val_f1": r["val_f1_mean"],
                         "gap_f1": r["train_f1_mean"] - r["val_f1_mean"]})
    return pd.DataFrame(rows)


NEAR_ZERO = 0.05  # |coefficient| below this is treated as "no association" in the comparison


def centre_categorical(coef: pd.DataFrame) -> pd.DataFrame:
    """Centre the one-hot coefficients within each categorical feature.

    All levels of a categorical feature are one-hot encoded and the model
    has an intercept, so only the *differences* between a feature's levels
    are meaningful; the sign of a single level's raw coefficient can change
    with the regularisation alone. Subtracting the feature's mean coefficient
    keeps the differences and removes that arbitrary shift.
    """
    out = coef.copy()
    for cat in CATEGORICAL_FEATURES:
        rows = out["feature"].str.startswith(f"{cat}_")
        out.loc[rows, "coefficient"] -= out.loc[rows, "coefficient"].mean()
    return out


def coefficient_table(a: dict, b: dict) -> pd.DataFrame:
    """LR coefficients side by side (categorical levels centred), with how
    each one changes between the experiments."""
    m = centre_categorical(a["lr_coef"])[["feature", "coefficient"]].merge(
        centre_categorical(b["lr_coef"])[["feature", "coefficient"]], on="feature",
        suffixes=("_a", "_b"))
    small_a = m["coefficient_a"].abs() < NEAR_ZERO
    small_b = m["coefficient_b"].abs() < NEAR_ZERO
    flip = (np.sign(m["coefficient_a"]) != np.sign(m["coefficient_b"])) & ~small_a & ~small_b
    m["sign_flip"] = flip
    m["change"] = np.select([flip, small_a & small_b, small_a | small_b],
                            ["sign flips", "near zero in both", "near zero in one file"],
                            default="same sign")
    m["difference_b_minus_a"] = m["coefficient_b"] - m["coefficient_a"]
    return m.sort_values("difference_b_minus_a", key=np.abs, ascending=False).reset_index(drop=True)


def importance_table(a: dict, b: dict, which: str) -> pd.DataFrame:
    """Permutation importance in each experiment, with ranks and each
    feature's share of the total positive importance (so the two
    experiments are on a comparable scale)."""
    cols = ["feature", "importance_mean", "importance_sd"]
    m = a[which][cols].merge(b[which][cols], on="feature", suffixes=("_a", "_b"))
    for s in ("a", "b"):
        pos = m[f"importance_mean_{s}"].clip(lower=0)
        m[f"share_{s}"] = pos / pos.sum() if pos.sum() > 0 else 0.0
        m[f"rank_{s}"] = m[f"importance_mean_{s}"].rank(ascending=False, method="min").astype(int)
    return m.sort_values("share_a", ascending=False).reset_index(drop=True)


def rank_agreement(table: pd.DataFrame) -> dict:
    rho = spearmanr(table["importance_mean_a"], table["importance_mean_b"]).statistic
    top3_a = set(table.nsmallest(3, "rank_a")["feature"])
    top3_b = set(table.nsmallest(3, "rank_b")["feature"])
    return {"spearman_rho": float(rho), "top3_a": sorted(top3_a), "top3_b": sorted(top3_b),
            "top3_overlap": len(top3_a & top3_b)}


# ------------------------------------------------------------------ plots ---

def plot_headline(head: pd.DataFrame, metrics=("average_precision", "roc_auc", "f1",
                                                "balanced_accuracy")) -> plt.Figure:
    """Holdout scores of LR and the final model in each experiment, with the
    dummy as a floor line."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.6 * len(metrics), 3.8), sharey=True)
    for ax, m in zip(axes, metrics):
        for i, exp in enumerate(["A", "B"]):
            h = head[head["experiment"] == exp].reset_index(drop=True)
            lr = h.loc[h["model"] == "logistic_regression", f"holdout_{m}"].iloc[0]
            fin = h.loc[h["model"].str.startswith("final: "), f"holdout_{m}"].iloc[0]
            dum = h.loc[h["model"] == "dummy_majority", f"holdout_{m}"].iloc[0]
            x = np.array([0, 1]) + i * 2.6
            ax.bar(x[0], lr, color=EXP_COLORS[exp], alpha=0.5, width=0.85)
            ax.bar(x[1], fin, color=EXP_COLORS[exp], width=0.85)
            ax.hlines(dum, x[0] - 0.45, x[1] + 0.45, colors="grey", linestyles="--", lw=1)
            for xi, v in zip(x, [lr, fin]):
                ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=7)
        ax.set_xticks([0, 1, 2.6, 3.6], ["A: LR", "A: final", "B: LR", "B: final"], fontsize=8)
        ax.set_ylim(0, 1.08)
        ax.grid(axis="x", visible=False)   # vertical grid lines would cut through the bars
        ax.set_title(m.replace("_", " "))
    axes[0].set_ylabel("Holdout score (each experiment's own holdout)")
    fig.suptitle("Experiment A vs B: holdout scores (dashed line = majority-class dummy)",
                 fontweight="bold")
    fig.tight_layout()
    return fig


def plot_coefficients(coef: pd.DataFrame) -> plt.Figure:
    c = coef.sort_values("coefficient_a")
    y = np.arange(len(c))
    fig, ax = plt.subplots(figsize=(7.5, 0.36 * len(c) + 1.4))
    ax.barh(y + 0.2, c["coefficient_a"], 0.4, color=EXP_COLORS["A"], label="Experiment A")
    ax.barh(y - 0.2, c["coefficient_b"], 0.4, color=EXP_COLORS["B"], label="Experiment B")
    marks = {"sign flips": "  [sign flips]", "near zero in one file": "  [~0 in one file]"}
    labels = [f + marks.get(ch, "") for f, ch in zip(c["feature"], c["change"])]
    ax.set_yticks(y, labels, fontsize=8)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("Logistic regression coefficient (log-odds per SD; categories centred)")
    ax.set_title("Logistic regression coefficients, A vs B\n(associations inside each file; "
                 "not causal)")
    ax.legend(fontsize=8, loc="lower right")
    return fig


def plot_importance_shares(table: pd.DataFrame, title: str) -> plt.Figure:
    t = table.sort_values("share_a")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(7, 0.4 * len(t) + 1.4))
    ax.barh(y + 0.2, t["share_a"], 0.4, color=EXP_COLORS["A"], label="Experiment A")
    ax.barh(y - 0.2, t["share_b"], 0.4, color=EXP_COLORS["B"], label="Experiment B")
    ax.set_yticks(y, t["feature"], fontsize=8)
    ax.set_xlabel("Share of total permutation importance (holdout PR-AUC drop)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    return fig


def plot_gaps(gaps: pd.DataFrame) -> plt.Figure:
    g = gaps[gaps["model"] != "dummy_majority"]
    models = list(dict.fromkeys(g["model"]))
    y = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(7.5, 0.4 * len(models) + 1.4))
    for i, exp in enumerate(["A", "B"]):
        v = g[g["experiment"] == exp].set_index("model").reindex(models)["gap_f1"]
        ax.barh(y + (-0.2 if i == 0 else 0.2), v, 0.4, color=EXP_COLORS[exp],
                label=f"Experiment {exp}")
    ax.set_yticks(y, models, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("F1 on training folds minus F1 on validation folds (CV)")
    ax.set_title("Overfitting check: training-validation gap in F1\n"
                 f"(largest gap {g['gap_f1'].max():.4f}; note the small scale)")
    ax.legend(fontsize=8, loc="lower right")
    return fig
