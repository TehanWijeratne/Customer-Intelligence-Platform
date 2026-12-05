"""Metrics, calibration, threshold choice, feature importance and charts.

Nothing here fits a model. Functions take true labels and predicted churn
probabilities (or an already fitted pipeline) and describe them.

Where the inputs come from matters, and the callers in churn.experiment keep
it strict:
- thresholds are chosen from *out-of-fold* probabilities on the training
  portion, never from the holdout;
- the holdout is scored once, after the final model has been chosen.
"""

from __future__ import annotations

import copy

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
    classification_report, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve)

from churn.eda import CHURN_COLORS  # noqa: E402

THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


# ---------------------------------------------------------------- metrics ---

def threshold_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """Every metric for one set of predictions.

    Threshold-free metrics (ROC-AUC, PR-AUC, Brier) use the probabilities;
    the rest use the 0/1 labels you get by cutting at `threshold`.
    """
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    two_classes = len(np.unique(y_true)) == 2
    return {
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "churn_rate": float(y_true.mean()),
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba) if two_classes else float("nan"),
        "average_precision": average_precision_score(y_true, proba) if two_classes else float("nan"),
        "brier": brier_score_loss(y_true, proba),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def classification_report_table(y_true, proba, threshold: float = 0.5) -> pd.DataFrame:
    pred = (np.asarray(proba) >= threshold).astype(int)
    rep = classification_report(y_true, pred, labels=[0, 1], target_names=["stayed", "churned"],
                                output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T.rename_axis("class").reset_index()


# ------------------------------------------------------------ calibration ---

def calibration_table(y_true, proba, n_bins: int = 10) -> pd.DataFrame:
    """Equal-width probability bins: mean predicted probability against the
    observed churn rate in each bin. A calibrated model has the two equal."""
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    bins = np.clip(np.digitize(proba, edges[1:-1], right=False), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            rows.append({"bin": b, "lower": edges[b], "upper": edges[b + 1], "n": int(m.sum()),
                         "mean_predicted": float(proba[m].mean()),
                         "observed_rate": float(y_true[m].mean())})
    return pd.DataFrame(rows)


def expected_calibration_error(table: pd.DataFrame) -> float:
    """Weighted mean |predicted - observed| over the bins (ECE)."""
    w = table["n"] / table["n"].sum()
    return float((w * (table["mean_predicted"] - table["observed_rate"]).abs()).sum())


# -------------------------------------------------------------- threshold ---

def threshold_curve(y_true, proba, grid=THRESHOLD_GRID) -> pd.DataFrame:
    """Precision, recall, F1 and balanced accuracy at each candidate cut-off."""
    rows = []
    for t in grid:
        m = threshold_metrics(y_true, proba, t)
        rows.append({k: m[k] for k in ("threshold", "precision", "recall", "f1",
                                       "balanced_accuracy", "accuracy")})
    return pd.DataFrame(rows)


def best_threshold(curve: pd.DataFrame, metric: str = "f1") -> float:
    """Cut-off with the highest `metric`. Ties go to the threshold closest
    to 0.5, so the default is kept unless another value is strictly better."""
    best = curve[metric].max()
    tied = curve[np.isclose(curve[metric], best, rtol=0, atol=1e-12)]
    return float(tied.loc[(tied["threshold"] - 0.5).abs().idxmin(), "threshold"])


# ----------------------------------------------------- feature importance ---

def transformed_feature_names(pipe) -> list[str]:
    return list(pipe.named_steps["preprocess"].named_steps["columns"].get_feature_names_out())


def lr_coefficients(pipe) -> pd.DataFrame:
    """Logistic regression coefficients on the *scaled* features: the change
    in log-odds of churn for a one-SD increase (numeric) or for being in that
    category (one-hot). These describe the fitted model, not causes."""
    model = pipe.named_steps["model"]
    coef = model.coef_.ravel()
    out = pd.DataFrame({"feature": transformed_feature_names(pipe), "coefficient": coef,
                        "odds_ratio": np.exp(coef)})
    out["abs_coefficient"] = out["coefficient"].abs()
    return out.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)


def model_importances(pipe) -> pd.DataFrame | None:
    """Built-in importances of tree models (impurity decrease for
    scikit-learn trees, gain for XGBoost). None if the model has none."""
    model = pipe.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        return None
    try:
        imp = model.feature_importances_
    except (AttributeError, ValueError):  # e.g. HistGradientBoosting
        return None
    out = pd.DataFrame({"feature": transformed_feature_names(pipe), "importance": imp})
    return out.sort_values("importance", ascending=False).reset_index(drop=True)


def permutation_importance_table(pipe, X: pd.DataFrame, y, seed: int, n_repeats: int = 5,
                                 scoring: str = "average_precision",
                                 max_rows: int | None = 20_000) -> pd.DataFrame:
    """Drop in `scoring` when one *original* column is shuffled.

    Permuting raw columns (before one-hot encoding) keeps each categorical
    feature as one unit. A fixed, seeded subsample keeps the cost down on
    the large training file.

    The model is scored on a copy with n_jobs=1. A random forest predicting
    with several threads adds up its trees in whatever order the threads
    finish, so its probabilities can change by about 1e-16 between runs.
    That is enough to flip the 6th decimal of an importance that is close
    to zero. One thread makes the result exactly repeatable.
    """
    pipe = copy.deepcopy(pipe)
    model = pipe.named_steps["model"]
    if "n_jobs" in model.get_params():
        model.set_params(n_jobs=1)
    y = pd.Series(np.asarray(y), index=X.index)
    if max_rows is not None and len(X) > max_rows:
        idx = X.sample(n=max_rows, random_state=seed).index
        X, y = X.loc[idx], y.loc[idx]
    res = permutation_importance(pipe, X, y, scoring=scoring, n_repeats=n_repeats,
                                 random_state=seed, n_jobs=1)
    out = pd.DataFrame({"feature": list(X.columns), "importance_mean": res.importances_mean,
                        "importance_sd": res.importances_std})
    return out.sort_values("importance_mean", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------ plots ---

MODEL_COLORS = {
    "dummy_majority": "#9E9E9E", "logistic_regression": "#4C72B0",
    "decision_tree": "#8C613C", "random_forest": "#55A868",
    "hist_gradient_boosting": "#C44E52", "xgboost": "#8172B3",
}


def _color(name: str) -> str:
    base = name.removesuffix("_tuned")
    return MODEL_COLORS.get(base, "#333333")


def plot_cv_train_val(summary: pd.DataFrame, metric: str, title: str) -> plt.Figure:
    """Training vs validation score per model; the gap shows overfitting."""
    s = summary.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(s) + 1.4))
    y = np.arange(len(s))
    ax.barh(y + 0.2, s[f"train_{metric}_mean"], 0.38, color="#BBBBBB", label="training folds")
    ax.barh(y - 0.2, s[f"val_{metric}_mean"], 0.38, xerr=s[f"val_{metric}_sd"],
            color=[_color(m) for m in s["model"]], label="validation folds (mean ± SD)")
    for i, v in enumerate(s[f"val_{metric}_mean"]):
        ax.text(v + 0.005, i - 0.2, f"{v:.3f}", va="center", fontsize=8)
    ax.set_yticks(y, s["model"])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel(metric.replace("_", " "))
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8, frameon=False)
    return fig


def plot_roc_pr(curves: dict[str, tuple], title: str) -> plt.Figure:
    """ROC and precision-recall curves. curves = {name: (y_true, proba)}."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    base = None
    for name, (yt, p) in curves.items():
        fpr, tpr, _ = roc_curve(yt, p)
        prec, rec, _ = precision_recall_curve(yt, p)
        a1.plot(fpr, tpr, color=_color(name), label=f"{name} ({roc_auc_score(yt, p):.3f})")
        if name != "dummy_majority":  # a constant score gives no PR curve, only its end points
            a2.plot(rec, prec, color=_color(name),
                    label=f"{name} ({average_precision_score(yt, p):.3f})")
        base = float(np.mean(yt))
    a1.plot([0, 1], [0, 1], ls="--", color="grey", lw=0.8)
    a1.set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC")
    if base is not None:
        a2.axhline(base, ls="--", color="grey", lw=0.8,
                   label=f"churn rate = dummy ({base:.3f})")
    a2.set(xlabel="Recall", ylabel="Precision", title="Precision-recall", ylim=(0, 1.02))
    a1.legend(fontsize=7, loc="lower right")
    a2.legend(fontsize=7, loc="lower left")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_calibration(tables: dict[str, pd.DataFrame], title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.4, 5))
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=0.8, label="perfect calibration")
    for name, t in tables.items():
        ece = expected_calibration_error(t)
        ax.plot(t["mean_predicted"], t["observed_rate"], color=_color(name), lw=1,
                label=f"{name} (ECE {ece:.3f})")
        # Marker area grows with the bin's row count, so near-empty bins look small.
        share = t["n"] / t["n"].sum()
        ax.scatter(t["mean_predicted"], t["observed_rate"], s=8 + 300 * np.sqrt(share),
                   color=_color(name), alpha=0.8, zorder=3)
    ax.set(xlabel="Mean predicted churn probability", ylabel="Observed churn rate",
           xlim=(0, 1), ylim=(0, 1.02), title=title)
    ax.text(0.98, 0.02, "marker size = rows in bin", ha="right", va="bottom",
            fontsize=7, color="grey", transform=ax.transAxes)
    ax.legend(fontsize=7, loc="upper left")
    return fig


def plot_confusion(matrices: dict[str, dict], title: str) -> plt.Figure:
    """matrices = {label: threshold_metrics(...) dict}. Shows counts and the
    share of each true class (row percentages)."""
    n = len(matrices)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.4))
    axes = np.atleast_1d(axes)
    for ax, (label, m) in zip(axes, matrices.items()):
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n({share[i, j]:.1%})", ha="center", va="center",
                        fontsize=9, color="white" if share[i, j] > 0.6 else "black")
        ax.set_xticks([0, 1], ["stayed", "churned"])
        ax.set_yticks([0, 1], ["stayed", "churned"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(label, fontsize=9)
        ax.grid(False)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_threshold_curve(curve: pd.DataFrame, chosen: float, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for col, color in [("precision", CHURN_COLORS[0]), ("recall", CHURN_COLORS[1]),
                       ("f1", "#55A868"), ("balanced_accuracy", "#8172B3")]:
        ax.plot(curve["threshold"], curve[col], label=col.replace("_", " "), color=color)
    ax.axvline(0.5, color="grey", ls=":", lw=1, label="default 0.5")
    ax.axvline(chosen, color="black", ls="--", lw=1, label=f"chosen {chosen:.2f}")
    lowest = float(curve[["precision", "recall", "f1", "balanced_accuracy"]].min().min())
    # Zoom in when every curve is near 1, otherwise the lines sit on top of each other.
    zoomed = lowest >= 0.9
    pad = 1 - lowest
    ylim = (lowest - 0.2 * pad - 1e-4, 1 + 0.1 * pad + 1e-4) if zoomed else (0, 1.02)
    note = "\n(y-axis zoomed: all scores near 1)" if zoomed else ""
    ax.set(xlabel="Threshold on churn probability", ylabel="Score", ylim=ylim,
           title=title + note)
    ax.legend(fontsize=8, loc="lower center", ncol=3)
    return fig


def plot_importance(table: pd.DataFrame, value: str, title: str, err: str | None = None,
                    top: int = 15) -> plt.Figure:
    t = table.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(t) + 1.2))
    vals = t[value]
    colors = ["#C44E52" if v < 0 else "#4C72B0" for v in vals]
    ax.barh(t["feature"], vals, xerr=t[err] if err else None, color=colors)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel(value.replace("_", " "))
    ax.set_title(title)
    return fig
