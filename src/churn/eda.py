"""Exploratory data analysis: summary tables and charts.

Plot functions take a dict {"train": df, "test": df} (or a single df) and
return a matplotlib Figure. Saving is done by `save_figure`, so the functions
can also be used in notebooks. Nothing here changes the input data.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from churn.data import DATASET_LABELS  # noqa: E402
from churn.statistical_analysis import rate_table  # noqa: E402

CHURN_COLORS = {0: "#4C72B0", 1: "#DD8452"}       # stayed = blue, churned = orange
CHURN_NAMES = {0: "Stayed (0)", 1: "Churned (1)"}
DATASET_COLORS = {"train": "#2A9D8F", "test": "#8E5EA2"}

# Order used for the ordinal encoding in correlation analysis. Contract order
# follows contract length; the plan order is my assumption from the names.
ORDINAL_MAPS = {
    "Contract Length": {"Monthly": 0, "Quarterly": 1, "Annual": 2},
    "Subscription Type": {"Basic": 0, "Standard": 1, "Premium": 2},
    "Gender": {"Female": 0, "Male": 1},
}
CATEGORY_ORDER = {k: list(v) for k, v in ORDINAL_MAPS.items()}


def set_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 130,
                         "axes.titleweight": "bold", "axes.titlesize": 11})


def save_figure(fig: plt.Figure, path: Path) -> None:
    """Save as PNG without a timestamp, so reruns give identical files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def _grid(n: int, ncols: int = 4, size: tuple[float, float] = (4.2, 3.2)):
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(size[0] * ncols, size[1] * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, axes


def _err(est, low, high) -> list:
    """Error-bar lengths for matplotlib, clipped at 0 (a Wilson bound can sit a
    rounding error past the estimate when the rate is exactly 0 or 1)."""
    est, low, high = (np.asarray(v, float) for v in (est, low, high))
    return [np.clip(est - low, 0, None), np.clip(high - est, 0, None)]


def _is_discrete(s: pd.Series, max_unique: int = 61) -> bool:
    return pd.api.types.is_integer_dtype(s) and s.nunique() <= max_unique


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def summary_by_target(df: pd.DataFrame, numeric: list[str], target: str) -> pd.DataFrame:
    """Mean, median, std, min and max of each numeric feature per churn class."""
    out = df.groupby(target)[numeric].agg(["mean", "median", "std", "min", "max"])
    out = out.T.unstack(level=1)
    out.columns = [f"{stat}_churn_{cls}" for cls, stat in out.columns]
    return out.rename_axis("feature").reset_index()


def encode_for_correlation(df: pd.DataFrame, numeric: list[str], categorical: list[str],
                           target: str) -> pd.DataFrame:
    """Numeric features, ordinal-coded categoricals and the target."""
    out = df[numeric + [target]].copy()
    for c in categorical:
        unknown = set(df[c].unique()) - set(ORDINAL_MAPS[c])
        if unknown:
            raise ValueError(f"No ordinal code for {c} values {unknown}")
        out[c] = df[c].map(ORDINAL_MAPS[c])
    return out[numeric + categorical + [target]]


def spearman_matrix(df: pd.DataFrame, numeric: list[str], categorical: list[str],
                    target: str) -> pd.DataFrame:
    return encode_for_correlation(df, numeric, categorical, target).corr(method="spearman")


def vif_table(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Variance inflation factor for each column.

    VIF_i = 1 / (1 - R^2_i), where R^2_i comes from regressing column i on the
    others. It equals the i-th diagonal element of the inverse correlation
    matrix, which is how it is computed here. VIF near 1 means no overlap with
    other features; above about 5 is usually treated as a concern.
    """
    corr = df[columns].corr().to_numpy()
    vif = np.diag(np.linalg.inv(corr))
    return pd.DataFrame({"feature": columns, "vif": vif})


def iqr_outlier_counts(df: pd.DataFrame, numeric: list[str]) -> pd.DataFrame:
    """Rows outside 1.5 x IQR per feature (a flag for unusual values only)."""
    rows = []
    for f in numeric:
        q1, q3 = df[f].quantile([0.25, 0.75])
        iqr = q3 - q1
        n_out = int(((df[f] < q1 - 1.5 * iqr) | (df[f] > q3 + 1.5 * iqr)).sum())
        rows.append({"feature": f, "q1": q1, "q3": q3, "lower_fence": q1 - 1.5 * iqr,
                     "upper_fence": q3 + 1.5 * iqr, "outliers": n_out,
                     "min": df[f].min(), "max": df[f].max()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Single-dataset charts
# ---------------------------------------------------------------------------

def plot_target_distribution(data: dict[str, pd.DataFrame], target: str) -> plt.Figure:
    fig, axes = plt.subplots(1, len(data), figsize=(5 * len(data), 3.6), sharey=True)
    for ax, (name, df) in zip(np.atleast_1d(axes), data.items()):
        counts = df[target].value_counts().sort_index()
        bars = ax.bar([CHURN_NAMES[i] for i in counts.index], counts.values,
                      color=[CHURN_COLORS[i] for i in counts.index])
        for b, v in zip(bars, counts.values):
            ax.annotate(f"{v:,}\n({v / counts.sum():.1%})", (b.get_x() + b.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=9)
        ax.set_title(f"{DATASET_LABELS[name]}\nn = {len(df):,}")
        ax.set_ylabel("Customers")
        ax.margins(y=0.2)
    fig.suptitle("Churn class balance", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_numeric_histograms(df: pd.DataFrame, numeric: list[str], target: str,
                            title: str) -> plt.Figure:
    """Histogram per feature split by churn, normalised within each class so
    the shapes can be compared even though the classes differ in size."""
    fig, axes = _grid(len(numeric))
    for ax, f in zip(axes, numeric):
        discrete = _is_discrete(df[f])
        sns.histplot(data=df, x=f, hue=target, ax=ax, stat="density", common_norm=False,
                     discrete=discrete, bins=None if discrete else 40, element="step",
                     palette=CHURN_COLORS, kde=not discrete, legend=ax is axes[0])
        ax.set_title(f)
        ax.set_xlabel("")
    if axes[0].get_legend() is not None:
        axes[0].get_legend().set_title("Churn")
    fig.suptitle(f"{title}: numeric feature distributions by churn (density within class)",
                 fontweight="bold")
    fig.tight_layout()
    return fig


def plot_numeric_boxplots(df: pd.DataFrame, numeric: list[str], target: str,
                          title: str, kind: str = "box") -> plt.Figure:
    fig, axes = _grid(len(numeric), size=(3.6, 3.2))
    for ax, f in zip(axes, numeric):
        if kind == "violin":
            sns.violinplot(data=df, x=target, y=f, hue=target, ax=ax, palette=CHURN_COLORS,
                           cut=0, inner="quartile", legend=False, density_norm="width")
        else:
            sns.boxplot(data=df, x=target, y=f, hue=target, ax=ax, palette=CHURN_COLORS,
                        legend=False, fliersize=1)
        ax.set_title(f)
        ax.set_xlabel("Churn (0 = stayed, 1 = churned)")
        ax.set_ylabel("")
    label = "Violin plots (lines = quartiles)" if kind == "violin" else "Box plots"
    fig.suptitle(f"{title}: {label} by churn", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_categorical(df: pd.DataFrame, categorical: list[str], target: str,
                     title: str) -> plt.Figure:
    """Top row: counts by churn. Bottom row: churn rate with 95% Wilson CI."""
    fig, axes = plt.subplots(2, len(categorical), figsize=(4.6 * len(categorical), 7))
    for i, f in enumerate(categorical):
        order = CATEGORY_ORDER.get(f, sorted(df[f].unique()))
        sns.countplot(data=df, x=f, hue=target, order=order, ax=axes[0, i],
                      palette=CHURN_COLORS, legend=i == 0)
        axes[0, i].set_title(f"{f}: customers")
        axes[0, i].set_xlabel("")
        t = rate_table(df, f, target).set_index(f).loc[order]
        axes[1, i].bar(order, t["rate"], color="#DD8452")
        axes[1, i].errorbar(order, t["rate"], yerr=_err(t["rate"], t["ci_low"], t["ci_high"]), fmt="none", color="black", capsize=4)
        for x, r in zip(order, t["rate"]):
            axes[1, i].annotate(f"{r:.1%}", (x, r), ha="center", va="bottom",
                                xytext=(0, 6), textcoords="offset points", fontsize=9)
        axes[1, i].set_ylim(0, 1.1)
        axes[1, i].set_title(f"{f}: churn rate (95% CI)")
        axes[1, i].set_ylabel("Churn rate")
    if axes[0, 0].get_legend() is not None:
        axes[0, 0].get_legend().set_title("Churn")
    fig.suptitle(f"{title}: categorical features", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(corr: pd.DataFrame, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.5, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1,
                square=True, cbar_kws={"label": "Spearman correlation"}, ax=ax,
                annot_kws={"fontsize": 8})
    ax.set_title(f"{title}: Spearman correlations\n(categoricals ordinal-coded; "
                 "Gender: Male = 1)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Two-dataset comparison charts
# ---------------------------------------------------------------------------

def plot_churn_rate_by_value(data: dict[str, pd.DataFrame], features: list[str],
                             target: str, bins: int = 20) -> plt.Figure:
    """Churn rate across each feature's values, one line per dataset, with
    95% Wilson CI bands. Continuous features are binned into equal-width bins."""
    fig, axes = _grid(len(features))
    for ax, f in zip(axes, features):
        for name, df in data.items():
            if _is_discrete(df[f]):
                t = rate_table(df, f, target)
                x = t[f]
            else:
                edges = np.linspace(df[f].min(), df[f].max(), bins + 1)
                t = rate_table(df, pd.cut(df[f], edges, include_lowest=True).rename("bin"),
                               target)
                x = [iv.mid for iv in t["bin"]]
            ax.plot(x, t["rate"], marker=".", color=DATASET_COLORS[name],
                    label=DATASET_LABELS[name])
            ax.fill_between(x, t["ci_low"], t["ci_high"], color=DATASET_COLORS[name], alpha=0.2)
        ax.set_title(f)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Churn rate")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Churn rate by feature value (shaded = 95% CI)", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_distribution_comparison(data: dict[str, pd.DataFrame], numeric: list[str],
                                 categorical: list[str]) -> plt.Figure:
    """Feature distributions of the two datasets overlaid (density within each
    dataset), plus category proportions."""
    feats = numeric + categorical
    fig, axes = _grid(len(feats))
    for ax, f in zip(axes, feats):
        if f in categorical:
            props = pd.DataFrame({DATASET_LABELS[n]: d[f].value_counts(normalize=True)
                                  for n, d in data.items()}).loc[CATEGORY_ORDER.get(f)]
            props.plot.bar(ax=ax, color=[DATASET_COLORS[n] for n in data], legend=False, rot=0)
            ax.set_ylabel("Share of customers")
        else:
            # Whole-number features: one bar per value (a KDE would invent
            # bumps between the integers). Continuous features: KDE.
            for name, df in data.items():
                if _is_discrete(df[f]):
                    sns.histplot(df[f], ax=ax, color=DATASET_COLORS[name], discrete=True,
                                 stat="density", element="step", alpha=0.25,
                                 label=DATASET_LABELS[name])
                else:
                    sns.kdeplot(df[f], ax=ax, color=DATASET_COLORS[name], fill=True,
                                alpha=0.25, label=DATASET_LABELS[name], cut=0, bw_adjust=0.8)
        ax.set_title(f)
        ax.set_xlabel("")
    axes[0].legend(fontsize=8)
    fig.suptitle("Training vs testing file: feature distributions "
                 "(density within each file; KDE for Total Spend)", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_effect_sizes(tests: dict[str, pd.DataFrame]) -> plt.Figure:
    """Forest plot of churn effect sizes (with 95% CIs) in each dataset."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6),
                             gridspec_kw={"width_ratios": [7, 3]})
    for ax, kind in zip(axes, ["rank-biserial r", "Cramer's V"]):
        for k, (name, t) in enumerate(tests.items()):
            t = t[t["effect_size_name"] == kind].reset_index(drop=True)
            y = np.arange(len(t)) + (k - 0.5) * 0.3
            ax.errorbar(t["effect_size"], y, xerr=_err(t["effect_size"], t["ci_low"], t["ci_high"]), fmt="o", color=DATASET_COLORS[name],
                        label=DATASET_LABELS[name], capsize=3)
            ax.set_yticks(np.arange(len(t)))
            ax.set_yticklabels(t["feature"])
        ax.axvline(0, color="grey", lw=1)
        ax.set_xlabel(kind)
        ax.invert_yaxis()
    axes[0].set_title("Numeric features: rank-biserial r\n(> 0: churners have higher values)")
    axes[1].set_title("Categorical features:\nCramér's V")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Strength of association with churn (95% CI)", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_id_patterns(data: dict[str, pd.DataFrame], id_col: str, target: str,
                     spend_col: str, window: int = 2000) -> plt.Figure:
    """Rolling churn rate (and, for comparison, rolling share of Total Spend
    values with decimals) in CustomerID order."""
    fig, axes = plt.subplots(len(data), 1, figsize=(11, 3.4 * len(data)))
    for ax, (name, df) in zip(np.atleast_1d(axes), data.items()):
        s = df.sort_values(id_col)
        ax.plot(s[id_col], s[target].rolling(window, center=True).mean(),
                color="#DD8452", label=f"Churn rate (rolling {window:,} rows)")
        ax.plot(s[id_col], (s[spend_col] % 1 != 0).rolling(window, center=True).mean(),
                color="#555555", ls="--", label="Share of Total Spend values with decimals")
        ax.axhline(df[target].mean(), color="#DD8452", lw=0.8, ls=":",
                   label=f"Overall churn rate ({df[target].mean():.1%})")
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel(id_col)
        ax.set_ylabel("Share")
        ax.set_title(DATASET_LABELS[name])
        ax.legend(fontsize=8, loc="center left")
    fig.suptitle("Churn and decimal precision in CustomerID order", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_decimal_by_block(block_table: pd.DataFrame) -> plt.Figure:
    """Share of Total Spend values with decimals, by ID block and churn class."""
    t = block_table.melt(id_vars="id_block",
                         value_vars=["decimal_share_churn_0", "decimal_share_churn_1"],
                         var_name="class", value_name="share")
    t["class"] = t["class"].map({"decimal_share_churn_0": CHURN_NAMES[0],
                                 "decimal_share_churn_1": CHURN_NAMES[1]})
    fig, ax = plt.subplots(figsize=(7, 3.8))
    sns.barplot(data=t, x="id_block", y="share", hue="class", ax=ax,
                palette=[CHURN_COLORS[0], CHURN_COLORS[1]])
    for c in ax.containers:
        ax.bar_label(c, labels=[f"{v * 100:.1f}%" for v in c.datavalues],
                     fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("")
    ax.set_ylabel("Share with decimals")
    ax.legend(title="")
    ax.set_title("Training file: Total Spend decimals depend on ID block, not churn",
                 fontweight="bold")
    fig.tight_layout()
    return fig


def plot_rule_comparison(rules_train: pd.DataFrame, rules_test: pd.DataFrame) -> plt.Figure:
    """Churn rate in the segments flagged by each training-file cut-off."""
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(rules_train) + 1.6))
    names = rules_train["rule"].tolist()
    y = np.arange(len(names))
    for k, (name, t) in enumerate([("train", rules_train), ("test", rules_test)]):
        t = t.set_index("rule").loc[names]
        ax.barh(y + (k - 0.5) * 0.38, t["churn_rate_flagged"], height=0.38,
                color=DATASET_COLORS[name], label=DATASET_LABELS[name],
                xerr=_err(t["churn_rate_flagged"], t["ci_low"], t["ci_high"]),
                capsize=3)
        for yy, r, hi, cov in zip(y + (k - 0.5) * 0.38, t["churn_rate_flagged"], t["ci_high"],
                                  t["coverage"]):
            ax.annotate(f"{r:.1%} (covers {cov:.0%} of rows)", (max(r, hi), yy), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.45)
    ax.set_xlabel("Churn rate among flagged customers (95% CI)")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Exploratory rules found in the training file (not validated business rules),\n"
                 "checked in both files",
                 fontweight="bold")
    fig.tight_layout()
    return fig
