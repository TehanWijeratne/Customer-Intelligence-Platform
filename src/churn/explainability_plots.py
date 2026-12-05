"""Charts for Phase 4 (explainability).

The beeswarm is drawn here rather than with `shap.plots.beeswarm`, because
SHAP colours every feature on one low-to-high value scale. That works for
numeric features but would give Gender, Subscription Type and Contract Length
an order they don't have. Here numeric features are coloured by the value's
percentile within the feature, and categorical features by level, with the
level names written next to the row.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402

from churn.data import CATEGORICAL_FEATURES  # noqa: E402
from churn.eda import CATEGORY_ORDER  # noqa: E402

EXP_COLORS = {"a": "#2A9D8F", "b": "#8E5EA2"}   # same as Phases 2 and 3
LEVEL_COLORS = ["#1B9E77", "#D95F02", "#7570B3"]  # qualitative, unlike the value colour map
VALUE_CMAP = "coolwarm"
SHAP_AXIS = "SHAP value (change in predicted churn probability)"
MIN_Y_SPAN = 0.2       # smallest y range on dependence plots (probability scale)
FLAT_RANGE = 0.01      # mean contribution varying less than this is called flat


def _swarm_offsets(x: np.ndarray, rng: np.random.Generator, nbins: int = 120,
                   width: float = 0.4) -> np.ndarray:
    """Vertical offsets that stack points sharing (nearly) the same x, like a beeswarm."""
    span = x.max() - x.min()
    if span == 0:
        span = 1.0
    bins = np.round(nbins * (x - x.min()) / span).astype(int)
    order = rng.permutation(len(x))
    counts: dict[int, int] = {}
    layer = np.zeros(len(x))
    for i in order:
        k = counts.get(bins[i], 0)
        counts[bins[i]] = k + 1
        layer[i] = ((k + 1) // 2) * (1 if k % 2 else -1)
    peak = np.abs(layer).max()
    return layer * (width / peak) if peak > 0 else layer


def plot_beeswarm(grouped: pd.DataFrame, X: pd.DataFrame, title: str, seed: int = 42
                  ) -> plt.Figure:
    order = grouped.abs().mean().sort_values(ascending=False).index.tolist()
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(order) + 1.6))
    cmap = plt.get_cmap(VALUE_CMAP)
    for i, f in enumerate(order):
        y = len(order) - 1 - i
        v = grouped[f].to_numpy()
        yy = y + _swarm_offsets(v, rng)
        if f in CATEGORICAL_FEATURES:
            levels = CATEGORY_ORDER.get(f, sorted(X[f].unique()))
            col = X[f].map({lv: LEVEL_COLORS[j % 3] for j, lv in enumerate(levels)}).to_numpy()
            ax.scatter(v, yy, c=col, s=5, alpha=0.6, linewidths=0, rasterized=True)
            for j, lv in enumerate(levels):
                ax.annotate(lv, xy=(1.01, y), xycoords=("axes fraction", "data"),
                            xytext=(0, 7 - 7 * j), textcoords="offset points", fontsize=7,
                            color=LEVEL_COLORS[j % 3], va="center", fontweight="bold")
        else:
            pct = X[f].rank(pct=True).to_numpy()
            ax.scatter(v, yy, c=cmap(pct), s=5, alpha=0.6, linewidths=0, rasterized=True)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_yticks(range(len(order)), order[::-1], fontsize=9)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel(SHAP_AXIS)
    ax.set_title(title)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, pad=0.13, fraction=0.03)
    cb.set_ticks([0, 1], labels=["low", "high"])
    cb.set_label("Numeric feature value\n(percentile within the feature)", fontsize=8)
    ax.text(1.01, -0.09, "categorical:\nlevel colours", transform=ax.transAxes, fontsize=7,
            va="top")
    return fig


def plot_importance_bar(table: pd.DataFrame, title: str, color: str) -> plt.Figure:
    """Mean |SHAP| with bootstrap 95% CI, labelled with the rank and its CI."""
    t = table.sort_values("rank", ascending=False, kind="stable")
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(t) + 1.4))
    err = np.vstack([t["mean_abs_shap"] - t["ci_low"], t["ci_high"] - t["mean_abs_shap"]])
    ax.barh(t["feature"], t["mean_abs_shap"], xerr=err, color=color,
            error_kw={"elinewidth": 1, "capsize": 2})
    xmax = t["ci_high"].max()
    for y, (_, r) in enumerate(t.iterrows()):
        rank = (f"rank {r['rank']}" if r["rank_ci_low"] == r["rank_ci_high"]
                else f"rank {r['rank']} ({r['rank_ci_low']}-{r['rank_ci_high']})")
        ax.text(r["ci_high"] + 0.01 * xmax, y, f"{r['mean_abs_shap']:.3f}  {rank}",
                va="center", fontsize=7.5)
    ax.set_xlim(0, xmax * 1.35)
    ax.set_xlabel("Mean |SHAP value| (predicted churn probability)")
    ax.set_title(title)
    ax.text(0.99, 0.01, "bars: 95% bootstrap CI; brackets: 95% CI of the rank",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="grey")
    return fig


def plot_method_agreement(table: pd.DataFrame, title: str, color: str) -> plt.Figure:
    """Path-dependent vs interventional SHAP on the same rows."""
    t = table.sort_values("rank_path_dependent", ascending=False, kind="stable")
    y = np.arange(len(t))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 0.42 * len(t) + 1.6), sharey=True,
                                 gridspec_kw={"width_ratios": [2, 1]})
    a1.barh(y + 0.2, t["mean_abs_path_dependent"], 0.4, color=color, label="path-dependent")
    a1.barh(y - 0.2, t["mean_abs_interventional"], 0.4, color=color, alpha=0.45,
            label="interventional")
    a1.set_yticks(y, t["feature"], fontsize=9)
    a1.set_xlabel("Mean |SHAP value| (probability)")
    a1.legend(fontsize=8, loc="lower right")
    # Dots, not bars: the axis doesn't start at 0, and bar lengths would
    # exaggerate the differences.
    a2.scatter(t["row_correlation"], y, color="#555555", s=28, zorder=3)
    a2.axvline(0.9, color="#C44E52", ls="--", lw=1, label="0.90 (disagreement line)")
    lo = min(0.8, float(np.nanmin(t["row_correlation"])) - 0.05)
    a2.set_xlim(lo, 1.0)
    a2.set_xlabel("Per-row correlation of SHAP values")
    a2.legend(fontsize=7, loc="lower left")
    for yi, (_, r) in zip(y, t.iterrows()):
        if r["substantial_disagreement"]:
            a1.text(max(r["mean_abs_path_dependent"], r["mean_abs_interventional"]), yi,
                    f"  differs: {r['disagreement_reasons']}", va="center", fontsize=7,
                    color="#C44E52")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


# --------------------------------------------------------- stage 3 charts ---

def _shap_label(feature: str) -> str:
    return f"SHAP value for {feature}\n(contribution to predicted churn probability)"


def _colour_values(X: pd.DataFrame, feature: str):
    """Colours for points by `feature`, plus legend handles for categories."""
    if feature in CATEGORICAL_FEATURES:
        levels = CATEGORY_ORDER.get(feature, sorted(X[feature].unique()))
        cmap = {lv: LEVEL_COLORS[j % 3] for j, lv in enumerate(levels)}
        handles = [plt.Line2D([], [], marker="o", ls="", color=cmap[lv], label=lv)
                   for lv in levels]
        return X[feature].map(cmap).to_numpy(), handles
    return plt.get_cmap(VALUE_CMAP)(X[feature].rank(pct=True).to_numpy()), None


def plot_dependence(grouped: pd.DataFrame, X: pd.DataFrame, feature: str, colour_feature: str,
                    by_value: pd.DataFrame, step: dict, reference: dict | None, title: str,
                    seed: int = 42, min_rows: int = 10,
                    rule: tuple[float, str] | None = None) -> plt.Figure:
    """SHAP contribution of one feature against its value, one point per row.

    Integer values get a small horizontal jitter (+-0.25) so stacked points
    are visible; the black line is the mean contribution at each value. The
    dotted line marks where *this experiment's file* had its largest churn-rate
    jump in Phase 2 (a data finding, not a model output). `rule` = (value,
    label) draws a dashed line at a Phase 2 rule's cut-off.
    """
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    colours, handles = _colour_values(X, colour_feature)
    yv = grouped[feature].to_numpy()
    if feature in CATEGORICAL_FEATURES:
        levels = [lv for lv in CATEGORY_ORDER.get(feature, sorted(X[feature].unique()))
                  if lv in set(X[feature])]
        pos = X[feature].map({lv: i for i, lv in enumerate(levels)}).to_numpy()
        ax.scatter(pos + rng.uniform(-0.3, 0.3, len(pos)), yv, c=colours, s=6, alpha=0.6,
                   linewidths=0, rasterized=True)
        means = by_value.set_index("value").loc[levels, "mean_shap"]
        ax.scatter(range(len(levels)), means, marker="_", s=900, color="black", zorder=3,
                   label="mean contribution per level")
        ax.set_xticks(range(len(levels)), levels)
    else:
        jitter = rng.uniform(-0.25, 0.25, len(yv)) if feature != "Total Spend" else 0
        ax.scatter(X[feature].to_numpy() + jitter, yv, c=colours, s=6, alpha=0.6,
                   linewidths=0, rasterized=True)
        t = by_value[by_value["rows"] >= min_rows].sort_values("value")
        ax.plot(t["value"], t["mean_shap"], color="black", lw=1.4,
                label=f"mean contribution per value (values with >= {min_rows} rows)")
        if reference is not None:
            cut = (reference["from_value"] + reference["to_value"]) / 2
            ax.axvline(cut, color="#444444", ls=":", lw=1.3,
                       label=(f"Phase 2 data, this file: largest churn-rate jump "
                              f"{reference['from_value']:g} -> {reference['to_value']:g}"))
        if rule is not None:
            ax.axvline(rule[0], color="#C0392B", ls="--", lw=1.1, label=rule[1])
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xlabel(feature)
    ax.set_ylabel(_shap_label(feature))
    # At least 0.2 of y-axis, so near-zero contributions are not magnified into a pattern.
    lo_y, hi_y = ax.get_ylim()
    if hi_y - lo_y < MIN_Y_SPAN:
        mid = (hi_y + lo_y) / 2
        ax.set_ylim(mid - MIN_Y_SPAN / 2, mid + MIN_Y_SPAN / 2)
    sub = ""
    if "shap_step" in step and step["shap_range"] < FLAT_RANGE:
        sub = (f"\nmean contribution essentially flat (range of the mean "
               f"{step['shap_range']:.4f}); no step reported")
    elif "shap_step" in step:
        where = (f"between bins with medians {step['step_from']:.2f} and "
                 f"{step['step_to']:.2f} (edge {step['step_boundary']:.2f})"
                 if feature == "Total Spend"
                 else f"{step['step_from']:g} -> {step['step_to']:g}")
        sub = (f"\nlargest step in mean contribution: {where} ({step['shap_step']:+.3f}; "
               f"range of the mean {step['shap_range']:.3f})")
    ax.set_title(f"{title}{sub}", fontsize=10)
    # Below the axes: inside, it hid real points (e.g. A's 4 Usage Frequency rows near +0.3).
    leg = ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3,
                    frameon=False, markerscale=0.35)
    if handles:
        # Outside the axes (like the colour bar for numeric colours), so it never hides points.
        ax.add_artist(leg)
        ax.legend(handles=handles, title=f"colour: {colour_feature}", fontsize=7,
                  title_fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5),
                  framealpha=0.85)
    else:
        sm = plt.cm.ScalarMappable(cmap=VALUE_CMAP, norm=mcolors.Normalize(0, 1))
        cb = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.04)
        cb.set_ticks([0, 1], labels=["low", "high"])
        cb.set_label(f"colour: {colour_feature}\n(percentile)", fontsize=8)
    return fig


def plot_age_by_support_calls(grouped: pd.DataFrame, X: pd.DataFrame, groups, title: str,
                              seed: int = 42) -> plt.Figure:
    """SHAP contribution of Age against Age, one panel per Support Calls group.

    Every sampled row is a point (Age jittered by +-0.25), so no minimum cell
    size is needed. Dashed line: Age = 10 x Support Calls, where the
    training-file pair rule from Phase 2 ("Support Calls >= 2 and Age < 10 x
    Support Calls") would switch off. Dotted line: Age 50 -> 51 (single rule).
    """
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True)
    for ax, (name, lo, hi) in zip(axes.ravel(), groups):
        m = X["Support Calls"].between(lo, hi).to_numpy()
        ax.scatter(X.loc[m, "Age"] + rng.uniform(-0.25, 0.25, m.sum()), grouped.loc[m, "Age"],
                   s=6, alpha=0.6, color="#2A9D8F", linewidths=0, rasterized=True)
        if lo == hi and 2 <= lo <= 5:
            ax.axvline(10 * lo - 0.5, color="#C44E52", ls="--", lw=1.2)
        ax.axvline(50.5, color="#444444", ls=":", lw=1.2)
        ax.axhline(0, color="black", lw=0.5)
        ax.set_title(f"Support Calls {name} ({m.sum()} rows)", fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("Age")
    for ax in axes[:, 0]:
        ax.set_ylabel(_shap_label("Age"), fontsize=8)
    fig.suptitle(title, fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    # One shared legend below the panels; legends inside the panels hid points.
    fig.legend(handles=[
        plt.Line2D([], [], color="#C44E52", ls="--", lw=1.2,
                   label="between Age 10 x SC - 1 and 10 x SC (Phase 2 pair rule: "
                         "Support Calls >= 2 and Age < 10 x Support Calls), panels 2-5"),
        plt.Line2D([], [], color="#444444", ls=":", lw=1.2,
                   label="between Age 50 and 51 (Phase 2 rule: Age > 50)")],
        loc="lower center", ncol=2, fontsize=8, frameon=False)
    return fig


def _format_value(v) -> str:
    if isinstance(v, str):
        return v
    v = float(v)
    return f"{int(v)}" if v.is_integer() else f"{v:.2f}"


def plot_waterfall(contrib: pd.Series, values: pd.Series, base: float, title: str,
                   threshold: float | None = None) -> plt.Figure:
    """SHAP waterfall for one holdout row, on the probability scale.

    With `threshold`, the 0.5 cut-off and the Phase 3 threshold are drawn as
    vertical lines when they fall inside the range shown; the x-axis is not
    stretched to reach them (the legend says when one is outside).
    """
    import shap  # local import: only this chart needs it
    exp = shap.Explanation(values=contrib.to_numpy(dtype=float), base_values=base,
                           data=np.array([_format_value(values[f]) for f in contrib.index],
                                         dtype=object),
                           feature_names=list(contrib.index))
    # shap draws into the current figure, so start a fresh one (an open
    # figure from an earlier chart would otherwise be reused and break it).
    plt.figure()
    shap.plots.waterfall(exp, max_display=len(contrib), show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 5.2)
    if threshold is not None:
        ax = fig.axes[0]
        xl = ax.get_xlim()
        handles = []
        # Own colours, drawn above the grid (a grey line at 0.5 vanished into the grid line).
        for x, lab, ls, col in [(0.5, "cut-off 0.5", ":", "#E07B00"),
                                (threshold, f"Phase 3 threshold {threshold:.2f}", "--", "#222222")]:
            inside = xl[0] <= x <= xl[1]
            if inside:
                ax.axvline(x, color=col, ls=ls, lw=1.4, zorder=1.5)
            handles.append(plt.Line2D([], [], color=col, ls=ls, lw=1.4,
                                      label=lab + ("" if inside else " (outside the range shown)")))
        ax.set_xlim(xl)          # keep shap's E[f(X)] and f(x) labels aligned
        fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.99, -0.02),
                   fontsize=7, frameon=False)
    # shap prints a prediction of exactly 0 that sums to about -1e-17 as "= -0"
    # (its label is "$ = −0$"); show it as "= 0". Only the label changes.
    minus_zero = {"$ = −0$": "$ = 0$", "$ = -0$": "$ = 0$"}
    for a in fig.axes:
        labels = [t.get_text() for t in a.get_xticklabels()]
        if any(lb in minus_zero for lb in labels):
            a.set_xticks(a.get_xticks(), [minus_zero.get(lb, lb) for lb in labels])
    fig.suptitle(title, fontsize=10, fontweight="bold", y=1.02)
    fig.text(0.01, -0.06,
             "E[f(X)]: the model's average predicted churn probability (base value).  "
             "f(x): this row's predicted churn probability.\nBars: SHAP contributions on the "
             "probability scale; they add up from E[f(X)] to f(x). This explains the model's "
             "prediction,\nnot the customer's reasons or behaviour.",
             fontsize=7, color="#444444", ha="left", va="top")
    return fig


# ================================================================ stage 4 ===

GROUP_COLORS = ["#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E", "#E6AB02"]  # Dark2
PROBA_LABEL = "Predicted churn probability\n(not a SHAP value)"


def _cut_lines(ax, threshold: float, horizontal: bool = True) -> list:
    line = ax.axhline if horizontal else ax.axvline
    line(threshold, color="#222222", ls="--", lw=1.1, zorder=1.5)
    line(0.5, color="#E07B00", ls=":", lw=1.2, zorder=1.5)
    return [plt.Line2D([], [], color="#222222", ls="--", lw=1.1,
                       label=f"Phase 3 threshold {threshold:.2f}"),
            plt.Line2D([], [], color="#E07B00", ls=":", lw=1.2, label="cut-off 0.5")]


def plot_interaction_heatmap(G: np.ndarray, features: list[str], title: str, key: str
                             ) -> plt.Figure:
    """Lower triangle: mean |pair total interaction|; diagonal: mean |main effect| (grey)."""
    n = len(features)
    pair = np.full((n, n), np.nan)
    for a in range(n):
        for b in range(a):
            pair[a, b] = np.abs(2 * G[:, a, b]).mean()
    fig, ax = plt.subplots(figsize=(9.5, 7.6))
    vmax = np.nanmax(pair)
    im = ax.imshow(pair, cmap="YlOrRd", vmin=0, vmax=vmax)
    for a in range(n):
        ax.add_patch(plt.Rectangle((a - 0.5, a - 0.5), 1, 1, color="#DDDDDD"))
        ax.text(a, a, f"main\n{np.abs(G[:, a, a]).mean():.3f}", ha="center", va="center",
                fontsize=6.5, color="#333333")
        for b in range(a):
            val = pair[a, b]
            ax.text(b, a, f"{val:.3f}", ha="center", va="center", fontsize=7,
                    color="white" if val > 0.6 * vmax else "black")
    ax.set_xticks(range(n), features, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(n), features, fontsize=8)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("mean |pair total interaction|\n(probability scale)", fontsize=8)
    ax.set_title(f"{title}\ncells: mean |pair total interaction| = mean |2 x SHAP interaction "
                 f"value|; grey diagonal: mean |main effect| (not on the colour scale)",
                 fontsize=9.5)
    return fig


def plot_interaction_pairs(pairs: pd.DataFrame, title: str, color: str, clear: float,
                           weak: float, n: int = 15) -> plt.Figure:
    t = pairs.head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(t) + 1.8))
    y = np.arange(len(t))
    ax.barh(y, t["mean_abs_interaction"], color=color, alpha=0.85)
    ax.errorbar(t["mean_abs_interaction"], y,
                xerr=[t["mean_abs_interaction"] - t["ci_low"],
                      t["ci_high"] - t["mean_abs_interaction"]],
                fmt="none", ecolor="black", lw=1, capsize=2)
    ax.axvline(clear, color="#222222", ls="--", lw=1, label=f"'clear' cut-off {clear}")
    ax.axvline(weak, color="#888888", ls=":", lw=1, label=f"'weak' cut-off {weak}")
    xmax = max(t["ci_high"].max(), clear) * 1.45
    for yi, (_, r) in zip(y, t.iterrows()):
        rk = (f"rank {r['rank']}" if r["rank_ci_low"] == r["rank_ci_high"]
              else f"rank {r['rank']} ({r['rank_ci_low']}-{r['rank_ci_high']})")
        ax.text(r["ci_high"] + xmax * 0.01, yi, f"{rk}, {r['strength']}", va="center",
                fontsize=7)
    ax.set_xlim(0, xmax)
    ax.set_yticks(y, t["pair"], fontsize=8)
    ax.set_xlabel("mean |pair total interaction| (probability scale), 95% bootstrap CI")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="lower right")
    return fig


def _x_positions(x: pd.Series, rng: np.random.Generator) -> tuple[np.ndarray, list | None]:
    if x.dtype == object or str(x.dtype) in ("category", "string", "str"):
        levels = [lv for lv in CATEGORY_ORDER.get(x.name, sorted(x.unique())) if lv in set(x)]
        return (x.map({lv: i for i, lv in enumerate(levels)}).to_numpy()
                + rng.uniform(-0.3, 0.3, len(x))), levels
    vals = x.to_numpy(dtype=float)
    jitter = rng.uniform(-0.25, 0.25, len(x)) if np.allclose(vals, np.round(vals)) else 0
    return vals + jitter, None


def plot_interaction_detail(panels, title: str, seed: int = 42) -> plt.Figure:
    """One panel per pair: pair total interaction against one feature, coloured by the other."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (name, x, colour_title, groups, yv) in zip(axes.ravel(), panels):
        xp_, levels = _x_positions(x, rng)
        order = sorted(set(groups), key=lambda g: (len(g), g)) if len(set(groups)) > 3 \
            else sorted(set(groups))
        if any(g.startswith("SC ") for g in order):
            order = [g for g in ["SC 0-1", "SC 2", "SC 3", "SC 4", "SC 5", "SC 6+"] if g in order]
        for k, g in enumerate(order):
            m = (groups == g).to_numpy()
            ax.scatter(xp_[m], yv.to_numpy()[m], s=7, alpha=0.6, linewidths=0,
                       color=GROUP_COLORS[k % len(GROUP_COLORS)], label=f"{g} ({m.sum()})",
                       rasterized=True)
        if levels:
            ax.set_xticks(range(len(levels)), levels)
        ax.axhline(0, color="black", lw=0.5)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel(x.name)
        ax.set_ylabel("pair total interaction\n(probability scale)", fontsize=8)
        ax.legend(title=f"colour: {colour_title}", fontsize=7, title_fontsize=7,
                  loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    fig.suptitle(f"{title}\nmodel interaction values, not churn rates; each point is one "
                 f"holdout row", fontweight="bold", fontsize=11)
    fig.tight_layout()
    return fig


def plot_pdp_ice(grid: np.ndarray, ice: np.ndarray, groups: pd.Series, order: list[str],
                 feature: str, threshold: float, summary: dict, group_desc: str, title: str,
                 seed: int = 42, n_lines: int = 200) -> plt.Figure:
    """Left: ICE curves (a random subset) and the PDP. Right: PDP within each partner group."""
    rng = np.random.default_rng(seed)
    cat = grid.dtype == object
    xs = np.arange(len(grid)) if cat else grid.astype(float)
    pick = np.sort(rng.choice(len(ice), size=min(n_lines, len(ice)), replace=False))
    gv = groups.to_numpy()
    colour = {g: GROUP_COLORS[k % len(GROUP_COLORS)] for k, g in enumerate(order)}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    for i in pick:
        a1.plot(xs, ice[i], color=colour[gv[i]], lw=0.6, alpha=0.3,
                marker="o" if cat else None, ms=2)
    pdp = ice.mean(axis=0)
    a1.plot(xs, pdp, color="black", lw=2.6, marker="o" if cat else None, label="PDP (all rows)")
    cut_handles = _cut_lines(a1, threshold)
    a1.set_title(f"ICE: {len(pick)} of {len(ice):,} rows drawn (numbers use all rows)"
                 + ("\nlines only join one row's predictions; the categories have no order"
                    if cat else ""), fontsize=9)
    for g in order:
        m = gv == g
        a2.plot(xs, ice[m].mean(axis=0), color=colour[g], lw=1.8, marker="o" if cat else None,
                label=f"{g} ({m.sum():,} rows)")
    a2.plot(xs, pdp, color="black", lw=2.2, ls="-", alpha=0.6, label="PDP (all rows)")
    _cut_lines(a2, threshold)
    a2.set_title("PDP within each group (mean of that group's ICE curves)", fontsize=9)
    for ax in (a1, a2):
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel(feature)
        if cat:
            ax.set_xticks(xs, list(grid))
    a1.set_ylabel(PROBA_LABEL)
    a1.legend(handles=[plt.Line2D([], [], color="black", lw=2.6, label="PDP (all rows)")]
              + [plt.Line2D([], [], color=colour[g], lw=1.2, label=f"ICE, {g}") for g in order]
              + cut_handles, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.19),
              ncol=3, frameon=False)
    a2.legend(title=f"groups: {group_desc}", fontsize=7, title_fontsize=7,
              loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, frameon=False)
    s = summary
    where = (f"{s['jump_from']} -> {s['jump_to']}" if cat else
             f"{s['jump_from']:g} -> {s['jump_to']:g}")
    fig.suptitle(
        f"{title}\nlargest PDP change: {where}, {s['pdp_jump']:+.3f}. At that change, rows: "
        f"{s['share_rows_unaffected']:.0%} move < 0.01, {s['share_rows_same_direction']:.0%} "
        f"move with the PDP, {s['share_rows_opposite_direction']:.0%} against it "
        f"(sd {s['row_change_sd']:.3f})", fontsize=10, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_pdp_heterogeneity(summary: pd.DataFrame, title: str, color: str) -> plt.Figure:
    """For each feature: the PDP's largest change next to the spread of rows' own changes."""
    t = summary.reindex(summary["pdp_jump"].abs().sort_values().index)
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(t) + 1.8))
    y = np.arange(len(t))
    ax.hlines(y, t["row_change_p10"], t["row_change_p90"], color=color, lw=6, alpha=0.45,
              label="rows' own change, 10th-90th percentile")
    ax.scatter(t["row_change_median"], y, color="white", edgecolor="black", zorder=3, s=30,
               label="rows' own change, median")
    ax.scatter(t["pdp_jump"], y, color="black", marker="D", zorder=4, s=28,
               label="PDP change (mean of rows)")
    ax.axvline(0, color="black", lw=0.5)
    labels = []
    for _, r in t.iterrows():
        where = (f"{r['jump_from']}->{r['jump_to']}" if isinstance(r["jump_from"], str)
                 else f"{r['jump_from']:g}->{r['jump_to']:g}")
        labels.append(f"{r['feature']} ({where})\n{r['share_rows_unaffected']:.0%} of rows "
                      f"move < 0.01")
    ax.set_yticks(y, labels, fontsize=7.5)
    ax.set_xlabel("change in predicted churn probability at the PDP's largest change")
    ax.set_title(f"{title}\nwhere the median and the PDP differ, or the band is wide, the PDP "
                 f"hides how differently rows respond", fontsize=10)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3,
              frameon=False)
    return fig


def _crossing_text(r: pd.Series) -> str:
    if not r["can_cross"]:
        return "none"
    if r["feature"] in CATEGORICAL_FEATURES:
        lv = r["crossing_levels"].split(", ")
        return "to " + " or ".join(lv)
    c = float(r["change"])
    return f"{c:+.2f}" if not float(c).is_integer() else f"{c:+.0f}"


def plot_crossing_cases(case_long: pd.DataFrame, X_train: pd.DataFrame, threshold: float,
                        title: str) -> plt.Figure:
    """Cases x features: the smallest change that crosses the threshold, or 'none'."""
    features = list(dict.fromkeys(case_long["feature"]))
    cases = list(dict.fromkeys(case_long["case"]))
    t = case_long.set_index(["case", "feature"])
    fig, ax = plt.subplots(figsize=(15, 0.42 * len(cases) + 2.2))
    cmap = plt.get_cmap("Blues_r")
    for i, c in enumerate(cases):
        for j, f in enumerate(features):
            r = t.loc[(c, f)]
            r = r.copy()
            r["feature"] = f
            if not r["can_cross"]:
                face, txt_col = "#F0F0F0", "#999999"
            elif f in CATEGORICAL_FEATURES:
                face, txt_col = "#C7DCEF", "black"
            else:
                share = abs(float(r["change"])) / float(X_train[f].max() - X_train[f].min())
                face = cmap(0.15 + 0.7 * min(share, 1))
                txt_col = "white" if share < 0.25 else "black"
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=face,
                                       edgecolor="white"))
            ax.text(j, i, _crossing_text(r), ha="center", va="center", fontsize=7,
                    color=txt_col)
    first = case_long.drop_duplicates("case").set_index("case")
    def _label(c):
        r = first.loc[c]
        now = "churn" if r["predicted_churn_at_threshold"] else "stay"
        return (f"{c} (Stage 3: {r['category']} at 0.5), actual "
                f"{'churn' if r['actual'] else 'stay'}, p={r['original_probability']:.3f}, "
                f"predicted {now} at {threshold:.2f}")
    ax.set_yticks(range(len(cases)), [_label(c) for c in cases], fontsize=7.5)
    ax.set_xticks(range(len(features)), features, rotation=30, ha="right", fontsize=8)
    ax.set_xlim(-0.5, len(features) - 0.5)
    ax.set_ylim(len(cases) - 0.5, -0.5)
    ax.grid(False)
    ax.set_title(f"{title}\ncell: change in the feature's own units (darker = smaller share of "
                 f"its training range); 'to X' = category that crosses; 'none' = no value in "
                 f"the training range crosses", fontsize=9)
    return fig


def plot_crossing_summary(summary: pd.DataFrame, title: str) -> plt.Figure:
    groups = list(dict.fromkeys(summary["outcome_at_threshold"]))
    order = ["churner, predicted churn", "non-churner, predicted stay",
             "churner, predicted stay (FN)", "non-churner, predicted churn (FP)"]
    groups = [g for g in order if g in groups]
    features = list(dict.fromkeys(summary["feature"]))
    t = summary.set_index(["feature", "outcome_at_threshold"])
    fig, ax = plt.subplots(figsize=(11, 0.6 * len(features) + 2))
    h = 0.8 / len(groups)
    for k, g in enumerate(groups):
        vals = [t.loc[(f, g), "share_can_cross"] for f in features]
        n = int(t.loc[(features[0], g), "rows"])
        ax.barh(np.arange(len(features)) + (k - (len(groups) - 1) / 2) * h, vals, height=h,
                color=GROUP_COLORS[k], label=f"{g} ({n:,} rows)")
        for i, val in enumerate(vals):
            ax.text(min(val, 0.93) + 0.01, i + (k - (len(groups) - 1) / 2) * h, f"{val:.1%}",
                    va="center", fontsize=6.5,
                    color="white" if val > 0.93 else "black")
    ax.set_yticks(range(len(features)), features)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of rows where some value of this feature alone crosses the threshold")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2,
              frameon=False)
    return fig


def plot_crossing_curves(curves, threshold: float, title: str) -> plt.Figure:
    """Rows: misclassified cases; columns: features. Predicted probability vs the feature."""
    cases = list(dict.fromkeys(c[0] for c in curves))
    feats = list(dict.fromkeys(c[1] for c in curves))
    fig, axes = plt.subplots(len(cases), len(feats), figsize=(3.4 * len(feats),
                                                              2.3 * len(cases) + 1),
                             sharey=True, squeeze=False)
    for case, f, vals, p, x0, p0, actual in curves:
        ax = axes[cases.index(case), feats.index(f)]
        if vals.dtype == object:
            xs = np.arange(len(vals))
            ax.plot(xs, p, color="#4C72B0", marker="o", ms=3, lw=1)
            ax.set_xticks(xs, list(vals), fontsize=7)
            x_own = list(vals).index(x0)
        else:
            ax.plot(vals.astype(float), p, color="#4C72B0", lw=1, drawstyle="steps-post")
            x_own = float(x0)
        _cut_lines(ax, threshold)
        ax.scatter([x_own], [p0], color="#C44E52", edgecolor="white", linewidth=0.6,
                   zorder=6, s=34)
        ax.set_ylim(-0.02, 1.02)
        ax.tick_params(labelsize=7)
        if cases.index(case) == 0:
            ax.set_title(f, fontsize=9)
        if feats.index(f) == 0:
            ax.set_ylabel(f"{case} (actual {'churn' if actual else 'stay'})\npredicted prob.",
                          fontsize=7.5)
    handles = _cut_lines(axes[0, 0], threshold) + [
        plt.Line2D([], [], color="#C44E52", marker="o", ls="", label="row's own value"),
        plt.Line2D([], [], color="#4C72B0", lw=1, label="predicted probability")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig
