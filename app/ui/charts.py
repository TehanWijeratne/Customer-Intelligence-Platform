"""Plotly charts built from values read through `core/facts.py`.

Each function takes numbers that already came from a saved output; nothing here reads
files or computes results.
"""

from __future__ import annotations

import textwrap

import plotly.colors as pc
import plotly.graph_objects as go

from app.core import paths
from app.ui import fmt, theme

CONFIG = {"displayModeBar": False, "responsive": True}


def holdout_error_rates(exp: str, bars: list[tuple[str, int, int]]) -> go.Figure:
    """Horizontal bars: holdout error rate (%) of each model on one experiment's holdout.

    bars: (model name, errors, holdout rows), drawn top to bottom in the order given.
    """
    names = [b[0] for b in bars]
    rates = [b[1] / b[2] * 100 for b in bars]
    # Short labels on the bars (they must fit on a phone); the counts are in the hover.
    labels = [fmt.pct(b[1] / b[2], 3 if b[1] / b[2] < 0.001 else 1) for b in bars]
    counts = [f"{fmt.count(b[1])} of {fmt.count(b[2])} holdout rows" for b in bars]
    e = paths.EXPERIMENTS[exp]
    fig = go.Figure(go.Bar(
        x=rates, y=names, orientation="h", marker_color=theme.EXPERIMENT_COLOUR[exp],
        text=labels, textposition="outside", cliponaxis=False, customdata=counts,
        hovertemplate="%{y}: %{text} (%{customdata})<extra></extra>"))
    fig.update_layout(
        title=dict(text=f"{e['label']} ({e['source']})"),
        height=230, margin=dict(l=10, r=20, t=40, b=45), showlegend=False,
        xaxis=dict(title="Holdout error rate at 0.5 (%)", range=[0, max(rates) * 1.4],
                   showgrid=True, gridcolor=theme.BORDER),
        yaxis=dict(autorange="reversed", showgrid=False, ticks=""),
    )
    return fig


# ------------------------------------------------------------------ step 6.4: Data Intelligence

PCT_AXIS = dict(range=[0, 100], ticksuffix="%", tick0=0, dtick=20)


def _wrap(label: str, width: int = 26) -> str:
    """Break a long category label over lines (Plotly does not wrap them), so a long
    y-axis label does not squeeze the plot to a sliver on a phone. Text is unchanged.
    A rule made of two conditions breaks after its 'and', so no condition is split."""
    if len(label) <= width:
        return label
    if " and " in label:
        cuts = [i for i in range(len(label)) if label.startswith(" and ", i)]
        cut = min(cuts, key=lambda i: abs(i - len(label) / 2)) + len(" and")
        return label[:cut] + "<br>" + label[cut + 1:]
    return "<br>".join(textwrap.wrap(label, width))


def _edge_churned(fig: go.Figure) -> go.Figure:
    """Give orange (churned) bars a 1 px edge in a darker shade of the same orange, so
    the bar stands out from the white background (see theme.CHURNED_EDGE). A bar of
    another colour in the same trace gets an edge in its own fill colour, which leaves
    it looking as before; traces without orange are not touched."""
    for tr in fig.data:
        fill = tr.marker.color if tr.type == "bar" else None
        if isinstance(fill, str) and fill == theme.CHURNED:
            tr.marker.line = dict(color=theme.CHURNED_EDGE, width=1)
        elif isinstance(fill, (list, tuple)) and theme.CHURNED in fill:
            tr.marker.line = dict(color=[theme.CHURNED_EDGE if c == theme.CHURNED else c
                                         for c in fill], width=1)
    return fig


def _exp_title(exp: str, text: str) -> str:
    """'Experiment A' on the first line and the chart's subject on the second, so long
    titles fit on a phone instead of being cut off."""
    e = paths.EXPERIMENTS[exp]
    return f"{e['label']}<br>{text[0].upper()}{text[1:]}"


def target_distribution(exp: str, stayed: int, churned: int) -> go.Figure:
    """Rows per class, in the class colours used in every saved figure."""
    total = stayed + churned
    fig = go.Figure(go.Bar(
        x=["Stayed", "Churned"], y=[stayed, churned],
        marker_color=[theme.STAYED, theme.CHURNED],
        text=[f"{fmt.count(v)} ({fmt.pct(v / total)})" for v in (stayed, churned)],
        textposition="outside", cliponaxis=False,
        hovertemplate="%{x}: %{y:,} rows<extra></extra>"))
    fig.update_layout(title=_exp_title(exp, "rows by class"), height=320, showlegend=False,
                      yaxis=dict(title="Rows", range=[0, max(stayed, churned) * 1.2]),
                      xaxis=dict(title="Class"), margin=dict(l=60, r=20, t=80, b=50))
    return _edge_churned(fig)


def distribution_and_rate(exp: str, feature: str, labels: list[str], counts: list[int],
                          rates: list[float], banded: bool) -> go.Figure:
    """Bars: rows per value (or band). Line: churn rate at that value, on its own axis."""
    from plotly.subplots import make_subplots
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=labels, y=counts, name="Rows", opacity=0.55,
                         marker_color=theme.EXPERIMENT_COLOUR[exp],
                         hovertemplate="%{x}: %{y:,} rows<extra></extra>"), secondary_y=False)
    fig.add_trace(go.Scatter(x=labels, y=[r * 100 for r in rates], name="Churn rate",
                             mode="lines+markers", line=dict(color=theme.CHURNED, width=2),
                             marker=dict(line=dict(color=theme.CHURNED_EDGE, width=1)),
                             hovertemplate="%{x}: %{y:.1f}% churned<extra></extra>"),
                  secondary_y=True)
    unit = "band of values" if banded else "value"
    fig.update_layout(title=_exp_title(exp, f"{feature}, rows and churn rate per {unit}"),
                      height=380, margin=dict(l=60, r=60, t=100, b=60),
                      xaxis=dict(title=feature + (" (band)" if banded else ""), type="category"))
    fig.update_yaxes(title_text="Rows", secondary_y=False, rangemode="tozero")
    fig.update_yaxes(title_text="Churn rate", secondary_y=True, showgrid=False, **PCT_AXIS)
    return fig


def rate_at_each_value(exp: str, feature: str, values: list[float], rates: list[float],
                       step: tuple[float, float] | None) -> go.Figure:
    """Churn rate at every value; the largest step is marked."""
    fig = go.Figure(go.Scatter(
        x=values, y=[r * 100 for r in rates], mode="lines+markers", name="Churn rate",
        line=dict(color=theme.EXPERIMENT_COLOUR[exp], width=2),
        hovertemplate=f"{feature} %{{x}}: %{{y:.1f}}% churned<extra></extra>"))
    if step is not None:
        fig.add_vrect(x0=step[0], x1=step[1], fillcolor=theme.CHURNED, opacity=0.15,
                      line_width=0, annotation_text="largest step",
                      annotation_position="top left")
    fig.update_layout(title=_exp_title(exp, f"churn rate at each value of {feature}"),
                      height=340, showlegend=False, margin=dict(l=60, r=20, t=80, b=50),
                      xaxis=dict(title=feature), yaxis=dict(title="Churn rate", **PCT_AXIS))
    return fig


def category_rates(exp: str, feature: str, values: list[str], rates: list[float],
                   lows: list[float], highs: list[float]) -> go.Figure:
    """Churn rate per category with its Wilson 95% CI."""
    fig = go.Figure(go.Bar(
        x=values, y=[r * 100 for r in rates], marker_color=theme.EXPERIMENT_COLOUR[exp],
        error_y=dict(type="data", symmetric=False,
                     array=[(h - r) * 100 for h, r in zip(highs, rates)],
                     arrayminus=[(r - lo) * 100 for r, lo in zip(rates, lows)],
                     color=theme.TEXT),
        customdata=[[lo * 100, h * 100] for lo, h in zip(lows, highs)],
        hovertemplate="%{x}: %{y:.1f}% churned (95% CI %{customdata[0]:.1f}–"
                      "%{customdata[1]:.1f}%)<extra></extra>"))
    fig.update_layout(title=_exp_title(exp, f"churn rate by {feature}"), height=340,
                      showlegend=False, margin=dict(l=60, r=20, t=80, b=50),
                      xaxis=dict(title=feature), yaxis=dict(title="Churn rate", **PCT_AXIS))
    return fig


def effect_sizes(exp: str, measure: str, features: list[str], values: list[float],
                 lows: list[float], highs: list[float]) -> go.Figure:
    """Dot and 95% CI for one effect-size measure, on its full scale."""
    full = [-1, 1] if "rank" in measure.lower() else [0, 1]
    fig = go.Figure(go.Scatter(
        x=values, y=features, mode="markers", marker=dict(size=9,
                                                          color=theme.EXPERIMENT_COLOUR[exp]),
        error_x=dict(type="data", symmetric=False,
                     array=[h - v for h, v in zip(highs, values)],
                     arrayminus=[v - lo for v, lo in zip(values, lows)], color=theme.TEXT),
        customdata=[[lo, h] for lo, h in zip(lows, highs)],
        hovertemplate="%{y}: %{x:.3f} (95% CI %{customdata[0]:.3f} to "
                      "%{customdata[1]:.3f})<extra></extra>"))
    if full[0] < 0:
        fig.add_vline(x=0, line_color=theme.MUTED, line_width=1)
    fig.update_layout(title=_exp_title(exp, measure), height=90 + 38 * len(features),
                      showlegend=False, margin=dict(l=130, r=20, t=80, b=50),
                      xaxis=dict(title=measure, range=full, showgrid=True,
                                 gridcolor=theme.BORDER, zeroline=False),
                      yaxis=dict(autorange="reversed", showgrid=False))
    return fig


def correlation_heatmap(exp: str, names: list[str], matrix: list[list[float]]) -> go.Figure:
    """Spearman correlations on a fixed −1 to 1 colour scale."""
    fig = go.Figure(go.Heatmap(
        z=matrix, x=names, y=names, zmin=-1, zmax=1, zmid=0,
        colorscale=[[0, "#3B6FB6"], [0.5, "#FFFFFF"], [1, "#C8553D"]],
        text=[[f"{v:.2f}" for v in row] for row in matrix], texttemplate="%{text}",
        textfont=dict(size=10), colorbar=dict(title="ρ"),
        hovertemplate="%{y} × %{x}: ρ = %{z:.3f}<extra></extra>"))
    fig.update_layout(title=_exp_title(exp, "Spearman correlations"), height=560,
                      margin=dict(l=130, r=20, t=80, b=120),
                      xaxis=dict(tickangle=-40, showgrid=False),
                      yaxis=dict(autorange="reversed", showgrid=False))
    return fig


def id_band_rates(exp: str, bands: list[int], rates: list[float], lows: list[float],
                  highs: list[float]) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=[str(b) for b in bands], y=[r * 100 for r in rates],
        marker_color=theme.EXPERIMENT_COLOUR[exp],
        error_y=dict(type="data", symmetric=False,
                     array=[(h - r) * 100 for h, r in zip(highs, rates)],
                     arrayminus=[(r - lo) * 100 for r, lo in zip(rates, lows)],
                     color=theme.TEXT),
        hovertemplate="Band %{x}: %{y:.1f}% churned<extra></extra>"))
    fig.update_layout(title=_exp_title(exp, "churn rate by position in the file"),
                      height=355, showlegend=False, margin=dict(l=60, r=20, t=80, b=75),
                      xaxis=dict(title="Tenth of the file, in CustomerID order<br>"
                                       "(1 = lowest IDs)",
                                 type="category"),
                      yaxis=dict(title="Churn rate", **PCT_AXIS))
    return fig


def effects_a_vs_b(measure: str, features: list[str], a: list[float], a_ci: list[tuple],
                   b: list[float], b_ci: list[tuple]) -> go.Figure:
    """Each feature's effect size in A and in B, each with its own 95% CI."""
    full = [-1, 1] if "rank" in measure.lower() else [0, 1]
    fig = go.Figure()
    for exp, vals, cis, shift in (("a", a, a_ci, -0.15), ("b", b, b_ci, 0.15)):
        e = paths.EXPERIMENTS[exp]
        fig.add_trace(go.Scatter(
            x=vals, y=[i + shift for i in range(len(features))], mode="markers",
            name=f"{e['label']} ({e['source']})",
            marker=dict(size=9, color=theme.EXPERIMENT_COLOUR[exp],
                        symbol="circle" if exp == "a" else "diamond"),
            error_x=dict(type="data", symmetric=False,
                         array=[c[1] - v for v, c in zip(vals, cis)],
                         arrayminus=[v - c[0] for v, c in zip(vals, cis)],
                         color=theme.EXPERIMENT_COLOUR[exp]),
            customdata=[[f, c[0], c[1]] for f, c in zip(features, cis)],
            hovertemplate="%{customdata[0]}: %{x:.3f} (95% CI %{customdata[1]:.3f} to "
                          "%{customdata[2]:.3f})<extra>" + e["label"] + "</extra>"))
    if full[0] < 0:
        fig.add_vline(x=0, line_color=theme.MUTED, line_width=1)
    fig.update_layout(title=f"Relationship with churn in each file<br>{measure}",
                      height=180 + 45 * len(features), margin=dict(l=130, r=20, t=125, b=50),
                      legend=dict(orientation="h", x=0, y=1.0, xanchor="left",
                                  yanchor="bottom"),
                      xaxis=dict(title=measure, range=full, showgrid=True,
                                 gridcolor=theme.BORDER, zeroline=False),
                      yaxis=dict(tickvals=list(range(len(features))), ticktext=features,
                                 autorange="reversed", showgrid=False))
    return fig


def shift_sizes(features: list[str], sizes: list[float], measures: list[str]) -> go.Figure:
    """How far each feature's distribution differs between the files (KS D or V)."""
    fig = go.Figure(go.Bar(
        x=sizes, y=[f"{f} ({m})" for f, m in zip(features, measures)], orientation="h",
        marker_color=theme.ACCENT, text=[f"{v:.3f}" for v in sizes], textposition="outside",
        cliponaxis=False, hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_layout(title="Difference between<br>the files' distributions", height=420,
                      showlegend=False, margin=dict(l=170, r=40, t=80, b=70),
                      xaxis=dict(title="KS D (numeric) or Cramér's V<br>(categorical); 0 = same",
                                 range=[0, max(0.5, max(sizes) * 1.25)], showgrid=True,
                                 gridcolor=theme.BORDER),
                      yaxis=dict(autorange="reversed", showgrid=False))
    return fig


def rules_both(rules: list[str], a: list[float], a_ci: list[tuple], b: list[float],
               b_ci: list[tuple]) -> go.Figure:
    """Churn rate among the rows each training-file rule flags, in each file."""
    fig = go.Figure()
    for exp, vals, cis in (("a", a, a_ci), ("b", b, b_ci)):
        e = paths.EXPERIMENTS[exp]
        fig.add_trace(go.Bar(
            y=[_wrap(r) for r in rules], x=[v * 100 for v in vals], orientation="h",
            name=f"{e['label']} ({e['source']})", marker_color=theme.EXPERIMENT_COLOUR[exp],
            error_x=dict(type="data", symmetric=False,
                         array=[(c[1] - v) * 100 for v, c in zip(vals, cis)],
                         arrayminus=[(v - c[0]) * 100 for v, c in zip(vals, cis)],
                         color=theme.TEXT),
            hovertemplate="%{y}: %{x:.1f}% churned<extra>" + e["label"] + "</extra>"))
    fig.update_layout(title="Churn rate among the rows<br>each rule flags", barmode="group",
                      height=200 + 52 * len(rules), margin=dict(l=10, r=20, t=125, b=70),
                      legend=dict(orientation="h", x=0, y=1.0, xanchor="left",
                                  yanchor="bottom"),
                      xaxis=dict(title="Churn rate among<br>flagged rows", **PCT_AXIS),
                      yaxis=dict(autorange="reversed", showgrid=False, automargin=True))
    return fig


def spend_decimals_by_block(blocks: list[str], stayed: list[float],
                            churned: list[float]) -> go.Figure:
    """Training file only: share of Total Spend values with decimals, by class, in each
    block of rows. The blocks are named; the CustomerID at the boundary is not shown."""
    fig = go.Figure()
    for name, vals, colour in (("Stayed", stayed, theme.STAYED),
                               ("Churned", churned, theme.CHURNED)):
        fig.add_trace(go.Bar(
            x=[_wrap(b, 18) for b in blocks], y=[v * 100 for v in vals], name=name,
            marker_color=colour,
            text=[fmt.pct(v) for v in vals], textposition="outside", cliponaxis=False,
            hovertemplate="%{x}, " + name.lower() + ": %{y:.1f}% with decimals<extra></extra>"))
    fig.update_layout(title=_exp_title("a", "Total Spend values with decimals, by block"),
                      barmode="group", height=400, margin=dict(l=60, r=20, t=110, b=60),
                      legend=dict(orientation="h", x=0, y=1.02, xanchor="left",
                                  yanchor="bottom"),
                      xaxis=dict(title="Block of rows in CustomerID order"),
                      yaxis=dict(title="Share with decimals", range=[0, 110],
                                 ticksuffix="%", tick0=0, dtick=20))
    return _edge_churned(fig)


# ------------------------------------------------------------------ step 6.5: Model Performance
#
# Within an experiment the final model is drawn in that experiment's colour and every
# other model in grey, so the selected model stands out without a second colour scheme.
# Score axes run over the metric's full range (0 to 1) unless a chart says otherwise.

OTHER_MODEL = "#9AA5B1"
LEGEND_TOP = dict(orientation="h", x=0, y=1.0, xanchor="left", yanchor="bottom")


def _model_colours(exp: str, names: list[str], final: str) -> list[str]:
    return [theme.EXPERIMENT_COLOUR[exp] if n == final else OTHER_MODEL for n in names]


def cv_scores(exp: str, metric: str, names: list[str], val: list[float], sd: list[float],
              train: list[float], final: str, lower_is_better: bool = False) -> go.Figure:
    """Mean validation score (filled dot, whiskers = fold SD) and mean training score
    (open diamond) for each model, over 5-fold CV on the training portion."""
    colours = _model_colours(exp, names, final)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=train, y=names, mode="markers", name="Training folds (mean)",
        marker=dict(symbol="diamond-open", size=10, color=colours, line=dict(width=2)),
        hovertemplate="%{y}: training %{x:.6f}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=val, y=names, mode="markers", name="Validation folds (mean ± SD)",
        marker=dict(size=10, color=colours),
        error_x=dict(type="data", array=sd, color=theme.TEXT, thickness=1.5),
        customdata=sd,
        hovertemplate="%{y}: validation %{x:.6f} (SD %{customdata:.6f})<extra></extra>"))
    top = 0.5 if lower_is_better else 1
    fig.update_layout(
        title=_exp_title(exp, f"cross-validation {metric}"),
        height=150 + 34 * len(names), margin=dict(l=10, r=20, t=135, b=50),
        legend=LEGEND_TOP,
        xaxis=dict(title=metric + (" (lower is better)" if lower_is_better else ""),
                   range=[0, top], showgrid=True, gridcolor=theme.BORDER),
        yaxis=dict(autorange="reversed", showgrid=False, automargin=True))
    return fig


def holdout_scores(exp: str, metrics: list[str], models: list[tuple[str, list[float], bool]]
                   ) -> go.Figure:
    """Grouped bars: each model's holdout score on each metric (0 to 1).

    models: (name, values in the order of `metrics`, is_final)."""
    fig = go.Figure()
    greys = iter(["#C5CDD6", OTHER_MODEL, "#616E7C"])
    for name, values, is_final in models:
        fig.add_trace(go.Bar(
            x=metrics, y=values, name=name,
            marker_color=theme.EXPERIMENT_COLOUR[exp] if is_final else next(greys),
            hovertemplate=name + ", %{x}: %{y:.4f}<extra></extra>"))
    fig.update_layout(title=_exp_title(exp, "holdout scores at a 0.5 cut-off"),
                      barmode="group", height=430, margin=dict(l=60, r=20, t=165, b=60),
                      legend=LEGEND_TOP, xaxis=dict(title="Metric"),
                      yaxis=dict(title="Holdout score", range=[0, 1.05], tick0=0, dtick=0.2))
    return fig


def _share(x: float) -> str:
    """A cell share to two decimals that never rounds a non-zero share to 0% or a
    partial one to 100%."""
    if 0 < x < 0.00005:
        return "<0.01%"
    if 0.99995 <= x < 1:
        return ">99.99%"
    return fmt.pct(x, 2)


def confusion_matrix(exp: str, title: str, tn: int, fp: int, fn: int, tp: int) -> go.Figure:
    """2 x 2 matrix: rows = actual class, columns = predicted class. Each cell shows its
    count and its share of the actual class; colour follows that share."""
    counts = [[tn, fp], [fn, tp]]
    totals = [tn + fp, fn + tp]
    share = [[c / t if t else 0 for c in row] for row, t in zip(counts, totals)]
    names = [["True negative", "False positive"], ["False negative", "True positive"]]
    text = [[f"{names[i][j]}<br><b>{fmt.count(counts[i][j])}</b><br>"
             f"{_share(share[i][j])} of actual" for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(
        z=share, x=["Predicted stayed", "Predicted churned"],
        y=["Actually stayed", "Actually churned"], zmin=0, zmax=1, showscale=False,
        colorscale=[[0, "#FFFFFF"], [1, theme.EXPERIMENT_COLOUR[exp]]],
        text=text, texttemplate="%{text}", textfont=dict(size=12),
        hovertemplate="%{y}, %{x}: %{text}<extra></extra>"))
    fig.update_layout(title=_exp_title(exp, title), height=330,
                      margin=dict(l=10, r=10, t=80, b=40),
                      xaxis=dict(side="bottom", showgrid=False),
                      yaxis=dict(autorange="reversed", showgrid=False, automargin=True))
    return fig


def threshold_curve(exp: str, thresholds: list[float], precision: list[float],
                    recall: list[float], f1: list[float], chosen: float,
                    zoom: bool = False) -> go.Figure:
    """Out-of-fold precision, recall and F1 of the final model at each saved threshold.
    The full 0-1 axis is the default; `zoom` narrows it to the range the values span."""
    fig = go.Figure()
    for name, ys, colour, dash in (("Precision", precision, theme.STAYED, "solid"),
                                   ("Recall", recall, theme.CHURNED, "dot"),   # not colour alone
                                   ("F1", f1, theme.EXPERIMENT_COLOUR[exp], "dash")):
        fig.add_trace(go.Scatter(x=thresholds, y=ys, name=name, mode="lines",
                                 line=dict(color=colour, width=2, dash=dash),
                                 hovertemplate=name + " at %{x:.2f}: %{y:.6f}<extra></extra>"))
    fig.add_vline(x=chosen, line_color=theme.TEXT, line_width=1.5,
                  annotation_text=f"chosen {chosen:g}", annotation_position="bottom right")
    fig.add_vline(x=0.5, line_color=theme.MUTED, line_width=1, line_dash="dot",
                  annotation_text="0.5", annotation_position="top left")
    values = precision + recall + f1
    lo = min(values)
    yrange = [max(0.0, lo - (1 - lo) * 0.1), 1.0005] if zoom else [0, 1.02]
    fig.update_layout(title=_exp_title(exp, "out-of-fold scores by threshold, final model"),
                      height=380, margin=dict(l=60, r=20, t=135, b=50), legend=LEGEND_TOP,
                      xaxis=dict(title="Threshold (probability to flag churn)", range=[0, 1]),
                      yaxis=dict(title="Score" + (" (zoomed axis)" if zoom else ""),
                                 range=yrange))
    return fig


def calibration(exp: str, title: str, series: list[tuple[str, list[float], list[float],
                                                          list[int], bool]]) -> go.Figure:
    """Reliability diagram: mean predicted probability against the observed churn rate
    in each of 10 bins. Marker area follows the bin's row count, so nearly empty bins
    look small. series: (model name, mean predicted, observed, rows per bin, is_final)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration",
                             line=dict(color=theme.MUTED, dash="dot", width=1),
                             hoverinfo="skip"))
    biggest = max(max(s[3]) for s in series)
    for name, pred, obs, n, is_final in series:
        sizes = [6 + 30 * (k / biggest) ** 0.5 for k in n]
        fig.add_trace(go.Scatter(
            x=pred, y=obs, mode="lines+markers", name=name,
            line=dict(color=theme.EXPERIMENT_COLOUR[exp] if is_final else OTHER_MODEL,
                      width=1.5),
            marker=dict(size=sizes, symbol="circle" if is_final else "square",
                        line=dict(color="white", width=1)),
            customdata=n,
            hovertemplate=name + ": predicted %{x:.3f}, observed %{y:.3f} "
                          "(%{customdata:,} rows)<extra></extra>"))
    fig.update_layout(title=_exp_title(exp, title), height=440,
                      margin=dict(l=60, r=20, t=165, b=50), legend=LEGEND_TOP,
                      xaxis=dict(title="Mean predicted probability in the bin", range=[0, 1]),
                      yaxis=dict(title="Observed churn rate in the bin", range=[0, 1.02]))
    return fig


def cv_holdout_difference(exp: str, metrics: list[str],
                          rows: list[tuple[str, list[float], list[float], bool]]) -> go.Figure:
    """Holdout minus mean CV validation score for each metric; whiskers show one fold SD
    either side of the difference. rows: (model, differences, fold SDs, is_final)."""
    fig = go.Figure()
    for i, (name, diffs, sds, is_final) in enumerate(rows):
        offset = (i - (len(rows) - 1) / 2) * 0.25
        fig.add_trace(go.Scatter(
            x=diffs, y=[k + offset for k in range(len(metrics))], mode="markers", name=name,
            marker=dict(size=9, color=theme.EXPERIMENT_COLOUR[exp] if is_final else
                        OTHER_MODEL, symbol="circle" if is_final else "square"),
            error_x=dict(type="data", array=sds, color=theme.TEXT, thickness=1),
            customdata=[[m, s] for m, s in zip(metrics, sds)],
            hovertemplate=name + ", %{customdata[0]}: %{x:+.4f} (fold SD "
                                 "%{customdata[1]:.4f})<extra></extra>"))
    fig.add_vline(x=0, line_color=theme.MUTED, line_width=1)
    span = max(0.004, max(abs(d) + s for _, ds, ss, _ in rows for d, s in zip(ds, ss)) * 1.2)
    fig.update_layout(title=_exp_title(exp, "holdout minus cross-validation"),
                      height=160 + 40 * len(metrics), margin=dict(l=10, r=20, t=135, b=50),
                      legend=LEGEND_TOP,
                      xaxis=dict(title="Holdout minus CV mean (0 = same)",
                                 range=[-span, span], zeroline=False),
                      yaxis=dict(tickvals=list(range(len(metrics))), ticktext=metrics,
                                 autorange="reversed", showgrid=False, automargin=True))
    return fig


def train_val_gaps(exp: str, names: list[str], gaps: list[float], final: str,
                   metric: str) -> go.Figure:
    """Mean training score minus mean validation score, per model."""
    fig = go.Figure(go.Bar(
        x=gaps, y=names, orientation="h", marker_color=_model_colours(exp, names, final),
        text=[f"{g:.4f}" for g in gaps], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.6f}<extra></extra>"))
    top = max(max(gaps) * 1.3, 0.005)
    fig.update_layout(title=_exp_title(exp, f"training minus validation {metric}"),
                      height=120 + 34 * len(names), showlegend=False,
                      margin=dict(l=10, r=30, t=80, b=50),
                      xaxis=dict(title=f"Gap in {metric} (0 = no overfitting)",
                                 range=[min(0, min(gaps) * 1.3), top]),
                      yaxis=dict(autorange="reversed", showgrid=False, automargin=True))
    return fig


def holdout_a_vs_b(metric: str, models: list[str], a: list[float], b: list[float]
                   ) -> go.Figure:
    """One metric for each model, each experiment on its own holdout."""
    fig = go.Figure()
    for exp, vals in (("a", a), ("b", b)):
        e = paths.EXPERIMENTS[exp]
        fig.add_trace(go.Bar(
            x=vals, y=models, orientation="h", name=f"{e['label']} ({e['source']})",
            marker_color=theme.EXPERIMENT_COLOUR[exp],
            text=[f"{v:.4f}" if v >= 0.99 else f"{v:.3f}" for v in vals],
            textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: %{x:.6f}<extra>" + e["label"] + "</extra>"))
    fig.update_layout(title=f"Holdout {metric}<br>each experiment on its own holdout",
                      barmode="group", height=160 + 60 * len(models),
                      margin=dict(l=10, r=40, t=125, b=50), legend=LEGEND_TOP,
                      xaxis=dict(title=f"Holdout {metric}", range=[0, 1.12]),
                      yaxis=dict(autorange="reversed", showgrid=False, automargin=True))
    return fig


# ------------------------------------------------------------------ step 6.6: Model Explainability

# Below the x-axis title, for legends that wrap to several lines on a phone.
LEGEND_BELOW = dict(orientation="h", x=0, xanchor="left", yref="container", y=0.01,
                    yanchor="bottom")
WEAK_COLOUR = "#C3CAD3"         # weak interactions: lighter than OTHER_MODEL
NEUTRAL_LINE = "#3E4C59"        # PDP over all rows


def shap_importance(exp: str, features: list[str], values: list[float], lows: list[float],
                    highs: list[float]) -> go.Figure:
    """Mean |SHAP| per feature with its bootstrap 95% CI, largest first."""
    fig = go.Figure(go.Bar(
        x=values, y=features, orientation="h", marker_color=theme.EXPERIMENT_COLOUR[exp],
        error_x=dict(type="data", symmetric=False,
                     array=[h - v for h, v in zip(highs, values)],
                     arrayminus=[v - lo for v, lo in zip(values, lows)],
                     color=theme.TEXT, thickness=1.2, width=3),
        hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
    fig.update_layout(title=_exp_title(exp, "mean |SHAP| with 95% CI"),
                      height=150 + 34 * len(features), showlegend=False,
                      margin=dict(l=10, r=50, t=80, b=50),
                      xaxis=dict(title="Mean |SHAP| (change in predicted probability)",
                                 range=[0, max(highs) * 1.25]),
                      yaxis=dict(autorange="reversed", showgrid=False, automargin=True))
    return fig


def signed_levels(exp: str, labels: list[str], values: list[float], title: str) -> go.Figure:
    """Signed mean SHAP per category level (or feature): toward churn in the churned
    colour, away from it in the stayed colour."""
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h",
        marker_color=[theme.CHURNED if v > 0 else theme.STAYED for v in values],
        text=[fmt.signed(v, 3) for v in values], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:+.4f}<extra></extra>"))
    span = max(abs(v) for v in values) * 1.45 or 0.01
    fig.update_layout(title=_exp_title(exp, title), height=150 + 30 * len(labels),
                      showlegend=False, margin=dict(l=10, r=30, t=80, b=50),
                      xaxis=dict(title="Mean SHAP (+ toward churn)",
                                 range=[-span, span], zeroline=True,
                                 zerolinecolor=theme.MUTED),
                      yaxis=dict(autorange="reversed", showgrid=False, automargin=True))
    return _edge_churned(fig)


def shap_by_value(exp: str, feature: str, x: list, y: list[float], rows: list[int],
                  step: tuple[float, float] | None, categorical: bool) -> go.Figure:
    """Mean SHAP of one feature at each value; marker size follows the rows."""
    big = max(rows) or 1
    fig = go.Figure(go.Scatter(
        x=x, y=y, mode="markers" if categorical else "lines+markers",
        line=dict(color=theme.EXPERIMENT_COLOUR[exp], width=2),
        marker=dict(color=theme.EXPERIMENT_COLOUR[exp],
                    size=[6 + 14 * (r / big) ** 0.5 for r in rows]),
        customdata=rows,
        hovertemplate=feature + " %{x}: mean SHAP %{y:+.3f} (%{customdata:,} rows)"
                      "<extra></extra>"))
    if step is not None:
        fig.add_vline(x=step[0], line_dash="dot", line_color=theme.MUTED)
        fig.add_annotation(x=step[0], y=1.0, yref="paper", text=f"largest step {step[1]}",
                           showarrow=False, xanchor="left", yanchor="bottom",
                           font=dict(size=11, color=theme.MUTED))
    fig.add_hline(y=0, line_color=theme.MUTED, line_width=1)
    fig.update_layout(title=_exp_title(exp, f"mean SHAP of {feature} at each value"),
                      height=380, showlegend=False, margin=dict(l=60, r=20, t=95, b=55),
                      xaxis=dict(title=feature, type="category" if categorical else None),
                      yaxis=dict(title="Mean SHAP (probability)"))
    return fig


def interaction_pairs(exp: str, pairs: list[str], values: list[float], lows: list[float],
                      highs: list[float], strengths: list[str]) -> go.Figure:
    """Mean |pair interaction| with its 95% CI, coloured by the pre-set strength label."""
    colour = {"clear": theme.EXPERIMENT_COLOUR[exp], "weak": WEAK_COLOUR,
              "negligible": theme.BORDER}
    fig = go.Figure()
    for label in ("clear", "weak", "negligible"):
        idx = [i for i, s in enumerate(strengths) if s == label]
        if not idx:
            continue
        fig.add_trace(go.Bar(
            x=[values[i] for i in idx], y=[pairs[i] for i in idx], orientation="h",
            name=label.capitalize(), marker_color=colour[label],
            marker_line=dict(color=theme.MUTED, width=0.5),
            error_x=dict(type="data", symmetric=False,
                         array=[highs[i] - values[i] for i in idx],
                         arrayminus=[values[i] - lows[i] for i in idx],
                         color=theme.TEXT, thickness=1, width=2),
            hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
    fig.update_layout(title=_exp_title(exp, f"strongest {len(pairs)} feature pairs"),
                      height=180 + 26 * len(pairs), barmode="overlay", showlegend=True,
                      margin=dict(l=10, r=20, t=135, b=50), legend=LEGEND_TOP,
                      xaxis=dict(title="Mean |pair total interaction|"),
                      yaxis=dict(categoryorder="array", categoryarray=pairs[::-1],
                                 showgrid=False, automargin=True))
    return fig


def interaction_share(exp: str, features: list[str], shares: list[float]) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=[s * 100 for s in shares], y=features, orientation="h",
        marker_color=theme.EXPERIMENT_COLOUR[exp],
        text=[fmt.pct(s, 0) for s in shares], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    fig.update_layout(title=_exp_title(exp, "share of each feature's effect from pairs"),
                      height=150 + 30 * len(features), showlegend=False,
                      margin=dict(l=10, r=30, t=80, b=50),
                      xaxis=dict(title="Interaction share (%)", **PCT_AXIS),
                      yaxis=dict(autorange="reversed", showgrid=False, automargin=True))
    return fig


def _shades(exp: str, n: int) -> list[str]:
    """n distinct shades of the experiment colour, light to dark, for ordered groups."""
    base = pc.hex_to_rgb(theme.EXPERIMENT_COLOUR[exp])
    light = tuple(c + (255 - c) * 0.6 for c in base)
    dark = tuple(c * 0.45 for c in base)
    if n <= 1:
        return [theme.EXPERIMENT_COLOUR[exp]]
    half = (n + 1) // 2
    first = pc.n_colors(light, base, half + 1 if n > half else half)[:half]
    rest = pc.n_colors(base, dark, n - half + 1)[1:]
    return [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in first + rest]


def pdp_curves(exp: str, feature: str, curves: list[tuple[str, list, list[float]]],
               threshold: float, categorical: bool) -> go.Figure:
    """The PDP over all rows (dark) and within each partner group (experiment colour
    shades), on the predicted-probability scale."""
    fig = go.Figure()
    shades = _shades(exp, sum(name != "all rows" for name, _, _ in curves))
    k = 0
    for name, x, y in curves:
        main = name == "all rows"
        fig.add_trace(go.Scatter(
            x=x, y=y, name="PDP, all rows" if main else name,
            mode="markers+lines" if categorical else "lines",
            line=dict(color=NEUTRAL_LINE if main else shades[k],
                      width=3.5 if main else 2, dash="dot" if main else "solid"),
            hovertemplate=(name + ", " + feature
                           + " %{x}: %{y:.3f}<extra></extra>")))
        if not main:
            k += 1
    fig.add_hline(y=threshold, line_dash="dash", line_color=theme.TEXT, line_width=1,
                  annotation_text=f"threshold {threshold:g}", annotation_position="top left",
                  annotation_font=dict(size=11, color=theme.MUTED))
    fig.update_layout(title=_exp_title(exp, f"partial dependence of {feature}"),
                      height=560, margin=dict(l=60, r=20, t=95, b=150),
                      legend=LEGEND_BELOW,
                      xaxis=dict(title=feature, type="category" if categorical else None),
                      yaxis=dict(title="Mean predicted churn probability", range=[0, 1.02]))
    return fig


def pdp_row_shares(exp: str, labels: list[str], unaffected: list[float], same: list[float],
                   opposite: list[float]) -> go.Figure:
    """At each feature's largest PDP step: share of rows that don't move, move with the
    PDP, or move against it."""
    fig = go.Figure()
    # The light grey fill is only 1.2:1 on white, so its bars get a MUTED outline
    # (5.2:1). A darker fill would sit too close to B's purple in the same stack.
    for name, vals, colour in (("Moves < 0.01", unaffected, theme.BORDER),
                               ("Moves with the PDP", same, theme.EXPERIMENT_COLOUR[exp]),
                               ("Moves against it", opposite, theme.CHURNED)):
        edge = dict(line=dict(color=theme.MUTED, width=1)) if colour == theme.BORDER else {}
        fig.add_trace(go.Bar(x=[v * 100 for v in vals], y=labels, orientation="h", name=name,
                             marker=dict(color=colour, **edge),
                             hovertemplate="%{y}: %{x:.1f}% " + name.lower()
                                           + "<extra></extra>"))
    fig.update_layout(title=_exp_title(exp, "how rows respond at the PDP's largest step"),
                      barmode="stack", height=260 + 32 * len(labels),
                      margin=dict(l=10, r=20, t=95, b=150),
                      legend={**LEGEND_BELOW, "traceorder": "normal"},
                      xaxis=dict(title="Share of rows (%)", **PCT_AXIS),
                      yaxis=dict(autorange="reversed", showgrid=False, automargin=True))
    return _edge_churned(fig)


def crossing_shares(exp: str, features: list[str], groups: list[tuple[str, list[float]]]
                    ) -> go.Figure:
    """Share of rows in each outcome group that one feature alone can move across the
    threshold."""
    colours = [theme.CHURNED, theme.STAYED]
    fig = go.Figure()
    for (name, vals), colour in zip(groups, colours):
        fig.add_trace(go.Bar(x=[v * 100 for v in vals], y=features, orientation="h",
                             name=name, marker_color=colour,
                             hovertemplate="%{y}: %{x:.1f}%<extra>" + name + "</extra>"))
    fig.update_layout(title=_exp_title(exp, "rows one feature alone can move<br>"
                                            "across the threshold"),
                      barmode="group", height=200 + 44 * len(features),
                      margin=dict(l=10, r=20, t=165, b=50), legend=LEGEND_TOP,
                      xaxis=dict(title="Share of the group (%)", **PCT_AXIS),
                      yaxis=dict(autorange="reversed", showgrid=False, automargin=True))
    return _edge_churned(fig)


def method_agreement(exp: str, features: list[str], path: list[float],
                     interventional: list[float]) -> go.Figure:
    fig = go.Figure()
    for name, vals, colour in (("Path-dependent", path, theme.EXPERIMENT_COLOUR[exp]),
                               ("Interventional", interventional, OTHER_MODEL)):
        fig.add_trace(go.Bar(x=vals, y=features, orientation="h", name=name,
                             marker_color=colour,
                             hovertemplate="%{y}: %{x:.4f}<extra>" + name + "</extra>"))
    fig.update_layout(title=_exp_title(exp, "mean |SHAP| under the two TreeSHAP methods"),
                      barmode="group", height=230 + 40 * len(features),
                      margin=dict(l=10, r=20, t=165, b=50), legend=LEGEND_TOP,
                      xaxis=dict(title="Mean |SHAP| (500 rows)"),
                      yaxis=dict(autorange="reversed", showgrid=False, automargin=True))
    return fig


def importance_a_vs_b(features: list[str], a: list[float], b: list[float]) -> go.Figure:
    """Mean |SHAP| per feature, each experiment's own model on its own rows."""
    fig = go.Figure()
    for exp, vals in (("a", a), ("b", b)):
        e = paths.EXPERIMENTS[exp]
        fig.add_trace(go.Bar(x=vals, y=features, orientation="h",
                             name=f"{e['label']} ({e['source']})",
                             marker_color=theme.EXPERIMENT_COLOUR[exp],
                             hovertemplate="%{y}: %{x:.4f}<extra>" + e["label"] + "</extra>"))
    fig.update_layout(title="Mean |SHAP|<br>each experiment's own model and rows",
                      barmode="group", height=260 + 44 * len(features),
                      margin=dict(l=10, r=20, t=165, b=50), legend=LEGEND_TOP,
                      xaxis=dict(title="Mean |SHAP| (probability)"),
                      yaxis=dict(autorange="reversed", showgrid=False, automargin=True))
    return fig


# ------------------------------------------------------------------ step 6.7: Experiment A vs B

def _exp_name(exp: str) -> str:
    e = paths.EXPERIMENTS[exp]
    return f"{e['label']} ({e['source']})"


def rate_by_value_a_vs_b(feature: str, values: list, a: list[float], b: list[float],
                         categorical: bool) -> go.Figure:
    """Churn rate at each saved value of one feature, in each file. The y axis is always
    0-100% so the two files are drawn on the same scale as every other rate chart."""
    fig = go.Figure()
    for exp, vals in (("a", a), ("b", b)):
        colour = theme.EXPERIMENT_COLOUR[exp]
        common = dict(name=_exp_name(exp), y=[v * 100 for v in vals],
                      hovertemplate=f"{feature} %{{x}}: %{{y:.1f}}% churned<extra>"
                                    + paths.EXPERIMENTS[exp]["label"] + "</extra>")
        if categorical:
            fig.add_trace(go.Bar(x=[str(v) for v in values], marker_color=colour, **common))
        else:
            fig.add_trace(go.Scatter(x=values, mode="lines+markers", marker=dict(
                size=5, color=colour, symbol="circle" if exp == "a" else "diamond"),
                line=dict(color=colour, width=2), **common))
    fig.update_layout(title=f"Churn rate at each value of {feature}<br>in each file",
                      barmode="group", height=500, margin=dict(l=10, r=20, t=165, b=60),
                      legend=LEGEND_TOP,
                      xaxis=dict(title=feature, showgrid=False,
                                 type="category" if categorical else "linear"),
                      yaxis=dict(title="Churn rate (%)", **PCT_AXIS, showgrid=True,
                                 gridcolor=theme.BORDER))
    return fig


def rank_a_vs_b(title: str, features: list[str], a: list[int], b: list[int]) -> go.Figure:
    """Each feature's rank (1 = most important) in A and in B, joined by a line so a large
    move between the files is easy to see. The axis always runs from 1 to the number of
    features."""
    n = len(features)
    fig = go.Figure()
    for i, (ra, rb) in enumerate(zip(a, b)):
        fig.add_trace(go.Scatter(x=[ra, rb], y=[i, i], mode="lines", showlegend=False,
                                 line=dict(color=theme.BORDER, width=3), hoverinfo="skip"))
    for exp, vals in (("a", a), ("b", b)):
        fig.add_trace(go.Scatter(
            x=vals, y=list(range(n)), mode="markers", name=_exp_name(exp),
            marker=dict(size=12, color=theme.EXPERIMENT_COLOUR[exp],
                        symbol="circle" if exp == "a" else "diamond"),
            customdata=features,
            hovertemplate="%{customdata}: rank %{x}<extra>"
                          + paths.EXPERIMENTS[exp]["label"] + "</extra>"))
    fig.update_layout(title=title, height=230 + 40 * n,
                      margin=dict(l=10, r=20, t=165, b=55), legend=LEGEND_TOP,
                      xaxis=dict(title="Rank (1 = largest)", range=[0.5, n + 0.5], dtick=1,
                                 showgrid=True, gridcolor=theme.BORDER, zeroline=False),
                      yaxis=dict(tickvals=list(range(n)), ticktext=features,
                                 autorange="reversed", showgrid=False, automargin=True))
    return fig


def error_rates_a_vs_b(models: list[str], a: list[tuple[int, int]],
                       b: list[tuple[int, int]]) -> go.Figure:
    """Holdout error rate at 0.5 of each model, each experiment on its own holdout.

    a, b: (errors, holdout rows) per model. The axis starts at 0 and is the same for both
    experiments, so a near-zero bar is drawn as near zero and labelled with its value.
    """
    fig = go.Figure()
    top = 0.0
    for exp, pairs in (("a", a), ("b", b)):
        rates = [e / n * 100 for e, n in pairs]
        top = max(top, *rates)
        labels = [fmt.pct(e / n, 3 if e / n < 0.001 else 1) for e, n in pairs]
        counts = [f"{fmt.count(e)} of {fmt.count(n)} holdout rows" for e, n in pairs]
        fig.add_trace(go.Bar(
            x=rates, y=models, orientation="h", name=_exp_name(exp),
            marker_color=theme.EXPERIMENT_COLOUR[exp], text=labels, textposition="outside",
            cliponaxis=False, customdata=counts,
            hovertemplate="%{y}: %{text} (%{customdata})<extra>"
                          + paths.EXPERIMENTS[exp]["label"] + "</extra>"))
    fig.update_layout(title="Holdout error rate at 0.5<br>each experiment on its own holdout",
                      barmode="group", height=230 + 70 * len(models),
                      margin=dict(l=10, r=40, t=165, b=55), legend=LEGEND_TOP,
                      xaxis=dict(title="Holdout error rate (%)", range=[0, top * 1.3],
                                 ticksuffix="%", showgrid=True, gridcolor=theme.BORDER),
                      yaxis=dict(autorange="reversed", showgrid=False, automargin=True))
    return fig


def share_a_vs_b(title: str, xtitle: str, features: list[str], a: list[float | None],
                 b: list[float | None]) -> go.Figure:
    """A share (0-1) per feature in A and in B, on a fixed 0-100% axis. None leaves the
    bar out (for a value that is not saved, or a group that is hidden)."""
    fig = go.Figure()
    for exp, vals in (("a", a), ("b", b)):
        fig.add_trace(go.Bar(
            x=[None if v is None else v * 100 for v in vals], y=[_wrap(f) for f in features],
            orientation="h",
            name=_exp_name(exp), marker_color=theme.EXPERIMENT_COLOUR[exp],
            hovertemplate="%{y}: %{x:.1f}%<extra>" + paths.EXPERIMENTS[exp]["label"]
                          + "</extra>"))
    top = 140 + 25 * title.count("<br>")      # room for every title line and the legend
    fig.update_layout(title=title, barmode="group", height=top + 70 + 44 * len(features),
                      margin=dict(l=10, r=20, t=top, b=55), legend=LEGEND_TOP,
                      xaxis=dict(title=xtitle, **PCT_AXIS, showgrid=True,
                                 gridcolor=theme.BORDER),
                      yaxis=dict(autorange="reversed", showgrid=False, automargin=True))
    return fig


# ------------------------------------------------------------------ step 6.8: Prediction Laboratory

def lab_probability(exp: str, probability: float, threshold: float, label: str
                    ) -> go.Figure:
    """One model's output on a fixed 0-1 track, with that model's own threshold marked.

    The bar is the model output; the dashed line is where the class changes. Each model
    gets its own chart: the two outputs are never drawn on one axis as if comparable.
    """
    colour = theme.EXPERIMENT_COLOUR[exp]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[1], y=[""], orientation="h", marker_color=theme.BORDER,
                         hoverinfo="skip", showlegend=False, width=0.5))
    fig.add_trace(go.Bar(x=[probability], y=[""], orientation="h", marker_color=colour,
                         width=0.5, showlegend=False, text=[label], textposition="none",
                         hovertemplate="Model output: %{text}<extra></extra>"))
    fig.add_shape(type="line", x0=threshold, x1=threshold, y0=-0.45, y1=0.45,
                  line=dict(color=theme.TEXT, width=2, dash="dash"))
    fig.add_annotation(x=threshold, y=0.45, yanchor="bottom", showarrow=False,
                       text=f"threshold {threshold:g}", font=dict(size=12))
    fig.update_layout(barmode="overlay", height=150, margin=dict(l=10, r=15, t=30, b=45),
                      xaxis=dict(title="Model output (0 to 1)", range=[0, 1], dtick=0.1,
                                 showgrid=False, zeroline=False, fixedrange=True),
                      yaxis=dict(showticklabels=False, fixedrange=True))
    return fig
