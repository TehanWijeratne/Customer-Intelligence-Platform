"""Colours, the Plotly chart template and a small amount of page CSS.

The A, B and class colours are the ones used in every saved Phase 2-4 figure, so the
Plotly charts and the PNGs agree. Text contrast (WCAG) on white is noted next to each
text colour; the A teal is too light for text, so A labels use A_TEXT.
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

# Interface
BACKGROUND = "#FFFFFF"
SURFACE = "#F5F7FA"          # sidebar, cards
BORDER = "#E3E8EF"
TEXT = "#1F2933"             # 14.8:1
MUTED = "#616E7C"            # 5.2:1 on white, 4.9:1 on SURFACE
ACCENT = "#1F4E79"           # 8.7:1; links, active navigation, buttons
NOTICE_BG = "#FFF8E6"
NOTICE_TEXT = "#8A6100"      # 5.2:1 on NOTICE_BG
ERROR = "#B42318"            # 6.6:1

# Experiments (fixed by the saved figures)
A = "#2A9D8F"                # bars and lines only (3.3:1 as text: too light)
A_TEXT = "#1F7A70"           # 5.2:1, for A text labels
B = "#8E5EA2"                # 4.9:1, usable for text as it is
B_TEXT = B
EXPERIMENT_COLOUR = {"a": A, "b": B}
EXPERIMENT_TEXT_COLOUR = {"a": A_TEXT, "b": B_TEXT}

# Classes (fixed by the saved figures)
STAYED = "#4C72B0"
CHURNED = "#DD8452"
# The churned orange is 2.8:1 on white, below the 3:1 asked of chart marks. Orange
# marks get a 1 px edge in this darker shade of the same hue (3.7:1), so the fill stays
# the colour used in the saved research figures.
CHURNED_EDGE = "#D36629"

FONT_SIZES = {"title": 28, "section": 20, "body": 16, "caption": 13}
MAX_CONTENT_WIDTH = 1200

TEMPLATE_NAME = "cip"


def _template() -> go.layout.Template:
    axis = dict(showline=True, linecolor=BORDER, ticks="outside", tickcolor=BORDER,
                tickfont=dict(size=13, color=TEXT), title=dict(font=dict(size=13, color=TEXT)),
                zeroline=False)
    return go.layout.Template(layout=go.Layout(
        font=dict(family="sans-serif", size=13, color=TEXT),
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,
        colorway=[A, B, STAYED, CHURNED, ACCENT, MUTED],
        xaxis=dict(axis, showgrid=False),
        yaxis=dict(axis, showgrid=True, gridcolor=BORDER),   # grid on the value axis only
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(size=13)),
        margin=dict(l=60, r=20, t=50, b=50),
        hoverlabel=dict(bgcolor=BACKGROUND, bordercolor=BORDER, font=dict(color=TEXT)),
        # Pinned to the top edge: Plotly's automatic position centres the title in the
        # top margin, where a legend placed above the plot can run into its second line.
        title=dict(font=dict(size=16, color=TEXT), x=0, xanchor="left",
                   y=1, yref="container", yanchor="top", pad=dict(t=20)),
    ))


def register_plotly_template() -> None:
    """Make 'cip' the default Plotly template (safe to call more than once)."""
    pio.templates[TEMPLATE_NAME] = _template()
    pio.templates.default = TEMPLATE_NAME


# Small CSS additions. Streamlit's theme (.streamlit/config.toml) does the rest.
PAGE_CSS = f"""
<style>
.block-container {{ max-width: {MAX_CONTENT_WIDTH}px; padding-top: 2rem; }}
h1 {{ font-size: {FONT_SIZES['title']}px !important; }}
h2, h3 {{ font-size: {FONT_SIZES['section']}px !important; }}
/* Hierarchy comes from size, not weight: Streamlit's headings default to 700. */
h1, h2, h3 {{ font-weight: 500 !important; }}
/* Streamlit's chart theme sets chart titles in bold; keep them at the heading weight. */
.js-plotly-plot .gtitle, .js-plotly-plot .gtitle tspan {{ font-weight: 500 !important; }}
[data-testid="stMetricValue"], .cip-num {{ font-variant-numeric: tabular-nums; }}
.cip-badge {{
  display: inline-block; border: 1px solid {MUTED}; border-radius: 4px; color: {MUTED};
  font-size: 12px; font-weight: 600; line-height: 1; padding: 3px 6px; margin-right: 6px;
  vertical-align: middle; cursor: help;
}}
.cip-tag {{ font-weight: 500; }}
.cip-notice {{
  background: {NOTICE_BG}; color: {NOTICE_TEXT}; border-radius: 6px;
  padding: 0.75rem 1rem; margin: 0.5rem 0 1rem 0; font-size: 15px;
}}
.cip-source {{ color: {MUTED}; font-size: {FONT_SIZES['caption']}px; margin-top: 0.25rem; }}
.cip-source code {{ color: {MUTED}; font-size: 12px; }}
.cip-sidebar-subtitle {{ color: {MUTED}; font-size: 14px; margin: -0.5rem 0 0.75rem 0; }}
.cip-nav-group {{
  color: {MUTED}; font-size: 13px; font-weight: 500; margin: 0.5rem 0 0 0; padding-bottom: 0.4rem;
}}
.cip-sidebar-footer {{ color: {MUTED}; font-size: {FONT_SIZES['caption']}px; }}
.cip-lead {{ font-size: 18px; line-height: 1.5; color: {TEXT}; margin-bottom: 0.25rem; }}
.cip-exp-heading {{ font-size: 17px; margin-bottom: 0.25rem; }}
.cip-claim {{ font-size: 16px; margin: 0.1rem 0 0.35rem 0; }}
.cip-kicker {{ color: {MUTED}; font-size: 14px; font-weight: 500; margin-bottom: 0.1rem; }}
.cip-stat {{ margin-bottom: 0.6rem; }}
.cip-stat-label {{ color: {MUTED}; font-size: 14px; }}
.cip-stat-value {{ font-size: 20px; font-weight: 500; line-height: 1.25; color: {TEXT}; }}
.cip-stat-sub {{ color: {MUTED}; font-size: {FONT_SIZES['caption']}px; line-height: 1.35; }}
/* Links inside a page wrap instead of being cut off with an ellipsis on a phone. */
[data-testid="stMain"] [data-testid="stPageLink-NavLink"] span,
[data-testid="stMain"] [data-testid="stPageLink-NavLink"] p {{
  white-space: normal; overflow: visible;
}}
@media (max-width: 640px) {{
  .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
  .cip-lead {{ font-size: 16px; }}
}}
</style>
"""
