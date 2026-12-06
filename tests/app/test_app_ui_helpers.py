"""Step 6.3: number formatting and the error-rate chart."""

import pytest

from app.ui import charts, fmt


def test_formatting_rules():
    assert fmt.count(88167) == "88,167"
    assert fmt.pct(0.5671071972996515) == "56.7%"
    assert fmt.pct(0.9999682418699187, 3) == "99.997%"
    assert fmt.pct_range(0.5656, 0.5686) == "56.6–56.9%"
    assert fmt.signed(-0.0601734) == "−0.060" and fmt.signed(0.222707) == "+0.223"
    assert fmt.num(-0.979, 2) == "−0.98"
    assert fmt.num_range(0.975758, 0.987879) == "0.98–0.99"
    assert fmt.num_range(1.0, 1.0) == "1.00"
    assert fmt.listing(["a", "b", "c"]) == "a, b and c" and fmt.listing([]) == "none"
    assert fmt.model_name("random_forest_tuned") == "tuned random forest"
    assert fmt.model_name("unknown_model") == "unknown_model"


def test_error_rate_chart_draws_the_given_numbers_only():
    fig = charts.holdout_error_rates("b", [("Majority", 6099, 12875), ("Linear", 2227, 12875),
                                           ("Forest", 4, 12875)])
    bar = fig.data[0]
    assert list(bar.x) == pytest.approx([6099 / 12875 * 100, 2227 / 12875 * 100,
                                         4 / 12875 * 100])
    assert list(bar.text) == ["47.4%", "17.3%", "0.031%"]
    assert "Experiment B (testing file)" in fig.layout.title.text
    assert bar.marker.color == "#8E5EA2"


def test_wrapped_chart_labels_keep_their_text():
    """Step 6.9: long labels are broken over lines for phones, never shortened."""
    for label in ("Age > 50", "Contract Length == Monthly",
                  "Support Calls >= 2 and Age < 10 x Support Calls",
                  "Usage Frequency < 10 and Tenure 12-24", "Before the batch boundary"):
        for width in (18, 26):
            wrapped = charts._wrap(label, width)
            assert wrapped.replace("<br>", " ") == label
    assert charts._wrap("Age > 50") == "Age > 50"
    # A two-condition rule breaks after its "and", so no condition is split.
    assert charts._wrap("Usage Frequency < 10 and Tenure 12-24") == \
        "Usage Frequency < 10 and<br>Tenure 12-24"


def test_chart_titles_are_pinned_to_the_top():
    """Step 6.9: with the title at the top edge, a legend above the plot can't run into
    the title's second line (seen on phones before this step)."""
    from app.ui import theme
    theme.register_plotly_template()
    title = charts.holdout_a_vs_b("F1", ["m"], [0.5], [0.4]).layout.template.layout.title
    assert (title.y, title.yref, title.yanchor) == (1, "container", "top")


def _contrast(a: str, b: str) -> float:
    def lum(h):
        c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_orange_bars_have_an_edge_that_stands_out():
    """Step 6.9: the churned orange (2.8:1 on white) keeps its fill, the colour of the
    saved figures, and gets a darker edge of the same hue that reaches 3:1."""
    from app.ui import theme
    assert _contrast(theme.CHURNED, theme.BACKGROUND) < 3
    assert _contrast(theme.CHURNED_EDGE, theme.BACKGROUND) >= 3
    fig = charts.target_distribution("a", 100, 50)
    assert list(fig.data[0].marker.color) == [theme.STAYED, theme.CHURNED]
    assert list(fig.data[0].marker.line.color) == [theme.STAYED, theme.CHURNED_EDGE]
    fig = charts.spend_decimals_by_block(["x"], [0.5], [0.4])
    assert fig.data[0].marker.line.color is None                  # stayed: untouched
    assert fig.data[1].marker.line.color == theme.CHURNED_EDGE
    fig = charts.signed_levels("b", ["p", "q"], [0.2, -0.1], "t")
    assert list(fig.data[0].marker.line.color) == [theme.CHURNED_EDGE, theme.STAYED]
    fig = charts.pdp_row_shares("a", ["f"], [0.5], [0.3], [0.2])
    assert [t.marker.line.color for t in fig.data] == [theme.MUTED, None, theme.CHURNED_EDGE]
    fig = charts.crossing_shares("a", ["f"], [("g1", [0.5]), ("g2", [0.2])])
    assert [t.marker.line.color for t in fig.data] == [theme.CHURNED_EDGE, None]


def test_light_grey_bars_have_an_outline_that_stands_out():
    """Step 6.9: the 'Moves < 0.01' bars keep their light grey fill (1.2:1 on white) and
    get a MUTED outline that reaches 3:1 on the background and on the fill itself. The
    other two segments keep their colours."""
    from app.ui import theme
    assert _contrast(theme.BORDER, theme.BACKGROUND) < 3
    assert _contrast(theme.MUTED, theme.BACKGROUND) >= 3
    assert _contrast(theme.MUTED, theme.BORDER) >= 3
    for exp in ("a", "b"):
        fig = charts.pdp_row_shares(exp, ["f", "g"], [0.5, 0.4], [0.3, 0.4], [0.2, 0.2])
        grey, moved, against = fig.data
        assert grey.name == "Moves < 0.01"
        assert grey.marker.color == theme.BORDER
        assert grey.marker.line.color == theme.MUTED and grey.marker.line.width >= 1
        assert moved.marker.color == theme.EXPERIMENT_COLOUR[exp]
        assert moved.marker.line.color is None
        assert against.marker.color == theme.CHURNED


def test_recall_line_is_not_told_apart_by_colour_alone():
    fig = charts.threshold_curve("a", [0.1, 0.5], [0.9, 0.95], [0.99, 0.9], [0.94, 0.92],
                                 0.18)
    dashes = {t.name: t.line.dash for t in fig.data}
    assert len(set(dashes.values())) == 3, dashes
