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
