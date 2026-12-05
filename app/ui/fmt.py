"""Number and name formatting used on every page (architecture section 7.3).

No Streamlit import here. Fixed rules:
- counts with thousands separators;
- rates as percentages, 1 decimal unless the caller needs more to show a difference;
- effect sizes and rank correlations with a true minus sign.
"""

from __future__ import annotations

MINUS = "−"
DASH = "–"

# Model codes in the saved outputs, and how the pages name them.
MODEL_NAMES = {
    "dummy_majority": "majority-class baseline",
    "logistic_regression": "logistic regression",
    "logistic_regression_tuned": "tuned logistic regression",
    "decision_tree": "decision tree",
    "random_forest": "random forest",
    "random_forest_tuned": "tuned random forest",
    "hist_gradient_boosting": "HistGradientBoosting",
    "hist_gradient_boosting_tuned": "tuned HistGradientBoosting",
    "xgboost": "XGBoost",
}


def count(n: int | float) -> str:
    return f"{int(round(n)):,}"


def pct(rate: float, decimals: int = 1) -> str:
    return f"{rate * 100:.{decimals}f}%"


def pct_range(low: float, high: float, decimals: int = 1) -> str:
    return f"{low * 100:.{decimals}f}{DASH}{high * 100:.{decimals}f}%"


def num(x: float, decimals: int = 3) -> str:
    return f"{x:.{decimals}f}".replace("-", MINUS)


def signed(x: float, decimals: int = 3) -> str:
    """+0.223 / −0.060: used where the direction of an effect is the point."""
    return (f"{x:+.{decimals}f}").replace("-", MINUS)


def num_range(low: float, high: float, decimals: int = 2) -> str:
    a, b = num(low, decimals), num(high, decimals)
    return a if a == b else f"{a}{DASH}{b}"


def model_name(code: str) -> str:
    return MODEL_NAMES.get(code, code)


def listing(items) -> str:
    items = [str(i) for i in items]
    if not items:
        return "none"
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]
