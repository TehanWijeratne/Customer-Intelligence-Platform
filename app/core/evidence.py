"""Evidence labels used on every page.

The wording is copied from the Stage 5 report ("How to read the claims",
reports/explainability/stage5_comparative_report.md), so the app and the report use
the same definitions. A test checks that they still match.
"""

from __future__ import annotations

from dataclasses import dataclass

SOURCE = "reports/explainability/stage5_comparative_report.md"


@dataclass(frozen=True)
class EvidenceLabel:
    code: str
    name: str
    meaning: str


LABELS: dict[str, EvidenceLabel] = {
    "O": EvidenceLabel(
        "O", "Observed",
        "A count, rate or setting read directly from a saved output. No inference."),
    "S": EvidenceLabel(
        "S", "Statistical",
        "An estimate with an uncertainty measure (CI, bootstrap, test) from Phases 2–4."),
    "M": EvidenceLabel(
        "M", "Model-derived",
        "A statement about how a fitted model behaves (SHAP, PDP/ICE, permutation, "
        "threshold crossing). It describes the model, not customers."),
    "H": EvidenceLabel(
        "H", "Hypothesis",
        "My interpretation. It fits the evidence but I have not tested it independently."),
}


def label(code: str) -> EvidenceLabel:
    try:
        return LABELS[code.upper()]
    except KeyError:
        raise KeyError(f"Unknown evidence label {code!r}; use one of O, S, M, H") from None
