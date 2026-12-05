"""Step 6.1: the evidence labels match the Stage 5 report word for word."""

import pytest

from app.core import evidence
from app_helpers import ROOT

REPORT = ROOT / evidence.SOURCE


@pytest.mark.skipif(not REPORT.exists(), reason="needs the Stage 5 report")
@pytest.mark.parametrize("code", ["O", "S", "M", "H"])
def test_label_matches_report(code):
    lab = evidence.LABELS[code]
    row = f"| **[{lab.code}] {lab.name}** | {lab.meaning} |"
    assert row in REPORT.read_text(encoding="utf-8")


def test_label_lookup():
    assert evidence.label("m").name == "Model-derived"
    assert "not customers" in evidence.label("M").meaning
    with pytest.raises(KeyError):
        evidence.label("X")
