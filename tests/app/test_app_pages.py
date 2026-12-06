"""Step 6.1: the app starts, every page renders, failures are contained, nothing is written.

Pages are rendered with Streamlit's own test harness (AppTest). The entry file is run
as the real app; each page is also run on its own, because AppTest can only switch to
file-based pages and these pages are functions registered with st.navigation.
"""

import shutil

import pytest
from streamlit.testing.v1 import AppTest

from app_helpers import ROOT, fingerprint, needs_outputs

ENTRY = str(ROOT / "app" / "streamlit_app.py")
VIEWS = ["overview", "data_intelligence", "model_performance", "explainability",
         "comparison", "prediction_lab", "methodology"]
TIMEOUT = 60


def _page_script(root: str, module: str) -> None:
    import sys
    for p in (root, root + "/src"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import importlib

    from app.ui import theme
    import streamlit as st
    st.markdown(theme.PAGE_CSS, unsafe_allow_html=True)
    importlib.import_module(f"app.views.{module}").render()


def _run_page(module: str) -> AppTest:
    return AppTest.from_function(_page_script, args=(str(ROOT), module),
                                 default_timeout=TIMEOUT).run()


def _texts(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [m.value for m in at.caption]
    parts += [m.value for m in at.info] + [m.value for m in at.warning]
    return "\n".join(str(p) for p in parts)


def test_entry_starts_with_overview_and_sidebar():
    at = AppTest.from_file(ENTRY, default_timeout=TIMEOUT).run()
    assert not at.exception
    assert [t.value for t in at.title] == ["Executive Overview"]
    side = "\n".join(m.value for m in at.sidebar.markdown)
    assert "Customer Intelligence Platform" in side
    assert "Customer Churn Prediction &amp; Explainability" in side \
        or "Customer Churn Prediction & Explainability" in side
    assert "Synthetic Kaggle dataset · research demo" in side


@needs_outputs
@pytest.mark.parametrize("module", VIEWS)
def test_page_renders_without_errors_or_problems(module):
    at = _run_page(module)
    assert not at.exception
    assert len(at.title) == 1
    assert not at.warning, [w.value for w in at.warning]     # every saved output passed
    assert not at.error


def test_laboratory_notice_is_present():
    at = _run_page("prediction_lab")
    assert "Experimental demonstration." in _texts(at)
    assert "must not be used for decisions about real customers" in _texts(at)


def test_explainability_page_carries_the_model_label():
    assert "describes the model, not customers" in _texts(_run_page("explainability"))


def test_no_page_mentions_customer_identifiers_in_tables():
    for module in VIEWS:
        at = _run_page(module)
        for df in at.dataframe:
            cols = [str(c).lower() for c in df.value.columns]
            assert not any("customer" in c for c in cols), module


def test_missing_output_shows_a_panel_not_a_crash(tmp_path, monkeypatch):
    """A temporary copy of the outputs the comparison page reads, with one table removed.

    Since step 6.7 the page also reads Phase 1-3 outputs, so all of them are copied and
    the removed table is the only missing file.
    """
    src = ROOT / "reports" / "explainability" / "comparison"
    if not src.exists():
        pytest.skip("needs the saved Phase 4 outputs")
    for folder in ("explainability", "models", "statistical_analysis", "eda", "audit"):
        shutil.copytree(ROOT / "reports" / folder, tmp_path / "reports" / folder)
    dst = tmp_path / "reports" / "explainability" / "comparison"
    (dst / "tables" / "rank_agreement.csv").unlink()
    monkeypatch.setenv("CIP_ROOT", str(tmp_path))
    at = _run_page("comparison")
    assert not at.exception
    warnings = "\n".join(w.value for w in at.warning)
    assert "reports/explainability/comparison/tables/rank_agreement.csv" in warnings
    assert "scripts/run_explainability_comparison.py" in warnings


def _failing_page(root: str) -> None:
    import sys
    for p in (root, root + "/src"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import importlib.util
    spec = importlib.util.spec_from_file_location("entry", root + "/app/streamlit_app.py")
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)            # importing does not start the app

    def broken():
        raise ValueError("boom")
    entry._safe(broken, "Test page")()


def test_page_error_is_contained():
    at = AppTest.from_function(_failing_page, args=(str(ROOT),), default_timeout=TIMEOUT).run()
    assert not at.exception
    assert "Something went wrong" in at.error[0].value
    assert "ValueError: boom" in at.code[0].value


def test_error_details_hide_where_the_app_is_installed():
    """Step 6.9: an OS error names the full path of a file; the page shows it relative
    to the project instead."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("entry", ENTRY)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    missing = ROOT / "reports" / "not_a_file.csv"
    try:
        open(missing, encoding="utf-8")
    except OSError as err:
        text = entry.error_details(err)
    assert text.startswith("FileNotFoundError:")
    assert "<project>" in text and "not_a_file.csv" in text
    for form in (str(ROOT), ROOT.as_posix(), str(ROOT).replace("\\", "\\\\")):
        assert form not in text
    assert entry.error_details(ValueError("boom")) == "ValueError: boom"


@needs_outputs
def test_running_every_page_changes_no_protected_file():
    before = fingerprint()
    AppTest.from_file(ENTRY, default_timeout=TIMEOUT).run()
    for module in VIEWS:
        _run_page(module)
    after = fingerprint()
    assert before == after


# ---------------------------------------------------------------- step 6.2 additions

@pytest.mark.needs_internal_cases
@needs_outputs
def test_laboratory_shows_both_model_checks_and_no_reference_cases():
    import csv
    at = _run_page("prediction_lab")
    success = " ".join(s.value for s in at.success)
    assert "Model A passed all 11 checks" in success      # internal cases present here
    assert "Model B passed all 11 checks" in success
    assert not at.error
    shown = _texts(at) + " ".join(df.value.to_string() for df in at.dataframe)
    for exp in ("experiment_a", "experiment_b"):
        path = ROOT / f"reports/explainability/{exp}/tables/local_cases.csv"
        with open(path, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                assert row["case"] not in shown
                if row["predicted_probability"] not in ("0.000000", "1.000000"):
                    assert row["predicted_probability"] not in shown
    assert "not set from the costs of real retention decisions" in shown


@needs_outputs
def test_every_headline_fact_is_available():
    """Step 6.2 listed these 25 numbers in a check table; step 6.3 places them on the
    Overview (tested in test_app_overview_methodology.py). They must all still load."""
    from app.core import facts
    ok, failed = facts.overview()
    assert len(ok) == 25 and not failed
    assert all(f.source.startswith("reports/") and f.evidence in "OSMH" for f in ok)


@needs_outputs
@pytest.mark.parametrize("module", ["data_intelligence", "model_performance",
                                    "explainability"])
def test_saved_figures_have_alt_text_and_no_repeated_caption(module):
    """Step 6.9: each saved figure has its own alt text for screen readers. The image
    gets no caption, so the alt text isn't read twice; the visible note under it says
    how to read the figure instead, and is different text."""
    at = _run_page(module)
    assert not at.exception
    images = [img for el in at.get("image") for img in el.proto.imgs]
    assert images
    captions = {str(c.value) for c in at.caption}
    for img in images:
        assert img.alt.strip()
        assert img.caption == ""
        assert img.alt not in captions
