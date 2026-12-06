"""Step 6.3: the Executive Overview and Methodology & Limitations pages.

Every number checked here is compared with an independent read of its saved file (or
with `facts.py`, whose own tests compare it with the files). The wording tests guard
the presentation rules in architecture section 8.
"""

import csv
import html
import json
import re

import pytest
from streamlit.testing.v1 import AppTest

from app.core import evidence, facts, paths
from app.ui import fmt, nav
from app.views import methodology, overview
from app_helpers import REPORTS, ROOT, copy_into, fingerprint, needs_outputs
from test_app_pages import ENTRY, TIMEOUT, _run_page

pytestmark = needs_outputs

DIR = {"a": "experiment_a", "b": "experiment_b"}

# Phrases that would claim real-world use, causation or more than the evidence shows
# (architecture section 8, rule 3), plus generic filler I don't want in the app.
BANNED = (
    "risk score", "at-risk", "retention priority", "retention strategy", "recommended action",
    "should target", "causes churn", "drives churn", "leads to churn", "proves",
    "validated model", "production-ready", "highly accurate", "state-of-the-art",
    "cutting-edge", "actionable insight", "unlock", "leverage", "seamless", "powerful",
    "robust", "game-chang", "empower", "harness",
)


def _json(rel):
    return json.loads((REPORTS / rel).read_text(encoding="utf-8"))


def _csv(rel):
    with open(REPORTS / rel, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _all_text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [m.value for m in at.caption]
    parts += [h.value for h in at.subheader] + [t.value for t in at.title]
    parts += [m.value for m in at.info] + [m.value for m in at.warning]
    parts += [e.label for e in at.expander]
    return "\n".join(str(p) for p in parts)


@pytest.fixture(scope="module")
def ov():
    return _run_page("overview")


@pytest.fixture(scope="module")
def me():
    return _run_page("methodology")


# ------------------------------------------------------------------ both pages

@pytest.mark.parametrize("page", ["ov", "me"])
def test_page_renders_cleanly(page, request):
    at = request.getfixturevalue(page)
    assert not at.exception and not at.error
    assert not at.warning, [w.value for w in at.warning]   # every number was available


@pytest.mark.parametrize("page", ["ov", "me"])
def test_no_banned_wording(page, request):
    text = _all_text(request.getfixturevalue(page)).lower()
    found = [p for p in BANNED if p in text]
    assert not found, found


@pytest.mark.parametrize("page", ["ov", "me"])
def test_internal_cases_and_rows_are_never_shown(page, request):
    at = request.getfixturevalue(page)
    assert not at.dataframe            # no tables of rows on either page
    assert "CustomerID" not in " ".join(str(df.value.columns) for df in at.dataframe)
    # The internal-case part is in the next test (marked needs_internal_cases).


@pytest.mark.needs_internal_cases
@pytest.mark.parametrize("page", ["ov", "me"])
def test_no_internal_case_is_shown(page, request):
    text = _all_text(request.getfixturevalue(page))
    for exp in DIR:
        for row in _csv(f"explainability/{DIR[exp]}/tables/local_cases.csv"):
            assert not re.search(rf"\b{re.escape(row['case'])}\b", text), row["case"]


def test_menu_titles_match_the_pages():
    import importlib
    for page_id, title in nav.TITLES.items():
        assert importlib.import_module(f"app.views.{page_id}").TITLE == title


def test_links_go_to_real_pages_in_the_running_app():
    at = AppTest.from_file(ENTRY, default_timeout=TIMEOUT).run()
    assert not at.exception
    targets = {link.proto.page for link in at.get("page_link")}
    # Overview links to every other page (the sidebar links are drawn the same way).
    assert {"data", "performance", "explainability", "a-vs-b", "laboratory",
            "methodology"} <= targets


# ------------------------------------------------------------------ Overview

@pytest.mark.parametrize("exp", ["a", "b"])
def test_overview_experiment_cards_equal_the_sources(ov, exp):
    text = _all_text(ov)
    s = _json("statistical_analysis/summary.json")
    f = paths.EXPERIMENTS[exp]["file"]
    m = _json(f"models/{DIR[exp]}/metrics.json")
    cr = s["churn_prevalence"][f]
    assert fmt.count(s["rows_after_cleaning"][f]) in text
    assert fmt.pct(cr["rate"]) in text
    assert f"95% CI {fmt.pct_range(cr['ci_low'], cr['ci_high'])}" in text
    assert f"{m['threshold']:g}" in text
    e05 = int(m["holdout_at_0.5"]["fp"] + m["holdout_at_0.5"]["fn"])
    ethr = int(m["holdout_at_threshold"]["fp"] + m["holdout_at_threshold"]["fn"])
    assert (f"of {fmt.count(m['holdout_at_0.5']['n'])} rows at 0.5; {ethr} at "
            f"{m['threshold']:g}") in text
    assert f'cip-stat-value cip-num">{e05}<' in text


def test_overview_findings_equal_the_sources(ov):
    text = _all_text(ov)
    rules = _json("statistical_analysis/summary.json")["rules"]["all_nine_rules"]
    assert fmt.pct(rules["train"]["label_agreement"], 3) in text          # 99.997%
    assert fmt.pct(rules["test"]["label_agreement"]) in text              # 50.3%
    assert fmt.pct(rules["test"]["majority_share"]) in text               # 52.6%
    rel = {r["feature"]: r for r in
           _csv("statistical_analysis/relationship_comparison_train_vs_test.csv")}
    assert fmt.signed(float(rel["Tenure"]["effect_size_a"])) in text
    assert fmt.signed(float(rel["Tenure"]["effect_size_b"])) in text
    rank = {r["comparison"]: float(r["rho"]) for r in
            _csv("explainability/comparison/tables/rank_agreement.csv")}
    assert f"ρ = {fmt.num(rank['across files: Phase 4 mean |SHAP|, A vs B'], 2)}" in text
    top3 = _json("explainability/comparison/comparison_summary.json")["top3_shap"]
    assert fmt.listing(top3["A"]) in text and fmt.listing(top3["B"]) in text
    perm = _json("models/comparison/comparison_summary.json")["label_permutation"]
    assert fmt.num(perm["A"]["val_roc_auc_mean"]) in text
    assert fmt.num(perm["B"]["val_roc_auc_mean"]) in text
    steps = _json("explainability/comparison/comparison_summary.json")["steps_matching_phase2"]
    assert f"{steps['A']['shap']} of {steps['A']['features']} numeric features in A" in text


def test_overview_chart_values_equal_the_holdout_table(ov):
    rows = _csv("explainability/comparison/tables/performance_a_vs_b.csv")
    charts = ov.get("plotly_chart")
    assert len(charts) == 2
    for chart, key in zip(charts, ("A", "B")):
        spec = json.loads(chart.proto.spec)
        want = [float(r["holdout_error_rate"]) * 100 for r in rows if r["experiment"] == key
                and (r["model"] in ("dummy_majority", "logistic_regression")
                     or r["model"].startswith("final:"))]
        assert spec["data"][0]["x"] == pytest.approx(want, abs=1e-4)


def test_overview_every_finding_carries_an_evidence_label(ov):
    text = _all_text(ov)
    claims = re.findall(r'class="cip-claim"><span class="cip-badge"[^>]*>([OSMH])</span>'
                        r"<strong>([^<]+)</strong>", text)
    assert [c for c, _ in claims] == ["O", "O", "S", "M", "M", "H"]
    hyp = text[text.index("My working explanation"):]
    assert "haven't tested this" in hyp[:600]


def test_overview_states_scope_and_suitability(ov):
    text = _all_text(ov)
    assert overview.SUITABILITY in text
    assert "Phase 5 (risk scoring and retention) hasn't been started" in text
    assert "Experiment B is not a validation of Experiment A" in text
    assert "they don't rank the two models" in text
    assert "is synthetic" in text and "can't confirm it" in text   # labelled H, not a fact


def test_overview_shows_its_sources(ov):
    text = _all_text(ov)
    for src in ("reports/statistical_analysis/summary.json",
                "reports/models/comparison/tables/headline_cv_and_holdout.csv",
                "reports/explainability/comparison/tables/rank_agreement.csv",
                "reports/statistical_analysis/relationship_comparison_train_vs_test.csv"):
        assert src in text, src


# ------------------------------------------------------------------ Methodology

def test_methodology_covers_every_required_section(me):
    shown = [h.value for h in me.subheader]
    for section in methodology.SECTIONS:
        assert section in shown, section
    assert [t.label for t in me.tabs] == methodology.TAB_NAMES


def test_methodology_defines_the_four_labels(me):
    text = _all_text(me)
    for lab in evidence.LABELS.values():
        assert lab.meaning in text


def test_methodology_hypotheses_are_labelled_and_untested(me):
    text = _all_text(me)
    for title, _ in methodology.HYPOTHESES:
        i = text.index(html.escape(title))          # titles are escaped inside the HTML
        assert '<span class="cip-badge"' in text[i - 300:i] and ">H</span>" in text[i - 30:i]
        assert "*Not tested.*" in text[i:i + 600]


@pytest.mark.parametrize("exp", ["a", "b"])
def test_methodology_settings_equal_the_sources(me, exp):
    text = _all_text(me)
    cfg = _json(f"models/{DIR[exp]}/config.json")
    st_ = cfg["settings"]
    assert f"(seed {st_['seed']})" in text
    assert f"{round((1 - st_['holdout_size']) * 100)}% of each file's rows" in text
    assert f"stratified {st_['n_splits']}-fold cross-validation" in text
    assert f"{fmt.count(cfg['rows']['training_portion'])} rows" in text
    assert f"{fmt.count(cfg['rows']['holdout'])} rows" in text
    lc = _json(f"models/{DIR[exp]}/leakage_checks.json")
    assert fmt.num(lc["label_permutation"]["val_roc_auc_mean"]) in text
    sel = _json(f"models/{DIR[exp]}/selection.json")
    assert f"{sel['tuned_params']['n_estimators']} trees" in text
    assert f"maximum depth {sel['tuned_params']['max_depth']}" in text
    m = _json(f"models/{DIR[exp]}/metrics.json")
    assert f"**{m['threshold']:g}**" in text
    sh = _json(f"explainability/{DIR[exp]}/shap_summary.json")
    assert f"{fmt.count(sh['settings']['n_explain'])} holdout rows" in text
    assert sh["max_additivity_error"]["path_dependent_onehot"] in text
    raw = _json("audit/audit_summary.json")[paths.EXPERIMENTS[exp]["file"]]
    assert f"{fmt.count(raw['rows'])} rows" in text


def test_methodology_reports_model_checks_without_case_values(me):
    text = _all_text(me)
    man = json.loads((ROOT / "app" / "model_manifest.json").read_text(encoding="utf-8"))
    assert f"scikit-learn {man['environment']['scikit-learn']}" in text
    for kind in ("reference_inputs", "internal_cases"):
        assert (f"{man['models']['a'][kind]['count']} (A) and "
                f"{man['models']['b'][kind]['count']} (B)") in text, kind
    assert f"within {man['tolerance']['probability']:g}" in text
    assert "must pass 10 checks" in text
    assert "two final models are included in the repository" in text
    assert "made-up values, not customer records" in text
    assert "they say nothing about accuracy" in text
    assert "kept out of the public repository" in text
    assert "reference cases are not displayed" in text
    assert "case_ids" not in json.dumps(man)          # no case labels in the public manifest


def test_methodology_keeps_the_sensitive_wording(me):
    text = _all_text(me)
    assert "B is not a validation of A" in text
    assert "descriptive, not a formal statistical test" in text
    assert "not set from the costs of real retention decisions" in text
    assert "they are not real-world churn risks" in text
    assert "describe how the fitted models behave" in text
    assert "neither the models nor the dataset are suitable for real-world churn" in text


# ------------------------------------------------------------------ missing sources

PAGE_INPUTS = ("reports/statistical_analysis", "reports/audit", "reports/models",
               "reports/explainability/comparison",
               "reports/explainability/experiment_a/shap_summary.json",
               "reports/explainability/experiment_b/shap_summary.json")


def test_overview_survives_a_missing_source(tmp_path, monkeypatch):
    root = copy_into(tmp_path, *PAGE_INPUTS)
    (root / "reports/audit/audit_summary.json").unlink()
    monkeypatch.setenv("CIP_ROOT", str(root))
    at = _run_page("overview")
    assert not at.exception and not at.error
    warnings = "\n".join(w.value for w in at.warning)
    assert "reports/audit/audit_summary.json" in warnings
    # The findings that don't need that file are still shown.
    assert "The two files disagree" in _all_text(at)


def test_methodology_survives_a_contradiction(tmp_path, monkeypatch):
    """A selection file that disagrees with metrics.json hides only that section."""
    root = copy_into(tmp_path, *PAGE_INPUTS)
    sel = root / "reports/models/experiment_b/selection.json"
    data = json.loads(sel.read_text(encoding="utf-8"))
    data["chosen_model"] = "hist_gradient_boosting"
    sel.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setenv("CIP_ROOT", str(root))
    at = _run_page("methodology")
    assert not at.exception and not at.error
    warnings = "\n".join(w.value for w in at.warning)
    assert "disagree on the final model" in warnings
    assert "Statistical testing" in [h.value for h in at.subheader]


def test_rendering_both_pages_changes_no_protected_file():
    before = fingerprint()
    _run_page("overview")
    _run_page("methodology")
    assert fingerprint() == before
