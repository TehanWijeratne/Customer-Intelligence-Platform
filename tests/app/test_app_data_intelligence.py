"""Step 6.4: the Data Intelligence page and `core/data_intel.py`.

Numbers and chart data are compared with an independent read of the saved files (csv /
json modules, not the app's loader). The other tests guard the rules for this page:
the experiments stay separate, every claim carries an evidence label and a source, no
identifier or row-level record is shown, a broken file hides only its own block, and
nothing is written.
"""

import csv
import json
import re

import pytest
from streamlit.testing.v1 import AppTest

from app.core import data_intel as di
from app.core import facts, paths
from app.ui import fmt, nav, theme
from app.views import data_intelligence as page
from app_helpers import REPORTS, ROOT, copy_into, fingerprint, needs_outputs
from test_app_overview_methodology import BANNED, _all_text
from test_app_pages import TIMEOUT, _page_script

pytestmark = needs_outputs

FILE = {"a": "train", "b": "test"}
OTHER = {"a": "b", "b": "a"}
DIR = {"a": "experiment_a", "b": "experiment_b"}
INPUTS = ("reports/audit", "reports/eda", "reports/statistical_analysis",
          "reports/models/experiment_a/config.json", "reports/models/experiment_b/config.json")


# ------------------------------------------------------------------ helpers

def _csv(rel):
    with open(REPORTS / rel, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _json(rel):
    return json.loads((REPORTS / rel).read_text(encoding="utf-8"))


def _render(view=None, feature=None) -> AppTest:
    at = AppTest.from_function(_page_script, args=(str(ROOT), "data_intelligence"),
                               default_timeout=TIMEOUT)
    if view is not None:
        at.query_params["exp"] = view
    at.run()
    if feature is not None:
        at.selectbox(key=f"di_feature_{view}").set_value(feature).run()
    return at


def _text(at: AppTest) -> str:
    """Everything a visitor can read, including table cells and chart text."""
    parts = [_all_text(at)]
    parts += [df.value.to_string() for df in at.dataframe]
    for ch in _charts(at):
        parts.append(json.dumps(ch))
    return "\n".join(parts)


def _charts(at: AppTest) -> list[dict]:
    return [json.loads(c.proto.spec) for c in at.get("plotly_chart")]


def _chart(at: AppTest, title_part: str) -> dict:
    found = [c for c in _charts(at)
             if title_part.lower() in c["layout"]["title"]["text"].replace("<br>", " ").lower()]
    assert len(found) == 1, (title_part, [c["layout"]["title"]["text"] for c in _charts(at)])
    return found[0]


def _shows(text: str, number: str) -> bool:
    """True if `number` appears as a whole number, not as digits inside another one."""
    return re.search(rf"(?<![\d.,]){re.escape(number)}(?![\d]|[.,]\d)", text) is not None


def ROW_COUNTS() -> set[int]:
    return {facts.rows(e).value for e in FILE}


def _close(a, b, tol=1e-6):
    assert len(a) == len(b), (a, b)
    for x, y in zip(a, b):
        assert abs(float(x) - float(y)) <= tol, (a, b)


@pytest.fixture(scope="module")
def views():
    return {v: _render(v) for v in ("a", "b", "compare")}


# ------------------------------------------------------------------ rendering, wording

@pytest.mark.parametrize("view", ["a", "b", "compare"])
def test_each_view_renders_cleanly(views, view):
    at = views[view]
    assert not at.exception and not at.error
    assert not at.warning, [w.value for w in at.warning]   # every saved output was usable
    assert [t.value for t in at.title] == [page.TITLE]


def test_default_and_unknown_view_show_experiment_a():
    for at in (_render(), _render("nonsense")):
        assert not at.exception
        assert at.query_params["exp"] == ["a"] or at.query_params["exp"] == "a"
        assert "Experiment A<br>Rows by class" in [c["layout"]["title"]["text"]
                                                   for c in _charts(at)]


def test_selector_switches_view_and_keeps_it_in_the_url():
    at = _render("a")
    ctrl = at.segmented_control(key="di_view")
    assert list(ctrl.options) == list(page.VIEWS.values())
    ctrl.set_value("compare").run()
    assert not at.exception
    assert "compare" in str(at.query_params["exp"])
    assert any("Difference between the files" in c["layout"]["title"]["text"].replace("<br>", " ")
               for c in _charts(at))


@pytest.mark.parametrize("view", ["a", "b", "compare"])
def test_no_banned_wording(views, view):
    text = _all_text(views[view]).lower()
    assert not [p for p in BANNED if p in text]


@pytest.mark.parametrize("exp", ["a", "b"])
def test_experiment_view_has_the_five_tabs(views, exp):
    assert [t.label for t in views[exp].tabs] == list(page.TABS)


# ------------------------------------------------------------------ experiment separation

@pytest.mark.parametrize("exp", ["a", "b"])
def test_experiment_view_shows_one_experiment_only(views, exp):
    at = views[exp]
    other = paths.EXPERIMENTS[OTHER[exp]]
    for ch in _charts(at):
        assert ch["layout"]["title"]["text"].startswith(paths.EXPERIMENTS[exp]["label"] + "<br>")
        for tr in ch["data"]:
            colour = json.dumps(tr.get("marker", {})) + json.dumps(tr.get("line", {}))
            assert theme.EXPERIMENT_COLOUR[OTHER[exp]] not in colour
    text = _all_text(at)
    assert f"{other['label']} (" not in text
    # The other file's headline numbers never appear in this view.
    o = facts.churn_rate(OTHER[exp]).value
    assert fmt.pct(o["rate"]) not in text
    assert fmt.count(facts.rows(OTHER[exp]).value) not in _text(at)


def test_compare_view_shows_both_and_says_b_is_not_a_validation(views):
    at = views["compare"]
    text = _all_text(at)
    assert page.NOT_VALIDATION in text
    for exp in ("a", "b"):
        assert fmt.pct(facts.churn_rate(exp).value["rate"]) in text
    assert not at.tabs                 # the detailed tabs belong to the experiment views


def test_testing_file_view_does_not_apply_the_training_rules(views):
    """The rules came from A; their B figures appear only in the comparison."""
    text = _text(views["b"])
    for row in _csv("statistical_analysis/all_rules_described_in_test.csv"):
        if row["rule"].startswith("ANY"):
            continue
        assert row["rule"] not in text
    assert "Compare A and B" in text


# ------------------------------------------------------------------ overview tab numbers

@pytest.mark.parametrize("exp", ["a", "b"])
def test_overview_numbers_equal_the_sources(views, exp):
    at = views[exp]
    text = _all_text(at)
    audit = _json("audit/audit_summary.json")[FILE[exp]]
    prev = _json("statistical_analysis/summary.json")["churn_prevalence"][FILE[exp]]
    assert fmt.count(audit["rows"]) in text
    assert fmt.count(prev["n"]) in text
    assert fmt.pct(prev["rate"]) in text
    assert fmt.pct_range(prev["ci_low"], prev["ci_high"]) in text
    assert f">{audit['columns']}<" in text
    target = _csv(f"audit/{FILE[exp]}_target_distribution.csv")
    counts = sorted((float(r["Churn"]), int(r["count"])) for r in target if r["Churn"])
    ch = _chart(at, "rows by class")
    assert ch["data"][0]["y"] == [c for _, c in counts]


@pytest.mark.parametrize("exp", ["a", "b"])
def test_dictionary_ranges_equal_the_audit(views, exp):
    df = next(d.value for d in views[exp].dataframe if "Likely meaning" in d.value.columns)
    assert list(df["Feature"]) == list(di.FEATURES)
    num = {r["column"]: r for r in _csv(f"audit/{FILE[exp]}_numeric_summary.csv")}
    for _, row in df.iterrows():
        if row["Feature"] in num:
            r = num[row["Feature"]]
            assert row["Values"] == f"{float(r['min']):g} to {float(r['max']):g}"


# ------------------------------------------------------------------ data quality numbers

@pytest.mark.parametrize("exp", ["a", "b"])
def test_quality_numbers_equal_the_sources(views, exp):
    at = views[exp]
    text = _all_text(at)
    audit = _json("audit/audit_summary.json")[FILE[exp]]
    for key in ("rows_with_any_missing", "exact_duplicate_rows",
                "duplicate_rows_ignoring_id", "repeated_ids"):
        assert f">{fmt.count(audit[key])}<" in text, key
    profile = {r["column"]: r for r in _csv(f"audit/{FILE[exp]}_column_profile.csv")}
    df = next(d.value for d in at.dataframe if "Type as read" in d.value.columns)
    for _, row in df.iterrows():
        src = profile[row["Feature"]]
        assert row["Type as read"] == src["dtype"]
        assert int(row["Missing"]) == int(src["missing"])
        assert int(row["Distinct values"]) == int(src["n_unique"])
    iqr = {r["feature"]: r for r in _csv(f"eda/tables/{FILE[exp]}_iqr_outliers.csv")}
    df = next(d.value for d in at.dataframe if "Outside fences" in d.value.columns)
    for _, row in df.iterrows():
        assert int(row["Outside fences"]) == int(iqr[row["Feature"]]["outliers"])
        lo, hi = float(iqr[row["Feature"]]["lower_fence"]), float(iqr[row["Feature"]]["upper_fence"])
        assert row["IQR fences"] == f"{lo:g} to {hi:g}"
    cats = _csv(f"audit/{FILE[exp]}_categorical_values.csv")
    for r in cats:
        if r["value"]:
            assert fmt.count(int(r["count"])) in _text(at)


def test_float_types_explained_only_where_the_empty_row_causes_them(views):
    note = "forces pandas to allow missing values"
    assert note in _all_text(views["a"])
    assert note not in _all_text(views["b"])


# ------------------------------------------------------------------ features tab charts

def _banded(exp, feature):
    rows = [r for r in _csv(f"audit/{FILE[exp]}_churn_rate_by_value.csv")
            if r["feature"] == feature]
    return rows


@pytest.mark.parametrize("exp", ["a", "b"])
@pytest.mark.parametrize("feature", di.NUMERIC)
def test_numeric_feature_charts_equal_the_sources(exp, feature):
    at = _render(exp, feature)
    assert not at.exception and not at.warning
    src = _banded(exp, feature)
    ch = _chart(at, f"{feature}, rows and churn rate")
    bars, line = ch["data"]
    assert bars["y"] == [int(r["n"]) for r in src] or \
        sorted(bars["y"]) == sorted(int(r["n"]) for r in src)
    assert sum(bars["y"]) == facts.rows(exp).value
    by_label = dict(zip(bars["x"], bars["y"]))
    rate_by_label = dict(zip(line["x"], line["y"]))
    for r in src:
        label = (di.band_label(r["value"], feature) if r["value"].startswith("(")
                 else f"{float(r['value']):g}")
        assert by_label[label] == int(r["n"])
        assert abs(rate_by_label[label] - float(r["target_rate"]) * 100) < 1e-9
    steps = [r for r in _csv(f"statistical_analysis/{FILE[exp]}_largest_churn_rate_steps.csv")
             if r["feature"] == feature]
    text = _all_text(at)
    if steps:
        top = max(steps, key=lambda r: abs(float(r["jump"])))
        assert f"from {fmt.pct(float(top['rate_before']))} to " \
               f"{fmt.pct(float(top['rate_after']))}" in text
        assert fmt.signed(float(top["jump"]) * 100, 1) in text
    if bars["x"][0].count("–") and feature != "Total Spend":   # banded whole numbers
        each = _chart(at, f"churn rate at each value of {feature}")
        col = f"rate_{exp}"
        exact = sorted((float(r["value"]), float(r[col])) for r in
                       _csv("statistical_analysis/churn_rate_by_value_train_vs_test.csv")
                       if r["feature"] == feature)
        _close(each["data"][0]["x"], [v for v, _ in exact])
        _close(each["data"][0]["y"], [x * 100 for _, x in exact], 1e-9)


@pytest.mark.parametrize("exp", ["a", "b"])
@pytest.mark.parametrize("feature", di.CATEGORICAL)
def test_category_charts_equal_the_sources(exp, feature):
    at = _render(exp, feature)
    assert not at.exception and not at.warning
    slug = feature.lower().replace(" ", "_")
    src = _csv(f"eda/tables/{FILE[exp]}_churn_rate_{slug}.csv")
    ch = _chart(at, f"churn rate by {feature}")["data"][0]
    assert ch["x"] == [r["value"] for r in src]
    _close(ch["y"], [float(r["rate"]) * 100 for r in src], 1e-9)
    _close(ch["error_y"]["array"],
           [(float(r["ci_high"]) - float(r["rate"])) * 100 for r in src], 1e-9)


@pytest.mark.parametrize("exp", ["a", "b"])
def test_churned_vs_stayed_table_equals_the_source(views, exp):
    df = next(d.value for d in views[exp].dataframe if "Median, churned" in d.value.columns)
    src = {r["feature"]: r for r in _csv(f"eda/tables/{FILE[exp]}_summary_by_churn.csv")}
    for _, row in df.iterrows():
        s = src[row["Feature"]]
        assert row["Median, stayed"] == f"{float(s['median_churn_0']):g}"
        assert row["Median, churned"] == f"{float(s['median_churn_1']):g}"


# ------------------------------------------------------------------ statistics tab

@pytest.mark.parametrize("exp", ["a", "b"])
def test_effect_size_charts_and_table_equal_the_tests(views, exp):
    at = views[exp]
    src = _csv(f"statistical_analysis/{FILE[exp]}_feature_vs_churn_tests.csv")
    for names, measure in ((di.NUMERIC, "rank-biserial r"), (di.CATEGORICAL, "Cramér's V")):
        part = [r for r in src if r["feature"] in names]
        tr = _chart(at, f"{paths.EXPERIMENTS[exp]['label']} {measure}")["data"][0]
        assert tr["y"] == [r["feature"] for r in part]
        _close(tr["x"], [float(r["effect_size"]) for r in part], 1e-9)
        _close(tr["error_x"]["arrayminus"],
               [float(r["effect_size"]) - float(r["ci_low"]) for r in part], 1e-9)
    df = next(d.value for d in at.dataframe if "p (Holm)" in d.value.columns)
    for (_, row), r in zip(df.iterrows(), src):
        assert row["Feature"] == r["feature"]
        assert row["Value"] == fmt.signed(float(r["effect_size"]))
        assert row["Size (convention)"] == r["magnitude"]
        assert row["p (Holm)"] == page._p(float(r["p_holm"]))
    sig = sum(float(r["p_holm"]) < 0.05 for r in src)
    assert f"{sig} of {len(src)} features are significant" in _all_text(at)


def test_significance_statement_names_negligible_and_null_features(views):
    text = _all_text(views["b"])
    assert "Last Interaction: no evidence of a relationship" in text
    assert "negligible effect size" in text


@pytest.mark.parametrize("exp", ["a", "b"])
def test_heatmap_and_vif_equal_the_sources(views, exp):
    at = views[exp]
    src = {r["feature"]: r for r in _csv(f"eda/tables/{FILE[exp]}_spearman_correlation.csv")}
    hm = _chart(at, "Spearman correlations")["data"][0]
    assert (hm["zmin"], hm["zmax"]) == (-1, 1)              # fixed, not stretched
    for i, f in enumerate(hm["y"]):
        _close(hm["z"][i], [float(src[f][g]) for g in hm["x"]], 1e-9)
    vif = {r["feature"]: float(r["vif"]) for r in _csv(f"eda/tables/{FILE[exp]}_vif.csv")}
    assert f"at most {max(vif.values()):.2f}" in _all_text(at)


@pytest.mark.parametrize("exp", ["a", "b"])
def test_effect_axes_use_the_full_scale(views, exp):
    for ch in _charts(views[exp]):
        t = ch["layout"]["title"]["text"]
        if t.endswith("rank-biserial r"):
            assert ch["layout"]["xaxis"]["range"] == [-1, 1]
        if t.endswith("Cramér's V"):
            assert ch["layout"]["xaxis"]["range"] == [0, 1]
        if "churn rate" in t.lower() and "yaxis" in ch["layout"] and \
                ch["layout"]["yaxis"].get("ticksuffix") == "%":
            assert ch["layout"]["yaxis"]["range"][0] == 0


# ------------------------------------------------------------------ integrity tab

@pytest.mark.parametrize("exp", ["a", "b"])
def test_id_bands_equal_the_source_without_the_edges(views, exp):
    at = views[exp]
    src = _csv(f"statistical_analysis/{FILE[exp]}_id_band_churn_rates.csv")
    tr = _chart(at, "position in the file")["data"][0]
    assert tr["x"] == [str(i) for i in range(1, 11)]
    _close(tr["y"], [float(r["rate"]) * 100 for r in src], 1e-9)
    text = _text(at)
    for r in src:                                   # band edges are CustomerID values
        for edge in r["id_band"].strip("(]").split(","):
            v = float(edge)
            for form in (f"{v:g}", f"{v:,.0f}", f"{v:.1f}"):
                # B's highest ID equals its row count, which the page shows as a count.
                if v > 100 and round(v) not in ROW_COUNTS():
                    assert not _shows(text, form), form
    s = _json("statistical_analysis/summary.json")[f"{FILE[exp]}_id"]
    assert fmt.count(s["runs_test"]["runs"]) in text
    assert fmt.num(s["max_abs_within_class_spearman"]) in text


def test_spend_decimals_equal_the_sources_without_the_boundary(views):
    at = views["a"]
    text = _text(at)
    by_class = sorted(_csv("statistical_analysis/train_spend_decimals_by_churn.csv"),
                      key=lambda r: float(r["Churn"]))
    assert fmt.pct(float(by_class[0]["rate"])) in text
    assert fmt.pct(float(by_class[1]["rate"])) in text
    blocks = _csv("statistical_analysis/train_spend_decimals_within_id_block_tests.csv")
    after = blocks[1]
    assert fmt.num(float(after["cramers_v"]), 4) in text
    assert f"p = {float(after['p_value']):.3f}" in text
    tr = _chart(at, "Total Spend values with decimals")["data"]
    _close(tr[0]["y"], [float(b["decimal_share_churn_0"]) * 100 for b in blocks], 1e-9)
    _close(tr[1]["y"], [float(b["decimal_share_churn_1"]) * 100 for b in blocks], 1e-9)
    boundary = re.search(r"\d+", blocks[0]["id_block"]).group()
    for form in (boundary, f"{int(boundary):,}"):
        assert not _shows(text, form), form
    assert "No decimals in this file" in _all_text(views["b"])


def test_rules_are_labelled_exploratory_and_equal_the_source(views):
    at = views["a"]
    text = _all_text(at)
    assert page.EXPLORATORY in text
    assert "not validated business rules" in text
    df = next(d.value for d in at.dataframe if "Rule (exploratory)" in d.value.columns)
    src = [r for r in _csv("statistical_analysis/all_rules_described_in_train.csv")
           if not r["rule"].startswith("ANY")]
    assert list(df["Rule (exploratory)"]) == [r["rule"] for r in src]
    assert list(df["Rows flagged"]) == [fmt.count(int(r["rows_flagged"])) for r in src]
    assert fmt.pct(facts.rules_label_agreement("a").value["agreement"], 3) in text


@pytest.mark.parametrize("exp", ["a", "b"])
def test_observations_and_hypotheses_are_kept_apart(views, exp):
    text = _all_text(views[exp])
    assert "What I observed in this file" in text and "What I think it means" in text
    claims = re.findall(r'class="cip-claim"><span class="cip-badge"[^>]*>([OSMH])</span>'
                        r"<strong>([^<]*)</strong>", text)
    titles = {t: c for c, t in claims}
    assert titles["Together, these suggest the data is synthetic"] == "H"
    assert all(c == "H" for t, c in titles.items() if t.startswith("Possible explanation"))
    assert "M" not in titles.values()            # nothing on this page is model-derived


# ------------------------------------------------------------------ compare view

def test_compare_numbers_equal_the_sources(views):
    at = views["compare"]
    text = _text(at)
    d = _json("statistical_analysis/summary.json")["churn_prevalence"]["difference_test_minus_train"]
    assert fmt.signed(d["difference"] * 100, 1) in text
    assert f"{fmt.signed(d['ci_low'] * 100, 1)} to {fmt.signed(d['ci_high'] * 100, 1)}" in text
    shift = _csv("statistical_analysis/distribution_shift_train_vs_test.csv")
    tr = _chart(at, "Difference between the files")["data"][0]
    _close(tr["x"], [float(r["effect_size"]) for r in shift], 1e-9)
    rel = _csv("statistical_analysis/relationship_comparison_train_vs_test.csv")
    num = [r for r in rel if r["feature"] in di.NUMERIC]
    ch = _chart(at, "in each file rank-biserial r")["data"]
    _close(ch[0]["x"], [float(r["effect_size_a"]) for r in num], 1e-9)
    _close(ch[1]["x"], [float(r["effect_size_b"]) for r in num], 1e-9)
    rules = _chart(at, "rows each rule flags")["data"]
    for tr, f in zip(rules, ("train", "test")):
        src = [r for r in _csv(f"statistical_analysis/all_rules_described_in_{f}.csv")
               if not r["rule"].startswith("ANY")]
        _close(tr["x"], [float(r["churn_rate_flagged"]) * 100 for r in src], 1e-9)
    shared = _json("audit/audit_summary.json")["train_vs_test"]
    assert fmt.count(shared["shared_ids"]) in text
    assert fmt.pct(shared["shared_id_agreement"]["Age"]) in text


def test_compare_never_shows_id_ranges(views):
    text = _text(views["compare"])
    rng = _json("audit/audit_summary.json")["train_vs_test"]
    for v in rng["train_id_range"] + rng["test_id_range"]:
        if v > 100 and round(v) not in ROW_COUNTS():
            assert not _shows(text, f"{v:,.0f}") and not _shows(text, f"{v:g}")


# ------------------------------------------------------------------ labels, sources, privacy

@pytest.mark.parametrize("view", ["a", "b", "compare"])
def test_every_claim_has_a_label_and_every_block_a_source(views, view):
    text = _all_text(views[view])
    claims = text.count('class="cip-claim"')
    badges = len(re.findall(r'class="cip-claim"><span class="cip-badge"', text))
    assert claims and claims == badges
    sources = re.findall(r"<code>(reports/[^<]+|docs/[^<]+)</code>", text)
    assert len(sources) >= 5
    for s in sources:
        rel = s.split(" (")[0]
        assert (ROOT / rel).exists(), rel                 # every named source is real


@pytest.mark.parametrize("view", ["a", "b", "compare"])
def test_no_identifiers_or_row_level_tables(views, view):
    at = views[view]
    for df in at.dataframe:
        cols = [str(c).lower() for c in df.value.columns]
        assert not any("customer" in c or c in ("id", "index") for c in cols)
        assert len(df.value) <= 20                        # summaries, never rows
    # The internal-case part is in the next test (marked needs_internal_cases).


@pytest.mark.needs_internal_cases
@pytest.mark.parametrize("view", ["a", "b", "compare"])
def test_no_internal_case_is_shown(views, view):
    text = _text(views[view])
    for exp in DIR:
        for row in _csv(f"explainability/{DIR[exp]}/tables/local_cases.csv"):
            assert not re.search(rf"\b{re.escape(row['case'])}\b", text), row["case"]


def test_page_never_reads_data_or_saved_id_pngs():
    src = (ROOT / "app" / "views" / "data_intelligence.py").read_text(encoding="utf-8")
    src += (ROOT / "app" / "core" / "data_intel.py").read_text(encoding="utf-8")
    assert "data/" not in src.replace("data_intel", "") and "read_csv" not in src
    # These two saved figures print CustomerID values on their axes or titles.
    assert "eda.fig.customerid_order" not in src and "eda.fig.spend_decimals" not in src


def test_links_to_the_related_pages(views):
    """Outside the running app the links fall back to text; their targets are checked
    against the real navigation in test_app_overview_methodology."""
    assert f"See {nav.TITLES[paths.EXPLAIN]}" in _all_text(views["a"])
    assert f"See {nav.TITLES[paths.COMPARE]}" in _all_text(views["compare"])


# ------------------------------------------------------------------ broken files

def test_missing_file_hides_only_its_block(tmp_path, monkeypatch):
    root = copy_into(tmp_path, *INPUTS)
    (root / "reports/eda/tables/train_spearman_correlation.csv").unlink()
    monkeypatch.setenv("CIP_ROOT", str(root))
    at = _render("a")
    assert not at.exception and not at.error
    warnings = "\n".join(w.value for w in at.warning)
    assert "reports/eda/tables/train_spearman_correlation.csv" in warnings
    assert len(at.warning) == 1
    assert "Which features are associated with churn" in [h.value for h in at.subheader]
    b = _render("b")                                 # the other experiment is unaffected
    assert not b.warning


def test_contradiction_between_files_hides_the_block(tmp_path, monkeypatch):
    root = copy_into(tmp_path, *INPUTS)
    f = root / "reports/audit/test_target_distribution.csv"
    f.write_text(f.read_text(encoding="utf-8").replace("30493", "30494"), encoding="utf-8")
    monkeypatch.setenv("CIP_ROOT", str(root))
    at = _render("b")
    assert not at.exception
    warnings = "\n".join(w.value for w in at.warning)
    assert "disagree on the number of churners" in warnings
    assert "How many customers churned" not in [h.value for h in at.subheader]
    assert "What was analysed" in [h.value for h in at.subheader]


def test_inconsistent_rule_table_is_refused(tmp_path, monkeypatch):
    root = copy_into(tmp_path, *INPUTS)
    f = root / "reports/statistical_analysis/all_rules_described_in_test.csv"
    rows = f.read_text(encoding="utf-8").splitlines()
    f.write_text("\n".join(r for r in rows if not r.startswith("Age > 50")) + "\n",
                 encoding="utf-8")
    monkeypatch.setenv("CIP_ROOT", str(root))
    at = _render("compare")
    assert not at.exception
    assert "nine rules" in "\n".join(w.value for w in at.warning)
    assert "How the distributions differ" in [h.value for h in at.subheader]


def test_rendering_every_view_changes_no_protected_file():
    before = fingerprint()
    for v in ("a", "b", "compare"):
        _render(v)
    _render("a", "Total Spend")
    assert fingerprint() == before


# ------------------------------------------------------------------ data_intel unit tests

@pytest.mark.parametrize("interval,feature,label", [
    ("(17.953, 22.7]", "Age", "18–22"), ("(22.7, 27.4]", "Age", "23–27"),
    ("(-0.03, 3.0]", "Payment Delay", "0–3"), ("(3.0, 6.0]", "Payment Delay", "4–6"),
    ("(0.941, 6.9]", "Tenure", "1–6"), ("(99.1, 190.0]", "Total Spend", "100–190"),
    ("(190.0, 280.0]", "Total Spend", "190–280")])
def test_band_labels(interval, feature, label):
    assert di.band_label(interval, feature) == label


def test_bad_band_label_is_refused():
    with pytest.raises(facts.FactError):
        di.band_label("not a band", "Age")


@pytest.mark.parametrize("exp", ["a", "b"])
def test_rate_by_value_returns_only_this_experiment(exp):
    t = di.rate_by_value(exp, "Tenure")
    assert list(t.data.columns) == ["value", "rate"]
    assert t.sources[0].endswith(f"(column rate_{exp} only)")
    src = {float(r["value"]): float(r[f"rate_{exp}"]) for r in
           _csv("statistical_analysis/churn_rate_by_value_train_vs_test.csv")
           if r["feature"] == "Tenure"}
    assert dict(zip(t.data["value"], t.data["rate"])) == src
    with pytest.raises(ValueError):
        di.rate_by_value(exp, "Gender")


@pytest.mark.parametrize("exp", ["a", "b"])
def test_tables_never_carry_customer_ids(exp):
    assert list(di.id_bands(exp).data.columns) == ["band", "n", "rate", "ci_low", "ci_high"]
    ov = di.audit_overview(exp)
    assert not any("range" in k for k in ov)
    assert "id_block" not in di.spend_within_block().data.columns
    assert set(di.shared_ids()) == {"shared", "matching_rows", "agreement", "source"}


@pytest.mark.parametrize("exp", ["a", "b"])
def test_every_table_function_runs_and_names_its_sources(exp):
    for fn in (di.target_counts, di.dictionary, di.column_profile, di.numeric_quality,
               di.categorical_quality, di.churned_vs_stayed, di.feature_tests, di.spearman,
               di.vif, di.id_bands, di.rules):
        t = fn(exp)
        assert len(t.data) and t.sources and all(s.startswith("reports/") for s in t.sources)
    for f in di.FEATURES:
        assert di.binned_distribution(exp, f).data["n"].sum() == facts.rows(exp).value
    assert di.largest_step(exp, "Total Spend")[0] is None


def test_churn_difference_is_cross_checked():
    d = di.churn_difference()
    a, b = facts.churn_rate("a").value["rate"], facts.churn_rate("b").value["rate"]
    assert abs(d["difference"] - (b - a)) < 1e-12
    assert d["ci_low"] < d["difference"] < d["ci_high"]
