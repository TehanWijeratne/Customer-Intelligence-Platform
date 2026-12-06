"""Step 6.7: the Experiment A vs B page and `core/comparison.py`.

Numbers and chart data are compared with an independent read of the saved Phase 1-4
files (csv / json modules, not the app's loader). The other tests guard the rules for
this page: the experiments are never pooled and B is never presented as a check on A,
every chart names and colours both experiments and says what it shows and what it
doesn't establish, every claim carries an evidence label and a source, no CustomerID
value, row, holdout case or waterfall is shown, no group under 20 rows is shown, a
broken file hides only its own block, and nothing is written.
"""

import base64
import csv
import html
import json
import re

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.core import artefacts, comparison, facts, paths
from app.ui import nav, theme
from app.views import comparison as page
from app_helpers import REPORTS, ROOT, copy_into, fingerprint, needs_outputs
from test_app_overview_methodology import BANNED, _all_text
from test_app_pages import TIMEOUT, _page_script

pytestmark = needs_outputs

DIR = {"a": "experiment_a", "b": "experiment_b"}
KEY = {"a": "A", "b": "B"}
FILE = {"a": "train", "b": "test"}
NAME = {e: f"{paths.EXPERIMENTS[e]['label']} ({paths.EXPERIMENTS[e]['source']})"
        for e in DIR}
INPUTS = ("reports/explainability", "reports/models", "reports/statistical_analysis",
          "reports/eda", "reports/audit")
CMP = "explainability/comparison/tables"


# ------------------------------------------------------------------ helpers

def _csv(rel):
    with open(REPORTS / rel, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _json(rel):
    return json.loads((REPORTS / rel).read_text(encoding="utf-8"))


def _cmp(name):
    return _csv(f"{CMP}/{name}.csv")


def _summary():
    return _json("statistical_analysis/summary.json")


def _render() -> AppTest:
    return AppTest.from_function(_page_script, args=(str(ROOT), "comparison"),
                                 default_timeout=TIMEOUT).run()


def _charts(at: AppTest) -> list[dict]:
    return [json.loads(c.proto.spec) for c in at.get("plotly_chart")]


def _title(ch: dict) -> str:
    return ch["layout"]["title"]["text"].replace("<br>", " ")


def _chart(at: AppTest, title_part: str) -> dict:
    found = [c for c in _charts(at) if title_part.lower() in _title(c).lower()]
    assert len(found) >= 1, (title_part, [_title(c) for c in _charts(at)])
    return found[0]


def _arr(v) -> list:
    """Plotly may send numbers as a typed array; decode either form."""
    if isinstance(v, dict) and "bdata" in v:
        return list(np.frombuffer(base64.b64decode(v["bdata"]), dtype=v["dtype"]))
    return list(v)


def _trace(ch: dict, exp: str) -> dict:
    found = [t for t in ch["data"] if t.get("name") == NAME[exp]]
    assert len(found) == 1, (exp, [t.get("name") for t in ch["data"]])
    return found[0]


def _text(at: AppTest) -> str:
    """Everything a visitor can read, including table cells and chart text."""
    parts = [html.unescape(_all_text(at))]
    parts += [df.value.to_string() for df in at.dataframe]
    parts += [json.dumps(ch, ensure_ascii=False) for ch in _charts(at)]
    return "\n".join(parts)


def _frame(at: AppTest, first_col: str, *cols: str) -> pd.DataFrame:
    found = [d.value for d in at.dataframe
             if list(d.value.columns[:1]) == [first_col]
             and all(c in d.value.columns for c in cols)]
    assert len(found) == 1, [list(d.value.columns) for d in at.dataframe]
    return found[0]


def _close(a, b, tol=1e-6):
    a, b = list(a), list(b)
    assert len(a) == len(b), (a, b)
    for x, y in zip(a, b):
        if x is None or y is None:
            assert x is None and y is None, (a, b)
        else:
            assert abs(float(x) - float(y)) <= tol, (a, b)


def _pct(x, d=1) -> str:
    return f"{float(x) * 100:.{d}f}%"


def _count(n) -> str:
    return f"{int(round(float(n))):,}"


def _n(x, d=3) -> str:
    """fmt.num: fixed decimals with a true minus sign."""
    return f"{float(x):.{d}f}".replace("-", "−")


def _rho(x, y) -> float:
    return float(pd.Series(x).rank().corr(pd.Series(y).rank()))


@pytest.fixture(scope="module")
def at():
    return _render()


# ------------------------------------------------------------------ rendering, navigation

def test_page_renders_cleanly_with_six_tabs(at):
    assert not at.exception and not at.error
    assert not at.warning, [w.value for w in at.warning]
    assert [t.value for t in at.title] == [page.TITLE]
    assert [t.label for t in at.tabs] == list(page.TABS)
    assert len(_charts(at)) == 14


def test_links_to_the_related_pages(at):
    # nav.link draws a page link once the app has registered its pages (for example
    # after another test ran the entry file), and plain text otherwise.
    text = _all_text(at) + "\n".join(str(getattr(p.proto, "label", ""))
                                     for p in at.get("page_link"))
    for p in (paths.DATA, paths.PERFORMANCE, paths.EXPLAIN):
        assert f"See {nav.TITLES[p]}" in text


@pytest.mark.parametrize("feature", [f for f in paths.FEATURES if f != "Total Spend"])
def test_every_feature_can_be_picked(feature):
    at = AppTest.from_function(_page_script, args=(str(ROOT), "comparison"),
                               default_timeout=TIMEOUT)
    at.session_state["ab_rate_feature"] = feature
    at.run()
    assert not at.exception and not at.warning
    ch = _chart(at, f"Churn rate at each value of {feature}")
    rows = [r for r in _csv("statistical_analysis/churn_rate_by_value_train_vs_test.csv")
            if r["feature"] == feature]
    for exp in DIR:
        _close([v / 100 for v in _arr(_trace(ch, exp)["y"])],
               [r[f"rate_{exp}"] for r in rows])


@pytest.mark.parametrize("key,value", [
    ("ab_rank_kind", "Phase 3 permutation importance"),
    ("ab_cross_group", "non-churner, predicted stay")])
def test_other_pickers_render(key, value):
    at = AppTest.from_function(_page_script, args=(str(ROOT), "comparison"),
                               default_timeout=TIMEOUT)
    at.session_state[key] = value
    at.run()
    assert not at.exception and not at.warning


# ------------------------------------------------------------------ wording and framing

def test_no_banned_wording(at):
    text = _text(at).lower()
    found = [p for p in BANNED if p in text]
    assert not found, found


def test_b_is_never_presented_as_validating_a(at):
    text = _text(at)
    assert page.NOT_VALIDATION in text
    low = text.lower()
    for bad in ("external validation", "validates a", "confirms a", "confirmed by b",
                "validated on b", "validated by b", "pooled data", "combined data"):
        assert bad not in low, bad
    assert "b is not a validation of a" in low


def test_page_states_that_nothing_is_causal(at):
    text = _text(at)
    assert page.NOT_CAUSAL in text
    assert "None of it is causal" in text


def test_fixed_caveats_on_rho_crossing_and_association_are_present(at):
    text = _text(at)
    assert page.RHO_CAVEAT in text
    assert text.count(page.CROSSING_CAVEAT) == 2           # model and explainability tabs
    assert page.ASSOCIATED in text
    assert "doesn't prove" in page.ASSOCIATED


def test_every_chart_says_what_it_shows_and_does_not_establish(at):
    text = _all_text(at)
    shows = text.count("**What this shows:**")
    not_shows = text.count("**What it doesn't establish:**")
    assert shows == not_shows
    assert shows >= len(_charts(at)) - 1          # the two effect charts share one note


def test_every_chart_names_and_colours_both_experiments(at):
    for ch in _charts(at):
        if "Difference between the files' distributions" in _title(ch):
            continue                              # one bar per feature, no experiment
        for exp in DIR:
            t = _trace(ch, exp)
            colour = t.get("marker", {}).get("color")
            assert colour == theme.EXPERIMENT_COLOUR[exp], (_title(ch), exp, colour)


def test_every_claim_has_a_label_and_every_block_a_source(at):
    text = _all_text(at)
    claims = text.count('class="cip-claim"')
    badges = len(re.findall(r'class="cip-claim"><span class="cip-badge"', text))
    assert claims and claims == badges
    for code in "OSMH":
        assert re.search(rf'cip-badge[^>]*>{code}<', text), code
    sources = re.findall(r"<code>(reports/[^<]+)</code>", text)
    assert len(sources) >= 20
    for s in sources:
        assert (ROOT / s.split(" (")[0]).exists(), s


def test_hypotheses_are_labelled_as_hypotheses(at):
    text = _all_text(at)
    for title in ("Why they differ", "A possible reason: feature dependence",
                  "The two files may have been labelled by different processes",
                  "Working explanation"):
        assert re.search(r'>H</span><strong>' + re.escape(title), text), title


# ------------------------------------------------------------------ A. executive comparison

def test_glance_table_equals_the_sources(at):
    t = _frame(at, "What", NAME["a"], NAME["b"], "Evidence").set_index("What")
    s = _summary()
    perf = {(r["experiment"], r["model"]): r for r in _cmp("performance_a_vs_b")}
    rel = {r["feature"]: r for r in _cmp("dataset_a_vs_b")}
    for exp in DIR:
        col = NAME[exp]
        assert t.loc["Rows after cleaning", col] == _count(s["rows_after_cleaning"][FILE[exp]])
        assert t.loc["Churn rate", col] == _pct(s["churn_prevalence"][FILE[exp]]["rate"], 2)
        rf = perf[(KEY[exp], "final: random_forest_tuned")]
        assert t.loc["Final model's holdout errors at 0.5", col].startswith(
            f"{_count(rf['holdout_errors'])} of {_count(rf['holdout_rows'])}")
        lr = perf[(KEY[exp], "logistic_regression")]
        assert t.loc["Logistic regression's holdout error rate", col] == \
            _pct(lr["holdout_error_rate"], 1)
        thr = _json(f"models/{DIR[exp]}/metrics.json")["threshold"]
        assert t.loc["Decision threshold", col] == f"{float(thr):.2f}"
        top = [r["feature"] for r in sorted(_csv(f"explainability/{DIR[exp]}/tables/"
                                                  "shap_global_importance.csv"),
                                             key=lambda r: int(r["rank"]))][:3]
        assert t.loc["Top three features by mean |SHAP|", col] == ", ".join(top)
        assert t.loc["Tenure vs churn (rank-biserial r)", col] == \
            _n(rel["Tenure"][f"effect_size_{exp}"])
        assert t.loc["Contract Length vs churn (Cramér's V)", col] == \
            _n(rel["Contract Length"][f"effect_size_{exp}"])
        agree = s["rules"]["all_nine_rules"][FILE[exp]]["label_agreement"]
        assert t.loc["Nine training-file rules agree with labels", col] == \
            _pct(agree, 3 if exp == "a" else 1)
        flagged = [r for r in _cmp("shap_method_agreement_a_vs_b")
                   if r["experiment"] == KEY[exp] and r["substantial_disagreement"] == "True"]
        assert t.loc["Features where the two SHAP methods disagree", col] == str(len(flagged))
    assert set(t["Evidence"]) <= set("OSMH")
    assert len(t) <= 20


def test_churn_difference_equals_the_summary(at):
    d = _summary()["churn_prevalence"]["difference_test_minus_train"]
    text = _all_text(at)
    assert f"{d['difference'] * 100:+.2f}".replace("-", "−") in text
    assert f"{d['ci_low'] * 100:+.2f}".replace("-", "−") in text


def test_cross_file_shap_rho_equals_rank_agreement_and_comparison_summary(at):
    ra = {r["comparison"]: float(r["rho"]) for r in _cmp("rank_agreement")}
    rho = ra["across files: Phase 4 mean |SHAP|, A vs B"]
    assert f"ρ = {rho:.2f}" in _all_text(at)
    assert comparison.summary()["rho_shap_across"] == pytest.approx(rho)


# ------------------------------------------------------------------ B. data and statistics

def test_shift_chart_equals_the_source(at):
    ch = _chart(at, "Difference between the files' distributions")
    rows = _cmp("dataset_a_vs_b")
    _close(_arr(ch["data"][0]["x"]), [r["shift_size"] for r in rows])
    assert ch["layout"]["xaxis"]["range"][0] == 0
    assert ch["layout"]["xaxis"]["range"][1] >= 0.5        # small shifts aren't stretched


def test_effect_charts_equal_the_sources_on_full_axes(at):
    rows = {r["feature"]: r for r in
            _csv("statistical_analysis/relationship_comparison_train_vs_test.csv")}
    for part, rng in (("Rank-biserial r", [-1, 1]), ("Cramér's V", [0, 1])):
        ch = _chart(at, part)
        assert ch["layout"]["xaxis"]["range"] == rng
        feats = ch["layout"]["yaxis"]["ticktext"]
        for exp in DIR:
            _close(_arr(_trace(ch, exp)["x"]), [rows[f][f"effect_size_{exp}"] for f in feats])


def test_tenure_reversal_is_shown_with_its_values(at):
    rel = {r["feature"]: r for r in _cmp("dataset_a_vs_b")}
    assert rel["Tenure"]["direction_reversed"] == "True"
    text = _all_text(at)
    assert "Tenure reverses" in text
    for exp in DIR:
        assert _n(rel["Tenure"][f"effect_size_{exp}"]) in text


def test_rate_chart_uses_a_fixed_0_to_100_axis(at):
    ch = _chart(at, "Churn rate at each value of Tenure")
    assert ch["layout"]["yaxis"]["range"] == [0, 100]
    rows = {r["feature"]: r for r in _cmp("dataset_a_vs_b")}
    text = _all_text(at)
    for exp in DIR:
        assert str(rows["Tenure"][f"churn_rate_step_{exp}"]) in text


def test_correlation_table_equals_the_spearman_tables(at):
    t = _frame(at, "Experiment", "Pair", "Spearman ρ")
    for exp in DIR:
        m = pd.read_csv(REPORTS / f"eda/tables/{FILE[exp]}_spearman_correlation.csv",
                        index_col=0).loc[list(paths.FEATURES), list(paths.FEATURES)]
        n = len(m)
        vals = sorted((abs(m.iloc[i, j]) for i in range(n) for j in range(i + 1, n)),
                      reverse=True)[:3]
        shown = sorted([abs(float(v.replace("−", "-"))) for v in
                        t[t["Experiment"] == NAME[exp]]["Spearman ρ"]], reverse=True)
        _close(shown, [round(v, 3) for v in vals], tol=6e-4)
    assert len(t) == 6


def test_phase2_rank_chart_equals_the_importance_table(at):
    ch = _chart(at, "Phase 2 rank")
    rows = {(r["experiment"], r["feature"]): r for r in _cmp("importance_a_vs_b")}
    feats = ch["layout"]["yaxis"]["ticktext"]
    for exp in DIR:
        _close(_arr(_trace(ch, exp)["x"]),
               [rows[(KEY[exp], f)]["phase2_rank"] for f in feats])
    assert ch["layout"]["xaxis"]["range"] == [0.5, 10.5]


# ------------------------------------------------------------------ C. model behaviour

def test_error_rate_chart_equals_the_performance_table(at):
    ch = _chart(at, "Holdout error rate at 0.5")
    rows = {(r["experiment"], r["model"]): r for r in _cmp("performance_a_vs_b")}
    for exp in DIR:
        _close(_arr(_trace(ch, exp)["x"]),
               [float(rows[(KEY[exp], m)]["holdout_error_rate"]) * 100
                for m in page.MODEL_NAMES], tol=1e-4)
    assert ch["layout"]["xaxis"]["range"][0] == 0


def test_performance_table_equals_the_source_and_never_rounds_up_to_one(at):
    t = _frame(at, "Experiment", "Model", "Holdout PR-AUC", "Error rate")
    rows = _cmp("performance_a_vs_b")
    assert len(t) == len(rows) <= 20
    for shown, r in zip(t.to_dict("records"), rows):
        assert shown["Experiment"] == paths.EXPERIMENTS[r["experiment"].lower()]["label"]
        assert float(shown["Holdout PR-AUC"]) == pytest.approx(
            float(r["holdout_average_precision"]), abs=5e-4)
        for col in ("CV PR-AUC", "Holdout PR-AUC", "Holdout F1"):
            v = shown[col]
            if v == "1.0000":
                src = {"CV PR-AUC": "cv_average_precision",
                       "Holdout PR-AUC": "holdout_average_precision",
                       "Holdout F1": "holdout_f1"}[col]
                assert float(r[src]) == 1.0, (r["model"], col)


def test_rank_agreement_table_equals_the_source(at):
    t = _frame(at, "Comparison", "Spearman ρ")
    rows = _cmp("rank_agreement")
    assert list(t["Comparison"]) == [r["comparison"] for r in rows]
    _close(t["Spearman ρ"], [round(float(r["rho"]), 3) for r in rows], tol=1e-9)


def test_rank_agreement_recomputes_from_the_saved_ranks():
    rows = _cmp("importance_a_vs_b")
    rank = {(r["experiment"], r["feature"]): r for r in rows}
    ra = {r["comparison"]: float(r["rho"]) for r in _cmp("rank_agreement")}
    for col, label in (("phase2_rank", "Phase 2 |effect|"),
                       ("phase3_rf_permutation_rank", "Phase 3 permutation"),
                       ("phase4_shap_rank", "Phase 4 mean |SHAP|")):
        x = [int(rank[("A", f)][col]) for f in paths.FEATURES]
        y = [int(rank[("B", f)][col]) for f in paths.FEATURES]
        assert _rho(x, y) == pytest.approx(ra[f"across files: {label}, A vs B"], abs=1e-4)


def test_shap_rank_chart_equals_the_importance_table(at):
    ch = _chart(at, "Phase 4 mean |SHAP| rank")
    rows = {(r["experiment"], r["feature"]): r for r in _cmp("importance_a_vs_b")}
    feats = ch["layout"]["yaxis"]["ticktext"]
    for exp in DIR:
        _close(_arr(_trace(ch, exp)["x"]),
               [rows[(KEY[exp], f)]["phase4_shap_rank"] for f in feats])


def test_settings_table_equals_both_selections(at):
    t = _frame(at, "Setting", NAME["a"], NAME["b"])
    for exp in DIR:
        tuned = _json(f"models/{DIR[exp]}/selection.json")["tuned_params"]
        assert sorted(tuned) == list(t["Setting"])
        for _, r in t.iterrows():
            assert str(tuned[r["Setting"]]) == r[NAME[exp]], (exp, r["Setting"])


def test_threshold_crossing_counts_equal_the_overview(at):
    text = _all_text(at)
    for r in _cmp("threshold_overview_a_vs_b"):
        for g in ("churner, predicted churn", "non-churner, predicted stay"):
            rows, none = r[f"rows: {g}"], r[f"no single feature crosses: {g}"]
            assert f"{_count(none)} of {_count(rows)}" in text, (r["experiment"], g)


# ------------------------------------------------------------------ D. explainability

def test_shap_chart_equals_each_experiments_importance(at):
    ch = _chart(at, "Mean |SHAP| each experiment's own model")
    feats = _arr(_trace(ch, "a")["y"])
    for exp in DIR:
        rows = {r["feature"]: r for r in
                _csv(f"explainability/{DIR[exp]}/tables/shap_global_importance.csv")}
        _close(_arr(_trace(ch, exp)["x"]), [rows[f]["mean_abs_shap"] for f in feats])


def test_method_table_equals_the_source(at):
    t = _frame(at, "Experiment", "Rank agreement (ρ)").set_index("Experiment")
    rows = _cmp("shap_method_agreement_a_vs_b")
    for exp in DIR:
        flagged = sorted(r["feature"] for r in rows if r["experiment"] == KEY[exp]
                         and r["substantial_disagreement"] == "True")
        cell = t.loc[NAME[exp], "Features where the methods disagree"]
        assert (cell == "None") if not flagged else all(f in cell for f in flagged)
        s = _json(f"explainability/{DIR[exp]}/shap_summary.json")
        assert f"{float(comparison.methods()[exp]['rho']):.3f}" == \
            t.loc[NAME[exp], "Rank agreement (ρ)"]
        assert "spearman_rank_correlation" in json.dumps(s)


def test_steps_table_equals_the_source(at):
    t = _frame(at, "Experiment", "Feature", "SHAP step (Stage 3)")
    rows = _cmp("steps_a_vs_b")
    assert list(t["Feature"]) == [r["feature"] for r in rows]
    assert list(t["SHAP step (Stage 3)"]) == [r["stage3_shap_step"] for r in rows]
    text = _all_text(at)
    assert "6 of 6 features in A and 5 of 6 in B" in text
    assert "The exception, Last Interaction in B, has no clear churn-rate step" in text
    li = [r for r in rows if r["experiment"] == "B" and r["feature"] == "Last Interaction"][0]
    assert float(li["phase2_jump_ci_low"]) < 0 < float(li["phase2_jump_ci_high"])


def test_interaction_cards_and_chart_equal_the_sources(at):
    text = _all_text(at)
    for r in _cmp("interactions_a_vs_b"):
        assert (f"{r['pairs_clear']} clear, {r['pairs_weak']} weak, "
                f"{r['pairs_negligible']} negligible") in text
        for n, p in enumerate(r["top5_pairs"].split("; "), 1):
            assert f"{n}. {p}" in text
    ch = _chart(at, "comes from interactions")
    shares = {(r["experiment"], r["feature"]): r for r in _cmp("interaction_by_feature_a_vs_b")}
    feats = _arr(_trace(ch, "a")["y"])
    for exp in DIR:
        _close([v / 100 for v in _arr(_trace(ch, exp)["x"])],
               [shares[(KEY[exp], f)]["interaction_share"] for f in feats])


def test_pdp_chart_equals_the_source_and_leaves_missing_features_empty(at):
    ch = _chart(at, "largest PDP step")
    rows = {(r["experiment"], r["feature"]): r for r in _cmp("pdp_ice_a_vs_b")}
    feats = list(ch["data"][0]["y"])
    assert feats == list(paths.FEATURES)
    for exp in DIR:
        xs = ch["data"][0 if exp == "a" else 1]["x"]
        xs = xs if isinstance(xs, list) else _arr(xs)
        want = [float(rows[(KEY[exp], f)]["share_rows_unaffected"]) * 100
                if (KEY[exp], f) in rows else None for f in feats]
        _close(xs, want)


def test_crossing_chart_equals_the_source(at):
    ch = _chart(at, "rows that one feature alone can move")
    group = "churner, predicted churn"
    rows = {(r["experiment"], r["feature"]): r for r in
            _cmp("threshold_crossing_by_feature_a_vs_b")
            if r["outcome_at_threshold"] == group}
    feats = list(ch["data"][0]["y"])
    for i, exp in enumerate(DIR):
        _close([v / 100 for v in ch["data"][i]["x"]],
               [rows[(KEY[exp], f)]["share_can_cross"] for f in feats])
    assert ch["layout"]["xaxis"]["range"] == [0, 100]


def test_small_crossing_groups_are_never_shown(at):
    text = _text(at)
    assert "(FN)" not in text and "predicted stay (FN)" not in text
    c = comparison.crossing()
    for exp in DIR:
        for g, (rows, _) in c[exp]["no_single"].items():
            assert rows >= 20
        assert all(c[exp]["data"]["rows"].astype(int) >= 20)


# ------------------------------------------------------------------ E. integrity

def test_id_order_stats_equal_the_summary_and_show_no_ids(at):
    s = _summary()
    text = _all_text(at)
    for exp, key in (("a", "train_id"), ("b", "test_id")):
        e = s[key]["id_vs_churn"]
        assert f"{float(e['effect_size']):.3f}".replace("-", "−") in text \
            or f"{float(e['effect_size']):.3f}" in text
        assert _count(s[key]["runs_test"]["runs"]) in text


def test_spend_decimals_equal_the_summary(at):
    s = _summary()
    text = _all_text(at)
    assert f"{float(s['train_spend_precision']['decimals_vs_churn']['effect_size']):.3f}" in text
    assert s["test_spend_precision"]["note"] in html.unescape(text)
    r = s["train_total_spend_rounding_check"]
    assert f"{float(r['rank_biserial_before']):.5f}".replace("-", "−") in text \
        or f"{float(r['rank_biserial_before']):.5f}" in text


def test_rule_charts_equal_the_described_rules(at):
    ch = _chart(at, "Churn rate among the rows each rule flags")
    cov = _chart(at, "Share of rows each rule flags")
    for exp in DIR:
        rows = [r for r in _csv(f"statistical_analysis/all_rules_described_in_"
                                f"{FILE[exp]}.csv") if "union" not in r["rule"].lower()
                and "ANY" not in r["rule"]]
        _close([v / 100 for v in _arr(_trace(ch, exp)["x"])],
               [r["churn_rate_flagged"] for r in rows])
        _close([v / 100 for v in _arr(_trace(cov, exp)["x"])], [r["coverage"] for r in rows])
        # Long rule names are wrapped for phones; the text itself must be unchanged.
        for c in (ch, cov):
            assert [y.replace("<br>", " ") for y in _trace(c, exp)["y"]] == \
                [r["rule"] for r in rows]


def test_concerns_table_uses_only_the_four_labels(at):
    t = _frame(at, "Concern", "Evidence", "What was seen")
    assert set(t["Evidence"]) <= set("OSMH")
    assert "H" in set(t["Evidence"])
    assert t[t["Concern"] == "The data is synthetic"]["Evidence"].item() == "H"


# ------------------------------------------------------------------ privacy and read-only

def test_no_ids_rows_cases_or_waterfalls_are_shown(at):
    text = _text(at)
    for df in at.dataframe:
        cols = [str(c).lower() for c in df.value.columns]
        assert not any("customer" in c or c in ("id", "index", "case") for c in cols)
        assert len(df.value) <= 20
    s = _summary()
    first = s["train_spend_precision"]["first_id_with_decimals"]
    assert str(first) not in text and _count(first) not in text
    blocks = _csv("statistical_analysis/train_spend_decimals_within_id_block_tests.csv")
    for r in blocks:
        assert _count(r["n"]) not in text                      # block sizes reveal an ID
    # The internal-case part is in the next test (marked needs_internal_cases).
    assert "shared id" not in text.lower()
    assert "204107" not in text and "204,107" not in text
    assert not re.search(r"\w+_sample\.csv", text)
    for word in ("waterfall_", "stage3_cases", "cases_no_single",
                 "customerid_order_patterns", "decimals_by_id_block"):
        assert word not in text, word


@pytest.mark.needs_internal_cases
def test_no_internal_case_is_shown(at):
    text = _text(at)
    for exp in DIR:
        for row in _csv(f"explainability/{DIR[exp]}/tables/local_cases.csv"):
            assert not re.search(rf"\b{re.escape(row['case'])}\b", text), row["case"]
            v = row["predicted_probability"]
            if v not in ("0.000000", "1.000000"):
                assert v not in text and v.rstrip("0") not in text


def test_page_never_reads_cases_rows_or_models():
    src = "".join((ROOT / f).read_text(encoding="utf-8").split('"""', 2)[2]
                  for f in ("app/views/comparison.py", "app/core/comparison.py"))
    for banned in ("local_cases", "local_contributions", "_sample.csv", "waterfall_",
                   "read_csv", "joblib", "pickle", "predict_proba", ".predict(",
                   "import shap", "first_id_with_decimals", "stage3_cases",
                   "artefacts.figure", "figure_frame"):
        assert banned not in src, banned


def test_every_output_the_page_reads_lists_the_page(monkeypatch):
    seen = set()
    orig = artefacts._check_allowed

    def spy(art, exp):
        seen.add(art.id)
        return orig(art, exp)
    monkeypatch.setattr(artefacts, "_check_allowed", spy)
    _render()
    assert seen
    missing = sorted(i for i in seen if paths.COMPARE not in paths.REGISTRY[i].pages)
    assert not missing, missing
    assert not seen & set(paths.INTERNAL)


def test_rendering_changes_no_protected_file():
    before = fingerprint()
    _render()
    for f in (comparison.summary, comparison.crossing, comparison.spend_decimals):
        f()
    assert fingerprint() == before


# ------------------------------------------------------------------ broken files

def test_missing_file_hides_only_its_block(tmp_path, monkeypatch):
    root = copy_into(tmp_path, *INPUTS)
    (root / f"reports/{CMP}/interactions_a_vs_b.csv").unlink()
    monkeypatch.setenv("CIP_ROOT", str(root))
    at = _render()
    assert not at.exception
    warnings = "\n".join(w.value for w in at.warning)
    assert "interactions_a_vs_b.csv" in warnings and len(at.warning) == 1
    heads = [h.value for h in at.subheader]
    assert "Interactions" not in heads
    assert "Global SHAP importance" in heads and "The two experiments at a glance" in heads


def test_contradictory_performance_hides_the_blocks_that_use_it(tmp_path, monkeypatch):
    root = copy_into(tmp_path, *INPUTS)
    f = root / f"reports/{CMP}/performance_a_vs_b.csv"
    rows = list(csv.DictReader(f.open(encoding="utf-8")))
    for r in rows:
        if r["experiment"] == "B" and r["model"] == "final: random_forest_tuned":
            r["holdout_errors"] = "40"
    with f.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    monkeypatch.setenv("CIP_ROOT", str(root))
    at = _render()
    assert not at.exception
    assert at.warning
    heads = [h.value for h in at.subheader]
    assert "The two experiments at a glance" not in heads
    assert "Holdout error rate of each model" not in heads
    assert "Global SHAP importance" in heads              # unrelated blocks stay
    assert "Feature–churn relationships in each file" in heads


def test_contradictory_effect_size_hides_the_data_blocks(tmp_path, monkeypatch):
    root = copy_into(tmp_path, *INPUTS)
    f = root / f"reports/{CMP}/dataset_a_vs_b.csv"
    rows = list(csv.DictReader(f.open(encoding="utf-8")))
    rows[1]["effect_size_b"] = "-0.222707"                 # Tenure: no longer reversed
    with f.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    monkeypatch.setenv("CIP_ROOT", str(root))
    at = _render()
    assert not at.exception and at.warning
    heads = [h.value for h in at.subheader]
    assert "Feature–churn relationships in each file" not in heads
    assert "Global SHAP importance" in heads


def test_wrong_saved_rho_is_refused(tmp_path, monkeypatch):
    root = copy_into(tmp_path, *INPUTS)
    f = root / f"reports/{CMP}/rank_agreement.csv"
    rows = list(csv.DictReader(f.open(encoding="utf-8")))
    for r in rows:
        if r["comparison"].startswith("across files: Phase 4"):
            r["rho"] = "0.5"
    with f.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    monkeypatch.setenv("CIP_ROOT", str(root))
    with pytest.raises(facts.FactError):
        comparison.rank_agreement()


# ------------------------------------------------------------------ comparison.py unit tests

def test_comparison_errors_are_artefact_errors():
    assert issubclass(facts.FactError, artefacts.ArtefactError)


def test_total_spend_has_no_per_value_rates():
    with pytest.raises(facts.FactError):
        comparison.rates_by_value("Total Spend")


def test_performance_keeps_the_experiments_apart():
    t = comparison.performance().data
    assert set(t["exp"]) == {"a", "b"}
    assert t.groupby("exp").size().to_dict() == {"a": 4, "b": 4}
    for exp in DIR:
        assert t[t["exp"] == exp]["rows"].nunique() == 1        # each on its own holdout
    assert t[t["exp"] == "a"]["rows"].iloc[0] != t[t["exp"] == "b"]["rows"].iloc[0]
