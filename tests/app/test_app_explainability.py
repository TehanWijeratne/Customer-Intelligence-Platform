"""Step 6.6: the Model Explainability page and `core/explain.py`.

Numbers and chart data are compared with an independent read of the saved Phase 4 files
(csv / json modules, not the app's loader). The other tests guard the rules for this
page: the experiments stay separate and B is never presented as a check on A, every
chart says what it shows and what it doesn't establish, every claim carries an evidence
label and a source, the Stage 3 cases and their waterfalls are never shown, no group
smaller than 20 rows is shown, a broken file hides only its own block, and nothing is
written.
"""

import base64
import csv
import html
import json
import re

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from app.core import artefacts, explain, facts, paths
from app.ui import nav, theme
from app.views import explainability as page
from app_helpers import REPORTS, ROOT, copy_into, fingerprint, needs_outputs
from test_app_overview_methodology import BANNED, _all_text
from test_app_pages import TIMEOUT, _page_script

pytestmark = needs_outputs

OTHER = {"a": "b", "b": "a"}
DIR = {"a": "experiment_a", "b": "experiment_b"}
INPUTS = ("reports/explainability", "reports/models")
PDP_HIGHLIGHT = {"a": "Age", "b": "Payment Delay"}


# ------------------------------------------------------------------ helpers

def _csv(rel):
    with open(REPORTS / rel, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _json(rel):
    return json.loads((REPORTS / rel).read_text(encoding="utf-8"))


def _t(exp, name):
    return _csv(f"explainability/{DIR[exp]}/tables/{name}.csv")


def _j(exp, name):
    return _json(f"explainability/{DIR[exp]}/{name}.json")


def _cmp(name):
    return _csv(f"explainability/comparison/tables/{name}.csv")


def _render(view=None) -> AppTest:
    at = AppTest.from_function(_page_script, args=(str(ROOT), "explainability"),
                               default_timeout=TIMEOUT)
    if view is not None:
        at.query_params["exp"] = view
    at.run()
    return at


def _charts(at: AppTest) -> list[dict]:
    return [json.loads(c.proto.spec) for c in at.get("plotly_chart")]


def _title(ch: dict) -> str:
    return ch["layout"]["title"]["text"]


def _chart(at: AppTest, title_part: str) -> dict:
    found = [c for c in _charts(at)
             if title_part.lower() in _title(c).replace("<br>", " ").lower()]
    assert len(found) == 1, (title_part, [_title(c) for c in _charts(at)])
    return found[0]


def _arr(v) -> list:
    """Plotly may send numbers as a typed array; decode either form."""
    if isinstance(v, dict) and "bdata" in v:
        return list(np.frombuffer(base64.b64decode(v["bdata"]), dtype=v["dtype"]))
    return list(v)


def _trace(ch: dict, name: str | None = None) -> dict:
    found = [t for t in ch["data"] if name is None or t.get("name") == name]
    assert len(found) == 1, (name, [t.get("name") for t in ch["data"]])
    return found[0]


def _text(at: AppTest) -> str:
    """Everything a visitor can read, including table cells and chart text."""
    parts = [html.unescape(_all_text(at))]
    parts += [df.value.to_string() for df in at.dataframe]
    parts += [json.dumps(ch) for ch in _charts(at)]
    return "\n".join(parts)


def _frame(at: AppTest, first_col: str, *cols: str):
    found = [d.value for d in at.dataframe
             if list(d.value.columns[:1]) == [first_col]
             and all(c in d.value.columns for c in cols)]
    assert len(found) == 1, [list(d.value.columns) for d in at.dataframe]
    return found[0]


def _close(a, b, tol=1e-6):
    a, b = list(a), list(b)
    assert len(a) == len(b), (a, b)
    for x, y in zip(a, b):
        assert abs(float(x) - float(y)) <= tol, (a, b)


def _num(x, d=3) -> str:
    return f"{float(x):.{d}f}"


def _signed(x, d=3) -> str:
    return f"{float(x):+.{d}f}".replace("-", "−")


def _pct(x, d=1) -> str:
    return f"{float(x) * 100:.{d}f}%"


def _features(exp):
    return [r["feature"] for r in sorted(_t(exp, "shap_global_importance"),
                                         key=lambda r: int(r["rank"]))]


@pytest.fixture(scope="module")
def views():
    return {v: _render(v) for v in ("a", "b", "compare")}


# ------------------------------------------------------------------ rendering, navigation

@pytest.mark.parametrize("view", ["a", "b", "compare"])
def test_each_view_renders_cleanly(views, view):
    at = views[view]
    assert not at.exception and not at.error
    assert not at.warning, [w.value for w in at.warning]   # every saved output was usable
    assert [t.value for t in at.title] == [page.TITLE]


@pytest.mark.parametrize("exp", ["a", "b"])
def test_experiment_view_has_the_six_tabs(views, exp):
    assert [t.label for t in views[exp].tabs] == list(page.TABS)
    assert len(page.TABS) == 6


def test_default_and_unknown_view_show_experiment_a():
    for at in (_render(), _render("nonsense")):
        assert not at.exception
        assert "a" in str(at.query_params["exp"])
        assert all(_title(c).startswith("Experiment A<br>") for c in _charts(at))


def test_selector_switches_view_and_keeps_it_in_the_url():
    at = _render("a")
    ctrl = at.segmented_control(key="me_view")
    assert list(ctrl.options) == list(page.VIEWS.values())
    ctrl.set_value("compare").run()
    assert not at.exception
    assert "compare" in str(at.query_params["exp"])
    assert page.NOT_VALIDATION in html.unescape(_all_text(at))
    at.segmented_control(key="me_view").set_value("b").run()
    assert "b" in str(at.query_params["exp"])
    assert all(_title(c).startswith("Experiment B<br>") for c in _charts(at))


@pytest.mark.parametrize("exp", ["a", "b"])
def test_every_feature_can_be_picked_without_errors(exp):
    """Every dependence plot, SHAP-by-value series and PDP/ICE figure loads."""
    at = _render(exp)
    for f in paths.FEATURES:
        at.segmented_control(key=f"me_dep_{exp}").set_value(f).run()
        assert not at.exception and not at.warning, (f, [w.value for w in at.warning])
        assert _chart(at, f"mean SHAP of {f} at each value")
    pdp = [r["feature"] for r in _t(exp, "pdp_ice_summary")]
    assert list(at.segmented_control(key=f"me_pdp_{exp}").options) == pdp
    for f in pdp:
        at.segmented_control(key=f"me_pdp_{exp}").set_value(f).run()
        assert not at.exception and not at.warning, (f, [w.value for w in at.warning])
        assert _chart(at, f"partial dependence of {f}")


def test_links_to_the_related_pages(views):
    text = _all_text(views["a"])
    for target in (paths.PERFORMANCE, paths.METHOD):
        assert f"See {nav.TITLES[target]}" in text
    assert f"See {nav.TITLES[paths.COMPARE]}" in _all_text(views["compare"])


@pytest.mark.parametrize("view", ["a", "b", "compare"])
def test_no_banned_wording(views, view):
    text = _text(views[view]).lower()
    found = [p for p in BANNED if p in text]
    assert not found, found


@pytest.mark.parametrize("view", ["a", "b", "compare"])
def test_page_says_it_describes_the_model_and_is_not_causal(views, view):
    text = html.unescape(_all_text(views[view]))
    assert "describes the model, not customers" in text
    assert page.NOT_CAUSAL in text


@pytest.mark.parametrize("view", ["a", "b", "compare"])
def test_every_chart_says_what_it_shows_and_does_not_establish(views, view):
    text = _all_text(views[view])
    charts = len(_charts(views[view]))
    assert charts
    assert text.count("**What this shows:**") >= charts
    assert text.count("**What it doesn't establish:**") >= charts


# ------------------------------------------------------------------ separation

@pytest.mark.parametrize("exp", ["a", "b"])
def test_experiment_view_shows_one_experiment_only(views, exp):
    at = views[exp]
    for ch in _charts(at):
        assert _title(ch).startswith(f"Experiment {exp.upper()}<br>"), _title(ch)
        assert theme.EXPERIMENT_COLOUR[OTHER[exp]].lower() not in json.dumps(ch).lower()
    sources = re.findall(r"<code>(reports/[^<]+)</code>", _all_text(at))
    assert sources and not [s for s in sources if DIR[OTHER[exp]] in s]


def test_compare_view_keeps_the_experiments_apart(views):
    at = views["compare"]
    text = html.unescape(_all_text(at))
    assert page.NOT_VALIDATION in text
    ch = _chart(at, "each experiment's own model and rows")
    names = [t["name"] for t in ch["data"]]
    assert names == ["Experiment A (training file)", "Experiment B (testing file)"]
    for exp in ("a", "b"):
        own = {r["feature"]: float(r["mean_abs_shap"]) for r in _t(exp, "shap_global_importance")}
        tr = _trace(ch, names[0 if exp == "a" else 1])
        _close(_arr(tr["x"]), [own[f] for f in tr["y"]])
    assert "Each row is read from its own experiment's files." in text


@pytest.mark.parametrize("view", ["a", "b", "compare"])
def test_b_is_never_presented_as_validating_a(views, view):
    text = html.unescape(_text(views[view])).lower()
    for m in re.finditer(r"validat\w*", text):
        before = text[max(0, m.start() - 20):m.start()]
        assert "not a " in before, text[max(0, m.start() - 60):m.end() + 20]
    assert "confirms" not in text and "replicat" not in text


def test_phase2_rules_are_shown_for_a_only(views):
    assert "Phase 2 pair rules against the model (Experiment A)" in \
        [h.value for h in views["a"].subheader]
    assert not [h.value for h in views["b"].subheader if "Phase 2 pair rules" in h.value]
    assert "not tested on B" in _all_text(views["b"])
    for fn in (explain.suspected_pairs, explain.posthoc_age_support_calls,
               explain.spend_near_500):
        with pytest.raises(ValueError):
            fn("b")


# ------------------------------------------------------------------ 1. global importance

@pytest.mark.parametrize("exp", ["a", "b"])
def test_importance_chart_and_table_equal_the_sources(views, exp):
    at = views[exp]
    rows = sorted(_t(exp, "shap_global_importance"), key=lambda r: int(r["rank"]))
    perm = {r["feature"]: r for r in _t(exp, "shap_vs_permutation")}
    tr = _trace(_chart(at, "mean |SHAP| with 95% CI"))
    assert list(tr["y"]) == [r["feature"] for r in rows]
    _close(_arr(tr["x"]), [r["mean_abs_shap"] for r in rows])
    _close(_arr(tr["error_x"]["array"]),
           [float(r["ci_high"]) - float(r["mean_abs_shap"]) for r in rows])
    _close(_arr(tr["error_x"]["arrayminus"]),
           [float(r["mean_abs_shap"]) - float(r["ci_low"]) for r in rows])
    df = _frame(at, "Rank", "Feature", "95% CI", "Permutation rank (Phase 3)")
    assert list(df["Feature"]) == [r["feature"] for r in rows]
    assert list(df["Mean |SHAP|"]) == [_num(r["mean_abs_shap"], 4) for r in rows]
    assert list(df["Permutation rank (Phase 3)"]) == \
        [int(perm[r["feature"]]["permutation_rank"]) for r in rows]
    assert list(df["Same rank in resamples"]) == \
        [_pct(r["share_resamples_same_rank"]) for r in rows]
    s = _j(exp, "shap_summary")
    assert s["ranking"] == [r["feature"] for r in rows]
    rho = s["shap_vs_permutation"]["spearman_rank_correlation"]
    assert f"orderings is {_num(rho)}" in _all_text(at)


def test_top_three_match_the_comparison_summary(views):
    c = _json("explainability/comparison/comparison_summary.json")
    for exp in ("a", "b"):
        top = c["top3_shap"][paths.EXPERIMENTS[exp]["key"]]
        assert _features(exp)[:3] == top
        assert f"Top three: {top[0]}, {top[1]} and {top[2]}" in html.unescape(
            _all_text(views[exp]))


@pytest.mark.parametrize("exp", ["a", "b"])
def test_signed_and_category_charts_equal_the_sources(views, exp):
    at = views[exp]
    rows = sorted(_t(exp, "shap_global_importance"), key=lambda r: int(r["rank"]))
    tr = _trace(_chart(at, "signed mean SHAP per feature"))
    assert list(tr["y"]) == [r["feature"] for r in rows]
    _close(_arr(tr["x"]), [r["mean_shap"] for r in rows])
    lv = _t(exp, "shap_category_levels")
    tr = _trace(_chart(at, "mean SHAP per category level"))
    assert list(tr["y"]) == [f"{r['feature']}: {r['level']}" for r in lv]
    _close(_arr(tr["x"]), [r["mean_shap"] for r in lv])
    df = _frame(at, "Feature", "Level", "Rows pushed toward churn")
    assert list(df["Rows"]) == [f"{int(r['rows']):,}" for r in lv]
    # the level averages, weighted by rows, add back to the signed mean of the category
    signed = {r["feature"]: float(r["mean_shap"]) for r in rows}
    for f in explain.CATEGORICAL:
        part = [r for r in lv if r["feature"] == f]
        n = sum(int(r["rows"]) for r in part)
        assert n == 2000
        w = sum(int(r["rows"]) * float(r["mean_shap"]) for r in part) / n
        assert abs(w - signed[f]) < 2e-4


# ------------------------------------------------------------------ 2. feature effects

@pytest.mark.parametrize("exp", ["a", "b"])
def test_shap_by_value_chart_equals_the_source(views, exp):
    f = _features(exp)[0]                             # the default pick
    rows = [r for r in _t(exp, "shap_by_value") if r["feature"] == f]
    kept = [r for r in rows if int(r["rows"]) >= explain.MIN_GROUP_ROWS]
    tr = _trace(_chart(views[exp], f"mean SHAP of {f} at each value"))
    _close(_arr(tr["y"]), [r["mean_shap"] for r in kept])
    assert [int(x) for x in _arr(tr["customdata"])] == [int(r["rows"]) for r in kept]


def test_small_values_are_left_out_of_the_shap_by_value_chart():
    at = _render("a")
    at.segmented_control(key="me_dep_a").set_value("Age").run()
    rows = [r for r in _t("a", "shap_by_value") if r["feature"] == "Age"]
    small = [r for r in rows if int(r["rows"]) < explain.MIN_GROUP_ROWS]
    assert small                                       # the saved table has some
    tr = _trace(_chart(at, "mean SHAP of Age at each value"))
    assert min(int(x) for x in _arr(tr["customdata"])) >= explain.MIN_GROUP_ROWS
    assert len(_arr(tr["y"])) == len(rows) - len(small)
    assert f"{len(small)} values with fewer than 20 rows are left out" in _all_text(at)


@pytest.mark.parametrize("exp", ["a", "b"])
def test_steps_table_equals_the_sources(views, exp):
    steps = [r for r in _t(exp, "shap_steps") if r["shap_step"]]
    cmp_ = {r["feature"]: r for r in _cmp("steps_a_vs_b")
            if r["experiment"] == paths.EXPERIMENTS[exp]["key"]}
    df = _frame(views[exp], "Feature", "Largest SHAP step", "Same place (SHAP / PDP)")
    assert list(df["Feature"]) == [r["feature"] for r in steps]
    assert list(df["Step size"]) == [_signed(r["shap_step"]) for r in steps]
    for r, shown in zip(steps, df["Same place (SHAP / PDP)"]):
        c = cmp_.get(r["feature"])
        if c is None or not c.get("phase2_churn_rate_step"):
            assert shown == "not compared"
        else:
            s = "yes" if c["shap_step_matches_phase2"] == "True" else "no"
            p = "yes" if c["pdp_step_matches_phase2"] == "True" else "no"
            assert shown == f"{s} / {p}"
    m = _json("explainability/comparison/comparison_summary.json")["steps_matching_phase2"][
        paths.EXPERIMENTS[exp]["key"]]
    assert f"{m['shap']} of {m['features']} step locations match Phase 2" in \
        html.unescape(_all_text(views[exp]))


def test_age_support_calls_post_hoc_table_hides_small_bands(views):
    rows = _t("a", "interaction_age_support_calls_posthoc")
    big = [r for r in rows if int(r["rows"]) >= explain.MIN_GROUP_ROWS]
    assert len(big) < len([r for r in rows if int(r["rows"]) > 0])   # one band is hidden
    df = _frame(views["a"], "Support Calls", "Age below 10 × Support Calls")
    assert list(df["Rows"]) == [f"{int(r['rows']):,}" for r in big]
    assert list(df["Mean pair interaction"]) == [_signed(r["mean_pair_interaction"])
                                                 for r in big]
    text = html.unescape(_all_text(views["a"]))
    sp = [r for r in _t("a", "interaction_suspected_pairs")
          if r["pair"] == "Age x Support Calls"][0]
    assert f"holds {int(sp['rule_cell_rows'])} sample rows" in text
    assert "chosen after looking at the results" in text
    assert re.search(r'cip-badge[^>]*>H</span><strong>Post hoc', _all_text(views["a"]))


# ------------------------------------------------------------------ 3. interactions

@pytest.mark.parametrize("exp", ["a", "b"])
def test_interaction_counts_and_chart_equal_the_sources(views, exp):
    at = views[exp]
    pairs = sorted(_t(exp, "interaction_pairs"), key=lambda r: int(r["rank"]))
    assert len(pairs) == 45
    for r in pairs:                                   # labels follow the pre-set criteria
        lo = float(r["ci_low"])
        want = "clear" if lo >= 0.01 else "weak" if lo >= 0.002 else "negligible"
        assert r["strength"] == want, r["pair"]
    counts = _j(exp, "interaction_summary")["strength_counts"]
    cmp_ = [r for r in _cmp("interactions_a_vs_b")
            if r["experiment"] == paths.EXPERIMENTS[exp]["key"]][0]
    assert [int(cmp_[f"pairs_{k}"]) for k in counts] == list(counts.values())
    text = html.unescape(_all_text(at))
    for k, v in counts.items():
        assert f"{v} of 45" in text
    ch = _chart(at, f"strongest {page.TOP_PAIRS} feature pairs")
    shown = {}
    for tr in ch["data"]:
        for y, x in zip(tr["y"], _arr(tr["x"])):
            shown[y] = (tr["name"].lower(), float(x))
    top = pairs[:page.TOP_PAIRS]
    assert set(shown) == {r["pair"] for r in top}
    for r in top:
        assert shown[r["pair"]][0] == r["strength"]
        assert abs(shown[r["pair"]][1] - float(r["mean_abs_interaction"])) < 1e-9
    assert f"Strongest pair: {cmp_['top_pair']}" in text


@pytest.mark.parametrize("exp", ["a", "b"])
def test_interaction_share_chart_equals_the_source(views, exp):
    rows = sorted(_t(exp, "interaction_by_feature"),
                  key=lambda r: float(r["interaction_share"]), reverse=True)
    tr = _trace(_chart(views[exp], "share of each feature's effect from pairs"))
    assert list(tr["y"]) == [r["feature"] for r in rows]
    _close(_arr(tr["x"]), [float(r["interaction_share"]) * 100 for r in rows], tol=1e-6)


def test_phase2_rule_table_equals_the_source(views):
    rows = _t("a", "interaction_suspected_pairs")
    df = _frame(views["a"], "Pair", "Phase 2 rule", "Rank of 45")
    assert list(df["Pair"]) == [r["pair"] for r in rows]
    assert list(df["Rank of 45"]) == [int(r["rank_of_45"]) for r in rows]
    assert list(df["Strength"]) == [r["strength"] for r in rows]
    toward = sum(float(r["rule_cell_ci_low"]) > 0 for r in rows)
    text = html.unescape(_all_text(views["a"]))
    assert f"{toward} of {len(rows)} rules line up with the model" in text
    assert "agreement is expected rather than independent support" in text


@pytest.mark.parametrize("exp", ["a", "b"])
def test_interaction_limits_are_stated(views, exp):
    text = _all_text(views[exp])
    assert "path-dependent TreeSHAP only" in text
    assert "one-hot columns" in text
    assert "heuristic" in text                        # the dependence-plot colour


# ------------------------------------------------------------------ 4. PDP and ICE

@pytest.mark.parametrize("exp", ["a", "b"])
def test_pdp_row_shares_equal_the_source(views, exp):
    rows = _t(exp, "pdp_ice_summary")
    ch = _chart(views[exp], "how rows respond at the PDP's largest step")
    for name, col in (("Moves < 0.01", "share_rows_unaffected"),
                      ("Moves with the PDP", "share_rows_same_direction"),
                      ("Moves against it", "share_rows_opposite_direction")):
        _close(_arr(_trace(ch, name)["x"]), [float(r[col]) * 100 for r in rows])
    flagged = sum(r["pdp_conceals_variation"] == "True" for r in rows)
    assert flagged == len(rows)
    assert sorted(_j(exp, "pdp_summary")["pdp_conceals_variation"]) == \
        sorted(r["feature"] for r in rows)
    assert f"hides large differences for {flagged} of {len(rows)} features" in \
        _all_text(views[exp])


@pytest.mark.parametrize("exp,feature,step,jump,flat,same,opp", [
    ("a", "Age", "50 → 51", "+0.470", "50.5%", "49.5%", "0.0%"),
    ("b", "Payment Delay", "15 → 16", "+0.404", "43.6%", "52.3%", "4.0%"),  # 0.5235
])
def test_named_pdp_patterns_equal_the_source(views, exp, feature, step, jump, flat, same,
                                             opp):
    r = [x for x in _t(exp, "pdp_ice_summary") if x["feature"] == feature][0]
    assert _signed(r["pdp_jump"]) == jump
    assert (_pct(r["share_rows_unaffected"]), _pct(r["share_rows_same_direction"]),
            _pct(r["share_rows_opposite_direction"])) == (flat, same, opp)
    text = html.unescape(_all_text(views[exp]))
    assert f"{feature} {step}: one average, two groups of rows" in \
        [h.value for h in views[exp].subheader]
    assert f"Average change {jump}" in text
    assert (f"{flat} of rows barely move, {same} move with the average and {opp} move "
            "against it") in text


@pytest.mark.parametrize("exp", ["a", "b"])
def test_pdp_curves_equal_the_source(views, exp):
    f = PDP_HIGHLIGHT[exp]                            # the default pick
    rows = [r for r in _t(exp, "pdp_values") if r["feature"] == f]
    ch = _chart(views[exp], f"partial dependence of {f}")
    allrows = [r for r in rows if r["group"] == "all rows"]
    _close(_arr(_trace(ch, "PDP, all rows")["y"]),
           [r["mean_predicted_probability"] for r in allrows])
    groups = sorted({r["group"] for r in rows} - {"all rows"})
    for g in groups:
        part = [r for r in rows if r["group"] == g]
        tr = _trace(ch, f"{g} ({int(part[0]['rows']):,} rows)")
        _close(_arr(tr["y"]), [r["mean_predicted_probability"] for r in part])
    thr = _json(f"models/{DIR[exp]}/metrics.json")["threshold"]
    assert [s["y0"] for s in ch["layout"]["shapes"]] == [thr]


@pytest.mark.parametrize("exp", ["a", "b"])
def test_one_feature_at_a_time_limits_are_stated(views, exp):
    text = _all_text(views[exp])
    assert "holds the other nine where they are" in text
    assert "may not occur in the file" in text


# ------------------------------------------------------------------ 5. individual explanations

@pytest.mark.parametrize("exp", ["a", "b"])
def test_threshold_crossing_equals_the_sources(views, exp):
    rows = _t(exp, "threshold_crossing_summary")
    saved = {r["outcome_at_threshold"]: r for r in
             _j(exp, "crossing_summary")["sample_no_single_feature_crosses"]}
    big = [g for g, r in saved.items() if r["rows"] >= explain.MIN_GROUP_ROWS]
    ch = _chart(views[exp], "rows one feature alone can move across the threshold")
    assert len(ch["data"]) == len(big)
    for g in big:
        tr = _trace(ch, f"{g} ({saved[g]['rows']:,} rows)")
        part = {r["feature"]: float(r["share_can_cross"]) for r in rows
                if r["outcome_at_threshold"] == g}
        _close(_arr(tr["x"]), [part[f] * 100 for f in tr["y"]])
        n, none = saved[g]["rows"], saved[g]["rows_no_single_feature_crosses"]
        assert (f"{g[:1].upper() + g[1:]}: {none:,} of {n:,} rows can't be flipped by any "
                "one feature") in html.unescape(_all_text(views[exp]))


def test_b_hides_its_one_row_false_negative_group(views):
    c = explain.crossing("b")
    assert c["hidden"] == {"churner, predicted stay (FN)": 1}
    assert "churner, predicted stay (FN)" not in json.dumps(_charts(views["b"]))
    assert "fewer than 20 rows in the sample are not shown" in _all_text(views["b"])
    assert explain.crossing("a")["hidden"] == {}


@pytest.mark.parametrize("exp", ["a", "b"])
def test_waterfall_reading_uses_the_saved_base_and_additivity(views, exp):
    s = _j(exp, "shap_summary")
    text = _all_text(views[exp])
    assert f"({s['base_value_path_dependent']:.4f} in this experiment)" in text
    assert f"to within {s['max_additivity_error']['path_dependent_grouped']}" in text


def test_total_spend_split_equals_the_source(views):
    node = _j("a", "local_summary")["total_spend_near_500"]
    top = node["most_common_split_thresholds"][0]
    text = html.unescape(_all_text(views["a"]))
    assert f"{top['splits']} of {node['trees']} trees split Total Spend at " \
           f"{top['threshold']:g}" in text
    h = node["holdout"]["exactly_500"]
    assert f"Exactly 500.00: {h['churners']} of {h['rows']}" in text
    assert re.search(r'cip-badge[^>]*>H</span><strong>This fits some of A', _all_text(views["a"]))


# ------------------------------------------------------------------ 6. method

@pytest.mark.parametrize("exp", ["a", "b"])
def test_method_chart_and_flags_equal_the_sources(views, exp):
    rows = sorted(_t(exp, "shap_method_agreement"), key=lambda r: int(r["rank_path_dependent"]))
    ch = _chart(views[exp], "mean |SHAP| under the two TreeSHAP methods")
    _close(_arr(_trace(ch, "Path-dependent")["x"]), [r["mean_abs_path_dependent"] for r in rows])
    _close(_arr(_trace(ch, "Interventional")["x"]), [r["mean_abs_interventional"] for r in rows])
    agree = _j(exp, "shap_summary")["method_agreement"]
    flagged = agree["features_with_substantial_disagreement"]
    assert sorted(flagged) == sorted(r["feature"] for r in rows
                                     if r["substantial_disagreement"] == "True")
    text = html.unescape(_all_text(views[exp]))
    assert f"Rank correlation {_num(agree['spearman_rank_correlation'])}; " \
           f"{len(flagged)} feature" in text
    assert ("Same top three under both methods: "
            + ("yes" if agree["same_top3"] else "no")) in text


@pytest.mark.parametrize("exp", ["a", "b"])
def test_checks_table_equals_the_saved_checks(views, exp):
    s = _j(exp, "shap_summary")
    ic = _j(exp, "interaction_summary")["checks"]
    df = _frame(views[exp], "Check", "Largest error")
    errs = list(df["Largest error"])
    assert errs[:3] == [s["max_additivity_error"][k] for k in
                        ("path_dependent_onehot", "path_dependent_grouped",
                         "interventional_onehot")]
    assert errs[3:6] == [ic["rows_sum_to_shap_values"],
                         ic["total_plus_base_equals_prediction"], ic["symmetric"]]
    assert errs[6] == _j(exp, "pdp_summary")["ice_at_own_value_max_gap"]
    assert errs[7] == _j(exp, "crossing_summary")["own_prediction_reproduced_max_gap"]
    assert errs[8] == ("identical" if s["repeat_identical"] is True else "differs")
    text = _all_text(views[exp])
    assert "**probability scale**" in text
    assert f"churn rate ({s['sample_churn_rate']:.4f})" in text


@pytest.mark.parametrize("exp", ["a", "b"])
def test_methods_and_limitations_are_explained(views, exp):
    text = _all_text(views[exp])
    for phrase in ("**Path-dependent TreeSHAP**", "**Interventional TreeSHAP**",
                   "Known limitations", "One-hot grouping", "Colour of the dependence plots",
                   "O: counted directly", "H: my hypothesis"):
        assert phrase in text, phrase


# ------------------------------------------------------------------ compare view

def test_compare_tables_equal_the_sources(views):
    at = views["compare"]
    ra = _cmp("rank_agreement")
    df = _frame(at, "Comparison", "Where", "Spearman ρ")
    assert list(df["Spearman ρ"]) == [_num(r["rho"]) for r in
                                      sorted(ra, key=lambda r: not r["comparison"]
                                             .startswith("within"))]
    df = _frame(at, "Experiment", "Pairs clear / weak / negligible")
    for exp, row in zip(("a", "b"), df.to_dict("records")):
        c = _j(exp, "interaction_summary")["strength_counts"]
        assert row["Pairs clear / weak / negligible"] == \
            f"{c['clear']} / {c['weak']} / {c['negligible']}"
        top = sorted(_t(exp, "interaction_pairs"), key=lambda r: int(r["rank"]))[0]["pair"]
        assert row["Strongest pair"] == top
    df = _frame(at, "Experiment", "Group", "No single feature flips it")
    want = []
    for exp in ("a", "b"):
        for r in _j(exp, "crossing_summary")["sample_no_single_feature_crosses"]:
            if r["rows"] >= explain.MIN_GROUP_ROWS:
                want.append((paths.EXPERIMENTS[exp]["label"], r["outcome_at_threshold"],
                             f"{r['rows_no_single_feature_crosses']:,}"))
    got = list(zip(df["Experiment"], df["Group"], df["No single feature flips it"]))
    assert sorted(got) == sorted(want)


def test_compare_hypothesis_is_labelled(views):
    text = _all_text(views["compare"])
    assert re.search(r'cip-badge[^>]*>H</span><strong>My working explanation', text)
    assert "I haven't tested this" in text


# ------------------------------------------------------------------ labels, sources, privacy

@pytest.mark.parametrize("view", ["a", "b", "compare"])
def test_every_claim_has_a_label_and_every_block_a_source(views, view):
    text = _all_text(views[view])
    claims = text.count('class="cip-claim"')
    badges = len(re.findall(r'class="cip-claim"><span class="cip-badge"', text))
    assert claims and claims == badges
    sources = re.findall(r"<code>(reports/[^<]+)</code>", text)
    assert len(sources) >= 3
    for s in sources:
        assert (ROOT / s.split(" (")[0]).exists(), s


@pytest.mark.parametrize("exp", ["a", "b"])
def test_hypotheses_are_marked_as_mine(views, exp):
    text = _all_text(views[exp])
    assert "My reading" in text
    assert re.search(r'cip-badge[^>]*>H<', text)
    assert re.search(r'cip-badge[^>]*>M<', text)


@pytest.mark.parametrize("view", ["a", "b", "compare"])
def test_internal_cases_and_rows_are_never_shown(views, view):
    at = views[view]
    for df in at.dataframe:
        cols = [str(c).lower() for c in df.value.columns]
        assert not any("customer" in c or c in ("id", "index", "case") for c in cols)
        assert len(df.value) <= 20
    text = _text(at)
    assert "waterfall_" not in text and "_sample" not in text
    # The internal-case part is in the next test (marked needs_internal_cases).


@pytest.mark.needs_internal_cases
@pytest.mark.parametrize("view", ["a", "b", "compare"])
def test_no_internal_case_value_is_shown(views, view):
    text = _text(views[view])
    for exp in DIR:
        for row in _t(exp, "local_cases"):
            assert not re.search(rf"\b{re.escape(row['case'])}\b", text), row["case"]
            for col in ("predicted_probability", "sum_of_shap"):
                v = row[col]
                if v not in ("0.000000", "1.000000"):
                    assert v not in text and v.rstrip("0") not in text, (row["case"], col)


@pytest.mark.parametrize("view", ["a", "b"])
def test_only_registered_figures_are_shown(views, view):
    shown = re.findall(r"<code>(reports/[^<]+\.png)</code>", _all_text(views[view]))
    allowed = {paths.REGISTRY[k].relpath(view if paths.REGISTRY[k].per_experiment else None)
               for k in paths.REGISTRY if k.startswith("explain.fig.")
               and (paths.REGISTRY[k].per_experiment or view == "a")}
    assert shown
    for s in shown:
        assert s.removeprefix("reports/") in allowed, s
        assert "waterfall" not in s


def test_page_never_reads_cases_rows_or_models():
    # code only: the module docstrings name the files that are deliberately not read
    src = "".join((ROOT / f).read_text(encoding="utf-8").split('"""', 2)[2]
                  for f in ("app/views/explainability.py", "app/core/explain.py"))
    for banned in ("local_cases", "local_contributions", "_sample.csv", "waterfall_",
                   "read_csv", "joblib", "pickle", "predict_proba", ".predict(",
                   "import shap", "TreeExplainer"):
        assert banned not in src, banned
    for art in paths.INTERNAL:
        assert art not in src


def test_internal_outputs_are_on_no_page():
    for art in paths.INTERNAL:
        assert not paths.REGISTRY[art].pages
    assert "explain.age_by_support_calls" not in paths.REGISTRY   # cells down to one row


# ------------------------------------------------------------------ broken files

def test_missing_file_hides_only_its_block(tmp_path, monkeypatch):
    root = copy_into(tmp_path, *INPUTS)
    (root / "reports/explainability/experiment_a/tables/shap_category_levels.csv").unlink()
    monkeypatch.setenv("CIP_ROOT", str(root))
    at = _render("a")
    assert not at.exception and not at.error
    warnings = "\n".join(w.value for w in at.warning)
    assert "shap_category_levels.csv" in warnings
    assert len(at.warning) == 1
    heads = [h.value for h in at.subheader]
    assert "Category features, level by level" not in heads
    assert "Which features the model relies on most" in heads
    assert not _render("b").warning                    # the other experiment is unaffected


def test_missing_figure_hides_only_the_figure(tmp_path, monkeypatch):
    root = copy_into(tmp_path, *INPUTS)
    (root / "reports/explainability/experiment_b/figures/shap_beeswarm.png").unlink()
    monkeypatch.setenv("CIP_ROOT", str(root))
    at = _render("b")
    assert not at.exception
    assert len(at.warning) == 1 and "shap_beeswarm.png" in at.warning[0].value
    assert len(_charts(at)) == len(_charts(_render("b")))


def test_inconsistent_interaction_label_hides_the_block(tmp_path, monkeypatch):
    root = copy_into(tmp_path, *INPUTS)
    f = root / "reports/explainability/experiment_b/tables/interaction_pairs.csv"
    rows = list(csv.DictReader(f.open(encoding="utf-8")))
    rows[0]["strength"] = "weak"                       # its CI says clear
    with f.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    monkeypatch.setenv("CIP_ROOT", str(root))
    at = _render("b")
    assert not at.exception
    assert "doesn't follow from its CI" in "\n".join(w.value for w in at.warning)
    assert "Which features the model combines" not in [h.value for h in at.subheader]
    assert "Which features the model relies on most" in [h.value for h in at.subheader]
    assert not _render("a").warning


def test_inconsistent_pdp_flag_hides_the_pdp_blocks(tmp_path, monkeypatch):
    root = copy_into(tmp_path, *INPUTS)
    f = root / "reports/explainability/experiment_a/tables/pdp_ice_summary.csv"
    rows = list(csv.DictReader(f.open(encoding="utf-8")))
    rows[0]["pdp_conceals_variation"] = "False"
    with f.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    monkeypatch.setenv("CIP_ROOT", str(root))
    at = _render("a")
    assert not at.exception
    assert "hides variation" in "\n".join(w.value for w in at.warning)
    assert "Average effect versus row-by-row effect" not in [h.value for h in at.subheader]


def test_rendering_every_view_changes_no_protected_file():
    before = fingerprint()
    for v in ("a", "b", "compare"):
        _render(v)
    test_small_values_are_left_out_of_the_shap_by_value_chart()
    assert fingerprint() == before


# ------------------------------------------------------------------ explain.py unit tests

@pytest.mark.parametrize("ci_low,label", [(0.01, "clear"), (0.0099, "weak"), (0.002, "weak"),
                                          (0.0019, "negligible"), (-0.1, "negligible")])
def test_strength_follows_the_preset_criteria(ci_low, label):
    assert explain._strength(ci_low) == label


@pytest.mark.parametrize("exp", ["a", "b"])
def test_sample_rows_agree_across_the_summaries(exp):
    assert explain.sample_rows(exp) == 2000


def test_unknown_experiment_is_refused():
    with pytest.raises(ValueError):
        explain.importance("c")


def test_compare_importance_keeps_one_row_per_feature_and_experiment():
    d = explain.compare_importance().data
    assert len(d) == 20
    assert sorted(d.groupby("experiment").size().to_dict().values()) == [10, 10]
    assert not d.duplicated(["experiment", "feature"]).any()


def test_explain_errors_are_artefact_errors():
    assert issubclass(facts.FactError, artefacts.ArtefactError)


def test_grid_key_finds_values_written_differently():
    curve = {"50": 0.1, "51.0": 0.2, "Male": 0.3}
    assert explain._grid_key(50, curve) == "50"
    assert explain._grid_key("51", curve) == "51.0"
    assert explain._grid_key("Male", curve) == "Male"
    with pytest.raises(facts.FactError):
        explain._grid_key(52, curve)
