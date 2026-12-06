"""Step 6.5: the Model Performance page and `core/performance.py`.

Numbers and chart data are compared with an independent read of the saved Phase 3 files
(csv / json modules, not the app's loader). The other tests guard the rules for this
page: the experiments stay separate and are never pooled, the threshold is described as
an F1 choice and not a cost-based one, calibration is not overstated, every claim carries
an evidence label and a source, no identifier or row-level record is shown, a broken file
hides only its own block, and nothing is written.
"""

import csv
import html
import json
import re

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.core import facts, paths
from app.core import performance as perf
from app.ui import fmt, nav, theme
from app.views import model_performance as page
from app_helpers import REPORTS, ROOT, copy_into, fingerprint, needs_outputs
from test_app_overview_methodology import BANNED, _all_text
from test_app_pages import TIMEOUT, _page_script

pytestmark = needs_outputs

OTHER = {"a": "b", "b": "a"}
DIR = {"a": "experiment_a", "b": "experiment_b"}
INPUTS = ("reports/models", "reports/audit", "reports/eda", "reports/statistical_analysis",
          "reports/explainability/comparison")
SCORE_KEYS = ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc",
              "average_precision")


# ------------------------------------------------------------------ helpers

def _csv(rel):
    with open(REPORTS / rel, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _json(rel):
    return json.loads((REPORTS / rel).read_text(encoding="utf-8"))


def _tables(exp, name):
    return _csv(f"models/{DIR[exp]}/tables/{name}.csv")


def _metrics(exp):
    return _json(f"models/{DIR[exp]}/metrics.json")


def _holdout_rows(exp):
    return {r["model"]: r for r in _tables(exp, "holdout_metrics")}


def _render(view=None) -> AppTest:
    at = AppTest.from_function(_page_script, args=(str(ROOT), "model_performance"),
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


def _trace(ch: dict, name: str) -> dict:
    found = [t for t in ch["data"] if t.get("name") == name]
    assert len(found) == 1, (name, [t.get("name") for t in ch["data"]])
    return found[0]


def _text(at: AppTest) -> str:
    """Everything a visitor can read, including table cells and chart text."""
    parts = [_all_text(at)]
    parts += [df.value.to_string() for df in at.dataframe]
    parts += [json.dumps(ch) for ch in _charts(at)]
    return "\n".join(parts)


def _frame(at: AppTest, first_col: str, *cols: str) -> pd.DataFrame:
    found = [d.value for d in at.dataframe
             if list(d.value.columns[:1]) == [first_col]
             and all(c in d.value.columns for c in cols)]
    assert len(found) == 1, [list(d.value.columns) for d in at.dataframe]
    return found[0]


def _close(a, b, tol=1e-6):
    assert len(a) == len(b), (a, b)
    for x, y in zip(a, b):
        assert abs(float(x) - float(y)) <= tol, (a, b)


def _score(x) -> str:
    return page._score(float(x))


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
        assert any(_title(c).startswith("Experiment A<br>") for c in _charts(at))


def test_selector_switches_view_and_keeps_it_in_the_url():
    at = _render("a")
    ctrl = at.segmented_control(key="mp_view")
    assert list(ctrl.options) == list(page.VIEWS.values())
    ctrl.set_value("compare").run()
    assert not at.exception
    assert "compare" in str(at.query_params["exp"])
    assert page.NOT_VALIDATION in _all_text(at)
    at.segmented_control(key="mp_view").set_value("b").run()
    assert "b" in str(at.query_params["exp"])
    assert all(_title(c).startswith("Experiment B<br>") for c in _charts(at))


def test_controls_change_the_charts_without_errors():
    at = _render("a")
    at.segmented_control(key="mp_cv_metric_a").set_value("F1").run()
    assert not at.exception
    assert _chart(at, "cross-validation F1")
    at.segmented_control(key="mp_cal_part_a").set_value("oof").run()
    assert not at.exception
    assert _chart(at, "calibration out-of-fold")
    at.toggle(key="mp_zoom_a").set_value(True).run()
    assert not at.exception
    lo, hi = _chart(at, "by threshold")["layout"]["yaxis"]["range"]
    assert hi - lo < 0.1                                  # zoomed, not 0 to 1


def test_links_to_the_related_pages(views):
    assert f"See {nav.TITLES[paths.DATA]}" in _all_text(views["a"])
    assert f"See {nav.TITLES[paths.COMPARE]}" in _all_text(views["compare"])


@pytest.mark.parametrize("view", ["a", "b", "compare"])
def test_no_banned_wording(views, view):
    text = _all_text(views[view]).lower()
    assert not [p for p in BANNED if p in text]


# ------------------------------------------------------------------ experiment separation

@pytest.mark.parametrize("exp", ["a", "b"])
def test_experiment_view_shows_one_experiment_only(views, exp):
    at = views[exp]
    label = paths.EXPERIMENTS[exp]["label"]
    other = paths.EXPERIMENTS[OTHER[exp]]
    for ch in _charts(at):
        assert _title(ch).startswith(label + "<br>")
        for tr in ch["data"]:
            colour = json.dumps(tr.get("marker", {})) + json.dumps(tr.get("line", {}))
            assert theme.EXPERIMENT_COLOUR[OTHER[exp]] not in colour
    text = _all_text(at)
    assert f"{other['label']} (" not in text
    # The other experiment's holdout size never appears.
    assert fmt.count(facts.experiment_setup(OTHER[exp]).value["holdout"]) not in _text(at)
    assert f"describes {page.VIEWS[exp]} only" in text


def test_compare_view_keeps_the_experiments_apart(views):
    at = views["compare"]
    text = _all_text(at)
    assert page.NOT_VALIDATION in text
    assert "never pooled" in text
    assert not at.tabs
    for ch in _charts(at):
        names = [t["name"] for t in ch["data"]]
        assert names == [f"{e['label']} ({e['source']})" for e in paths.EXPERIMENTS.values()]
        assert "each experiment on its own holdout" in _title(ch)
    # No number is a pooled figure: the holdouts are never added together.
    pooled = sum(facts.experiment_setup(e).value["holdout"] for e in "ab")
    assert fmt.count(pooled) not in _text(at)
    checks = _frame(at, "Check")
    assert list(checks.columns[1:]) == [e["label"] for e in paths.EXPERIMENTS.values()]


@pytest.mark.parametrize("view", ["a", "b", "compare"])
def test_b_is_never_called_external_validation(views, view):
    text = _all_text(views[view]).lower()
    assert "external validation" not in text
    assert "validates experiment a" not in text


# ------------------------------------------------------------------ overview and selection

@pytest.mark.parametrize("exp", ["a", "b"])
def test_overview_names_the_setup_from_the_sources(views, exp):
    text = _all_text(views[exp])
    cfg = _json(f"models/{DIR[exp]}/config.json")
    m = _metrics(exp)
    assert m["final_model"] == "random_forest_tuned"
    for f in _json(f"models/{DIR[exp]}/leakage_checks.json")["feature_columns"]:
        assert f in text
    assert "CustomerID" in text and "dropped" in text
    for code in cfg["models"] if isinstance(cfg.get("models"), list) else page.MODEL_NOTES:
        assert code in page.MODEL_NOTES
    tuned = _json(f"models/{DIR[exp]}/selection.json")["tuned_params"]
    settings = _frame(views[exp], "Setting", "Value", "Parameter")
    for key, value in tuned.items():
        assert key.split("__")[-1] in settings["Parameter"].tolist()
        assert str(value) in settings["Value"].tolist()


@pytest.mark.parametrize("exp", ["a", "b"])
def test_cv_chart_and_table_equal_cv_summary(views, exp):
    at = views[exp]
    rows = _tables(exp, "cv_summary")
    ch = _chart(at, "cross-validation PR-AUC")
    _close(_trace(ch, "Validation folds (mean ± SD)")["x"],
           [r["val_average_precision_mean"] for r in rows])
    _close(_trace(ch, "Validation folds (mean ± SD)")["error_x"]["array"],
           [r["val_average_precision_sd"] for r in rows])
    _close(_trace(ch, "Training folds (mean)")["x"],
           [r["train_average_precision_mean"] for r in rows])
    assert [r["model"] for r in rows] == list(perf.CV_MODELS)
    table = _frame(at, "Model", "PR-AUC", "Training F1")
    assert len(table) == len(rows)
    for (_, shown), r in zip(table.iterrows(), rows):
        assert shown["Model"].removesuffix(" (selected)") == page._name(r["model"])
        assert shown["PR-AUC"].startswith(f"{float(r['val_average_precision_mean']):.6f}")
        assert shown["F1"].startswith(f"{float(r['val_f1_mean']):.6f}")


@pytest.mark.parametrize("exp", ["a", "b"])
def test_selection_rule_and_its_limits_equal_selection_json(views, exp):
    text = _all_text(views[exp])
    sel = _json(f"models/{DIR[exp]}/selection.json")
    assert sel["chosen_model"] == "random_forest_tuned"
    assert f"{sel['best_mean_pr_auc']:.6f}" in text
    assert page._lname(sel["best_mean_model"]) in text
    for m in sel["candidates_within_1se"]:
        assert page._lname(m) in text
    assert "It was not the best model on every metric" in text
    # The claim is data-driven: some candidate really did beat it on F1.
    cv = {r["model"]: r for r in _tables(exp, "cv_summary")}
    assert any(float(r["val_f1_mean"]) > float(cv["random_forest_tuned"]["val_f1_mean"])
               for r in cv.values())


# ------------------------------------------------------------------ holdout numbers

@pytest.mark.parametrize("exp", ["a", "b"])
def test_holdout_cards_equal_the_saved_metrics(views, exp):
    text = _all_text(views[exp])
    m = _metrics(exp)["holdout_at_0.5"]
    for key in ("average_precision", "roc_auc", "f1", "precision", "recall"):
        assert _score(m[key]) in text, key
    assert f"{int(m['fp'])} FP, {int(m['fn'])} FN" in text
    assert f"of {fmt.count(int(m['n']))} rows" in text


@pytest.mark.parametrize("exp", ["a", "b"])
def test_holdout_table_equals_holdout_metrics_csv(views, exp):
    rows = _tables(exp, "holdout_metrics")
    table = _frame(views[exp], "Model", "Threshold", "Balanced accuracy", "FP", "FN")
    assert len(table) == len(rows) == 4
    for (_, shown), r in zip(table.iterrows(), rows):
        assert shown["Threshold"] == f"{float(r['threshold']):g}"
        for label, key in page.HOLDOUT_METRICS.items():
            assert shown[label] == _score(r[key]), (r["model"], key)
        assert shown["Brier"] == f"{float(r['brier']):.6f}"
        assert shown["FP"] == fmt.count(int(r["fp"]))
        assert shown["FN"] == fmt.count(int(r["fn"]))


@pytest.mark.parametrize("exp", ["a", "b"])
def test_metrics_json_and_holdout_table_agree(exp):
    """The two saved records of the final model's holdout scores are the same numbers."""
    m = _metrics(exp)
    rows = _holdout_rows(exp)
    thr_row = rows[f"random_forest_tuned@{m['threshold']:g}"]
    for node, row in (("holdout_at_0.5", rows["random_forest_tuned"]),
                      ("holdout_at_threshold", thr_row)):
        for key in SCORE_KEYS + ("brier", "tn", "fp", "fn", "tp"):
            assert abs(float(row[key]) - float(m[node][key])) <= 5e-6, (node, key)


@pytest.mark.parametrize("exp", ["a", "b"])
def test_holdout_bar_chart_equals_the_source(views, exp):
    ch = _chart(views[exp], "holdout scores at a 0.5 cut-off")
    rows = _holdout_rows(exp)
    for code in perf.HOLDOUT_MODELS:
        tr = _trace(ch, page._name(code))
        assert tr["x"] == list(page.HOLDOUT_METRICS)
        _close(tr["y"], [rows[code][k] for k in page.HOLDOUT_METRICS.values()])
    assert len(ch["data"]) == 3                       # the tuned-threshold row is not a bar


@pytest.mark.parametrize("exp", ["a", "b"])
def test_dummy_baseline_caption_equals_the_source(views, exp):
    d = _holdout_rows(exp)["dummy_majority"]
    text = _all_text(views[exp])
    assert (f"scores {fmt.num(float(d['accuracy']))} accuracy and "
            f"{fmt.num(float(d['f1']))} F1") in text


# ------------------------------------------------------------------ confusion matrices

@pytest.mark.parametrize("exp", ["a", "b"])
def test_confusion_matrices_equal_the_counts(views, exp):
    at = views[exp]
    rows = _holdout_rows(exp)
    thr = _metrics(exp)["threshold"]
    for title, code in ((f"Final model at 0.5", "random_forest_tuned"),
                        (f"Final model at {thr:g}", f"random_forest_tuned@{thr:g}"),
                        ("Logistic regression at 0.5", "logistic_regression"),
                        ("Majority-class baseline at 0.5", "dummy_majority")):
        r = {k: int(rows[code][k]) for k in ("tn", "fp", "fn", "tp")}
        ch = _chart(at, f"{paths.EXPERIMENTS[exp]['label']} {title}")
        tr = ch["data"][0]
        assert tr["type"] == "heatmap"
        assert tr["x"] == ["Predicted stayed", "Predicted churned"]
        assert tr["y"] == ["Actually stayed", "Actually churned"]
        neg, pos = r["tn"] + r["fp"], r["fn"] + r["tp"]
        _close(tr["z"][0], [r["tn"] / neg if neg else 0, r["fp"] / neg if neg else 0])
        _close(tr["z"][1], [r["fn"] / pos if pos else 0, r["tp"] / pos if pos else 0])
        cells = [tr["text"][0][0], tr["text"][0][1], tr["text"][1][0], tr["text"][1][1]]
        for cell, name, key in zip(cells, ("True negative", "False positive",
                                           "False negative", "True positive"),
                                   ("tn", "fp", "fn", "tp")):
            assert cell.startswith(name) and f"<b>{fmt.count(r[key])}</b>" in cell


@pytest.mark.parametrize("exp", ["a", "b"])
def test_saved_confusion_matrices_are_internally_consistent(exp):
    """The counts add up to the holdout and reproduce the saved rates."""
    n = facts.experiment_setup(exp).value["holdout"]
    for part, n_rows in (("holdout_metrics", n),
                         ("oof_metrics", facts.experiment_setup(exp).value["training_portion"])):
        for r in _tables(exp, part):
            tn, fp, fn, tp = (int(r[k]) for k in ("tn", "fp", "fn", "tp"))
            assert tn + fp + fn + tp == int(r["n"]) == n_rows
            assert abs((tp + tn) / n_rows - float(r["accuracy"])) <= 5e-6
            if tp + fn:
                assert abs(tp / (tp + fn) - float(r["recall"])) <= 5e-6
            if tp + fp:
                assert abs(tp / (tp + fp) - float(r["precision"])) <= 5e-6


@pytest.mark.parametrize("exp", ["a", "b"])
def test_false_positive_and_negative_are_explained_with_the_counts(views, exp):
    text = _all_text(views[exp])
    rows = _holdout_rows(exp)
    thr = _metrics(exp)["threshold"]
    r0, r1 = rows["random_forest_tuned"], rows[f"random_forest_tuned@{thr:g}"]
    assert "A **false positive** is a customer who stayed" in text or \
        "false positive</strong> is a customer who stayed" in text or \
        "false positive" in text.lower()
    assert f"makes {r0['fp']} false positives and {r0['fn']} false negatives" in text
    assert f"at {thr:g} it makes {r1['fp']} and {r1['fn']}" in text


def test_roc_and_pr_curves_are_the_saved_figures_only(views):
    for exp in ("a", "b"):
        at = views[exp]
        assert any(f"models/{DIR[exp]}/figures/holdout_roc_pr.png" in s
                   for s in re.findall(r"<code>([^<]+)</code>", _all_text(at)))
        titles = " ".join(_title(c).lower() for c in _charts(at))
        assert "roc" not in titles.replace("roc-auc", "")
        assert "precision-recall curve" not in titles
    src = (ROOT / "app/core/performance.py").read_text(encoding="utf-8")
    src += (ROOT / "app/views/model_performance.py").read_text(encoding="utf-8")
    assert "roc_curve" not in src and "precision_recall_curve" not in src


# ------------------------------------------------------------------ threshold

@pytest.mark.parametrize("exp", ["a", "b"])
def test_threshold_follows_the_saved_rule(exp):
    rows = _tables(exp, "threshold_curve_oof")
    best = max(float(r["f1"]) for r in rows)
    tied = [float(r["threshold"]) for r in rows if float(r["f1"]) == best]
    pick = min(tied, key=lambda t: abs(t - 0.5))
    assert round(pick, 6) == round(_metrics(exp)["threshold"], 6)
    assert perf.threshold_curve(exp)["ties"] == tied


@pytest.mark.parametrize("exp", ["a", "b"])
def test_threshold_text_and_chart_equal_the_sources(views, exp):
    at = views[exp]
    text = _all_text(at)
    thr = _metrics(exp)["threshold"]
    assert page.NOT_COSTS in text
    assert "not based on" in page.NOT_COSTS and "F1" in page.NOT_COSTS
    assert f"Threshold {thr:g}" in text
    rows = _tables(exp, "threshold_curve_oof")
    ch = _chart(at, "by threshold")
    for name in ("Precision", "Recall", "F1"):
        tr = _trace(ch, name)
        _close(tr["x"], [r["threshold"] for r in rows])
        _close(tr["y"], [r[name.lower()] for r in rows])
    xs = sorted(round(s["x0"], 6) for s in ch["layout"]["shapes"] if s.get("x0") == s.get("x1"))
    assert xs == sorted({round(thr, 6), 0.5})
    assert ch["layout"]["yaxis"]["range"] == [0, 1.02] or ch["layout"]["yaxis"]["range"][0] == 0


def test_ties_are_named_only_where_they_exist(views):
    assert "Here 0.17 tied with it." in _all_text(views["a"])
    assert "tied with it" not in _all_text(views["b"])


@pytest.mark.parametrize("exp", ["a", "b"])
def test_threshold_effect_table_equals_the_sources(views, exp):
    thr = _metrics(exp)["threshold"]
    table = _frame(views[exp], "Data", "Threshold", "FP", "FN")
    expected = []
    for part, name in (("Out-of-fold (training portion)", "oof_metrics"),
                       ("Holdout", "holdout_metrics")):
        rows = {r["model"]: r for r in _tables(exp, name)}
        for code in ("random_forest_tuned", f"random_forest_tuned@{thr:g}"):
            r = rows[code]
            expected.append([part, f"{float(r['threshold']):g}", _score(r["precision"]),
                             _score(r["recall"]), _score(r["f1"]),
                             fmt.count(int(r["fp"])), fmt.count(int(r["fn"]))])
    assert table.values.tolist() == expected


def test_b_says_the_tuned_threshold_made_one_more_holdout_error(views):
    rows = _holdout_rows("b")
    thr = _metrics("b")["threshold"]
    e0 = int(rows["random_forest_tuned"]["fp"]) + int(rows["random_forest_tuned"]["fn"])
    e1 = int(rows[f"random_forest_tuned@{thr:g}"]["fp"]) + \
        int(rows[f"random_forest_tuned@{thr:g}"]["fn"])
    assert e1 == e0 + 1
    assert "one more error than at 0.5" in _all_text(views["b"])
    assert "one more error than at 0.5" not in _all_text(views["a"])


# ------------------------------------------------------------------ calibration

def _ece(rows):
    n = sum(int(r["n"]) for r in rows)
    return sum(int(r["n"]) * abs(float(r["mean_predicted"]) - float(r["observed_rate"]))
               for r in rows) / n


@pytest.mark.parametrize("exp", ["a", "b"])
@pytest.mark.parametrize("model", ["random_forest_tuned", "logistic_regression"])
@pytest.mark.parametrize("part", ["holdout", "oof"])
def test_saved_ece_matches_its_bins(exp, model, part):
    rows = _tables(exp, f"calibration_{part}_{model}")
    ex = facts.experiment_setup(exp).value
    assert sum(int(r["n"]) for r in rows) == ex["holdout" if part == "holdout"
                                                 else "training_portion"]
    assert abs(_ece(rows) - _metrics(exp)[f"{part}_ece"][model]) <= 2e-5
    c = perf.calibration(exp, model, part)
    assert c["ece"] == _metrics(exp)[f"{part}_ece"][model]


@pytest.mark.parametrize("exp", ["a", "b"])
def test_calibration_chart_and_table_equal_the_sources(views, exp):
    at = views[exp]
    ch = _chart(at, "calibration on the holdout")
    assert _trace(ch, "Perfect calibration")["x"] == [0, 1]
    table = _frame(at, "Model", "Brier score", "ECE")
    hold = _holdout_rows(exp)
    m = _metrics(exp)
    for model in ("logistic_regression", "random_forest_tuned"):
        rows = _tables(exp, f"calibration_holdout_{model}")
        tr = _trace(ch, page._name(model))
        _close(tr["x"], [r["mean_predicted"] for r in rows])
        _close(tr["y"], [r["observed_rate"] for r in rows])
        assert [int(v) for v in tr["customdata"]] == [int(r["n"]) for r in rows] or \
            len(tr["marker"]["size"]) == len(rows)
        shown = table[table["Model"] == page._name(model)].iloc[0]
        assert shown["Brier score"] == f"{float(hold[model]['brier']):.6f}"
        assert shown["ECE"] == f"{m['holdout_ece'][model]:.6f}"
        middle = sum(int(r["n"]) for r in rows
                     if float(r["lower"]) >= 0.1 and float(r["upper"]) <= 0.9)
        total = sum(int(r["n"]) for r in rows)
        assert shown["Predictions between 0.1 and 0.9"] == fmt.pct(middle / total, 1)


@pytest.mark.parametrize("exp", ["a", "b"])
def test_calibration_is_not_overstated(views, exp):
    text = _all_text(views[exp]).lower()
    assert "well calibrated" not in text and "well-calibrated" not in text
    assert "perfectly calibrated" not in text
    assert "can't show whether a predicted 0.6 really means a 60% chance" in text


def test_out_of_fold_calibration_equals_the_source():
    at = _render("b")
    at.segmented_control(key="mp_cal_part_b").set_value("oof").run()
    ch = _chart(at, "calibration out-of-fold")
    for model in ("logistic_regression", "random_forest_tuned"):
        rows = _tables("b", f"calibration_oof_{model}")
        _close(_trace(ch, page._name(model))["x"], [r["mean_predicted"] for r in rows])
    oof = {r["model"]: r for r in _tables("b", "oof_metrics")}
    table = _frame(at, "Model", "Brier score", "ECE")
    assert table["Brier score"].tolist() == [f"{float(oof[m]['brier']):.6f}" for m in
                                             ("logistic_regression", "random_forest_tuned")]


# ------------------------------------------------------------------ generalisation

@pytest.mark.parametrize("exp", ["a", "b"])
def test_cv_vs_holdout_chart_and_table_equal_the_source(views, exp):
    at = views[exp]
    rows = [r for r in _tables(exp, "cv_vs_holdout")
            if r["model"] in ("logistic_regression", "random_forest_tuned")]
    order = ["average_precision", "roc_auc", "f1", "balanced_accuracy", "accuracy",
             "brier_score"]
    ch = _chart(at, "holdout minus cross-validation")
    for model in ("logistic_regression", "random_forest_tuned"):
        part = [r for r in rows if r["model"] == model]
        by = {r["metric"]: r for r in part}
        _close(_trace(ch, page._name(model))["x"],
               [by[k]["holdout_minus_cv"] for k in order])
    table = _frame(at, "Model", "Metric", "Holdout − CV")
    assert len(table) == len(rows) == 12
    for (_, shown), r in zip(table.iterrows(), rows):
        assert shown["Model"] == page._name(r["model"])
        assert shown["Holdout"] == f"{float(r['holdout']):.6f}"
        assert shown["CV validation mean"] == f"{float(r['cv_val_mean']):.6f}"
    worst = max(rows, key=lambda r: abs(float(r["holdout_minus_cv"])))
    assert f"within {abs(float(worst['holdout_minus_cv'])):.4f}" in _all_text(at)


@pytest.mark.parametrize("exp", ["a", "b"])
def test_train_validation_gaps_equal_the_comparison_table(views, exp):
    rows = [r for r in _csv("models/comparison/tables/cv_train_validation_gaps.csv")
            if r["experiment"] == exp.upper()]
    ch = _chart(views[exp], "training minus validation F1")
    tr = ch["data"][0]
    assert tr["y"] == [page._name(r["model"]) for r in rows]
    _close(tr["x"], [r["gap_f1"] for r in rows])
    top = max(rows, key=lambda r: float(r["gap_f1"]))
    assert f"gap is {float(top['gap_f1']):.4f}" in _all_text(views[exp])
    # The comparison table agrees with the experiment's own CV summary.
    cv = {r["model"]: r for r in _tables(exp, "cv_summary")}
    for r in rows:
        assert abs(float(r["val_f1"]) - float(cv[r["model"]]["val_f1_mean"])) <= 5e-6


@pytest.mark.parametrize("exp", ["a", "b"])
def test_leakage_checks_equal_leakage_checks_json(views, exp):
    text = _all_text(views[exp])
    lk = _json(f"models/{DIR[exp]}/leakage_checks.json")
    p = lk["label_permutation"]
    assert lk["customer_id_not_in_features"] and lk["train_holdout_ids_disjoint"]
    assert "CustomerID not among the inputs: yes" in text
    assert "share no rows or IDs: yes" in text
    assert (f"match a training row: "
            f"{fmt.count(lk['holdout_rows_with_identical_feature_row_in_training_portion'])}"
            in text)
    assert f"{lk['churn_rate_gap_train_vs_holdout']:.6f}" in text
    assert f"falls to {fmt.num(p['val_roc_auc_mean'])}" in text
    assert f"PR-AUC to {fmt.num(p['val_average_precision_mean'])}" in text
    assert f"ROC-AUC {fmt.num(p['train_roc_auc_mean'], 4)}" in text
    assert lk["holdout_id_md5"] not in _text(views[exp])


@pytest.mark.parametrize("exp", ["a", "b"])
def test_near_perfect_scores_carry_a_warning(views, exp):
    text = html.unescape(_all_text(views[exp]))
    assert page.NOT_REAL_WORLD in text
    assert "not evidence that the model could predict churn for real customers" in text
    assert "rules on the features" in text
    lr = _holdout_rows(exp)["logistic_regression"]
    assert f"holdout F1 {fmt.num(float(lr['f1']))}" in text


# ------------------------------------------------------------------ compare view numbers

def test_compare_numbers_equal_each_experiment_own_files(views):
    at = views["compare"]
    text = _all_text(at)
    for exp in ("a", "b"):
        rows = _holdout_rows(exp)
        f = rows["random_forest_tuned"]
        assert fmt.count(int(f["n"])) in text
        assert _score(f["average_precision"]) in text
        assert f"threshold {_metrics(exp)['threshold']:g}" in text
    head = _csv("models/comparison/tables/headline_cv_and_holdout.csv")
    for metric, col in (("PR-AUC", "holdout_average_precision"), ("F1", "holdout_f1")):
        ch = _chart(at, f"Holdout {metric}")
        for exp, tr in zip(("a", "b"), ch["data"]):
            part = [r for r in head if r["experiment"] == exp.upper()][:3]
            own = _holdout_rows(exp)
            _close(tr["x"], [r[col] for r in part])
            _close(tr["x"], [own[m][col.removeprefix("holdout_")] for m in perf.HOLDOUT_MODELS])
            assert tr["marker"]["color"] == theme.EXPERIMENT_COLOUR[exp]


def test_compare_checks_table_equals_each_experiment(views):
    table = _frame(views["compare"], "Check")
    for exp in ("a", "b"):
        p = _json(f"models/{DIR[exp]}/leakage_checks.json")["label_permutation"]
        col = table[paths.EXPERIMENTS[exp]["label"]].tolist()
        assert col[0] == fmt.num(p["val_roc_auc_mean"])
        assert col[1] == fmt.num(p["val_average_precision_mean"])
        assert col[2] == fmt.num(p["churn_rate"])


def test_compare_hypothesis_is_labelled_and_thresholds_named(views):
    text = _all_text(views["compare"])
    assert re.search(r'cip-badge[^>]*>H<', text)
    assert "I haven't tested this" in text
    assert "Neither threshold is based on costs" in text
    for exp in ("a", "b"):
        assert f"{_metrics(exp)['threshold']:g} in {exp.upper()}" in text


# ------------------------------------------------------------------ labels, sources, privacy

@pytest.mark.parametrize("view", ["a", "b", "compare"])
def test_every_claim_has_a_label_and_every_block_a_source(views, view):
    text = _all_text(views[view])
    claims = text.count('class="cip-claim"')
    badges = len(re.findall(r'class="cip-claim"><span class="cip-badge"', text))
    assert claims and claims == badges
    sources = re.findall(r"<code>(reports/[^<]+|docs/[^<]+)</code>", text)
    assert len(sources) >= 4
    for s in sources:
        rel = s.split(" (")[0]
        assert (ROOT / rel).exists(), rel
    if view != "compare":
        other = DIR[OTHER[view]]
        assert not [s for s in sources if other in s]     # sources are this experiment's
        assert all("Experiment " + view.upper() in s for s in sources
                   if "comparison/tables/cv_train_validation_gaps" in s)


@pytest.mark.parametrize("exp", ["a", "b"])
def test_hypotheses_are_marked_as_mine(views, exp):
    text = _all_text(views[exp])
    assert "My reading" in text
    assert re.search(r'cip-badge[^>]*>H<', text)


@pytest.mark.parametrize("view", ["a", "b", "compare"])
def test_no_identifiers_or_row_level_tables(views, view):
    at = views[view]
    for df in at.dataframe:
        cols = [str(c).lower() for c in df.value.columns]
        assert not any("customer" in c or c in ("id", "index") for c in cols)
        assert len(df.value) <= 20
    text = _text(at)
    for exp in DIR:
        for row in _tables(exp, "split_summary"):
            for key in ("max_customer_id",):      # the minimum IDs are 2 and 3
                assert not re.search(rf"(?<![\d.,]){row[key]}(?![\d]|[.,]\d)",
                                     _all_text(at)), row[key]
    # The internal-case part is in the next test (marked needs_internal_cases).
    assert text


@pytest.mark.needs_internal_cases
@pytest.mark.parametrize("view", ["a", "b", "compare"])
def test_no_internal_case_is_shown(views, view):
    text = _text(views[view])
    for exp in DIR:
        for row in _csv(f"explainability/{DIR[exp]}/tables/local_cases.csv"):
            assert not re.search(rf"\b{re.escape(row['case'])}\b", text), row["case"]


def test_page_never_reads_data_or_models():
    src = (ROOT / "app/views/model_performance.py").read_text(encoding="utf-8")
    src += (ROOT / "app/core/performance.py").read_text(encoding="utf-8")
    assert "read_csv" not in src and "joblib" not in src and "pickle" not in src
    assert "split_summary" not in src and "holdout_id_md5" not in src
    assert "predict_proba" not in src and ".predict(" not in src


# ------------------------------------------------------------------ broken files

def test_missing_file_hides_only_its_block(tmp_path, monkeypatch):
    root = copy_into(tmp_path, *INPUTS)
    (root / "reports/models/experiment_a/tables/calibration_holdout_logistic_regression.csv"
     ).unlink()
    monkeypatch.setenv("CIP_ROOT", str(root))
    at = _render("a")
    assert not at.exception and not at.error
    warnings = "\n".join(w.value for w in at.warning)
    assert "calibration_holdout_logistic_regression.csv" in warnings
    assert len(at.warning) == 1
    assert "Confusion matrices" in [h.value for h in at.subheader]
    assert not any("calibration on the holdout" in _title(c).lower() for c in _charts(at))
    assert not _render("b").warning                    # the other experiment is unaffected


def test_inconsistent_confusion_matrix_hides_the_blocks(tmp_path, monkeypatch):
    root = copy_into(tmp_path, *INPUTS)
    f = root / "reports/models/experiment_b/tables/holdout_metrics.csv"
    rows = f.read_text(encoding="utf-8").splitlines()
    head = rows[0].split(",")
    i = head.index("fp")
    for k, line in enumerate(rows):
        cells = line.split(",")
        if cells[0] == "random_forest_tuned":
            cells[i] = str(int(cells[i]) + 1)
            rows[k] = ",".join(cells)
    f.write_text("\n".join(rows) + "\n", encoding="utf-8")
    monkeypatch.setenv("CIP_ROOT", str(root))
    at = _render("b")
    assert not at.exception
    warnings = "\n".join(w.value for w in at.warning)
    assert "adds up to" in warnings or "disagree" in warnings
    assert "Confusion matrices" not in [h.value for h in at.subheader]
    assert "How the threshold was chosen" in [h.value for h in at.subheader]
    assert not _render("a").warning


def test_threshold_that_breaks_the_rule_is_refused(tmp_path, monkeypatch):
    root = copy_into(tmp_path, *INPUTS)
    f = root / "reports/models/experiment_a/tables/threshold_curve_oof.csv"
    rows = list(csv.DictReader(f.open(encoding="utf-8")))
    for r in rows:
        if r["threshold"].startswith("0.300"):
            r["f1"] = "1.000000"
    with f.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    monkeypatch.setenv("CIP_ROOT", str(root))
    at = _render("a")
    assert not at.exception
    assert "highest out-of-fold F1" in "\n".join(w.value for w in at.warning)
    assert "How the threshold was chosen" not in [h.value for h in at.subheader]


def test_rendering_every_view_changes_no_protected_file():
    before = fingerprint()
    for v in ("a", "b", "compare"):
        _render(v)
    test_controls_change_the_charts_without_errors()
    assert fingerprint() == before


# ------------------------------------------------------------------ performance unit tests

def _row(**kw):
    base = dict(model="m", n=10, tn=4, fp=1, fn=1, tp=4, accuracy=0.8, recall=0.8,
                precision=0.8, specificity=0.8)
    base.update(kw)
    return pd.Series(base)


def test_check_confusion_accepts_a_consistent_row():
    perf._check_confusion(_row(), "x.csv")


@pytest.mark.parametrize("change", [dict(n=11), dict(accuracy=0.7), dict(recall=0.9),
                                    dict(precision=0.5), dict(specificity=0.6)])
def test_check_confusion_refuses_an_inconsistent_row(change):
    with pytest.raises(facts.FactError):
        perf._check_confusion(_row(**change), "x.csv")


@pytest.mark.parametrize("exp", ["a", "b"])
def test_tables_keep_models_in_order_and_name_sources(exp):
    assert list(perf.cv_summary(exp).data["model"]) == list(perf.CV_MODELS)
    h = perf.holdout(exp)
    assert list(h.data["model"])[:3] == list(perf.HOLDOUT_MODELS)
    assert h.data["at_threshold"].sum() == 1
    for t in (perf.cv_summary(exp), h, perf.oof(exp), perf.cv_vs_holdout(exp),
              perf.train_val_gaps(exp)):
        assert t.sources and all(DIR[exp] in s or "comparison" in s for s in t.sources)
        cols = [c.lower() for c in t.data.columns]
        assert not any("customer" in c for c in cols)


@pytest.mark.parametrize("exp", ["a", "b"])
def test_setup_agrees_with_the_saved_records(exp):
    s = perf.setup(exp)
    cs = _json("models/comparison/comparison_summary.json")
    assert s["final_model"] == _metrics(exp)["final_model"]
    assert s["threshold"] == _metrics(exp)["threshold"]
    assert s["training_portion"] + s["holdout"] == facts.rows(exp).value
    assert "CustomerID" not in s["features"]
    assert json.dumps(cs).count(str(s["threshold"])) >= 1


def test_checks_never_return_the_id_hash():
    for exp in ("a", "b"):
        c = perf.checks(exp)
        assert "holdout_id_md5" not in json.dumps(c, default=str)


@pytest.mark.parametrize("exp", ["a", "b"])
def test_model_names_are_readable(views, exp):
    """Every model shows its display name: no codes, and XGBoost keeps its capitals."""
    ch = _chart(views[exp], "cross-validation PR-AUC")
    names = ch["data"][0]["y"]
    assert names == [page._name(m) for m in perf.CV_MODELS]
    assert not [n for n in names if "_" in n]
    assert "XGBoost" in names and "HistGradientBoosting" in names
    assert "Tuned logistic regression" in names


@pytest.mark.parametrize("share,shown", [(49999 / 50000, ">99.99%"), (1 / 50000, "<0.01%"),
                                         (1.0, "100.00%"), (0.0, "0.00%"),
                                         (3 / 38167, "0.01%")])
def test_confusion_shares_never_round_to_a_false_extreme(share, shown):
    from app.ui import charts
    assert charts._share(share) == shown


@pytest.mark.parametrize("x,shown", [(1.0, "1.0000"), (0.99998, "0.999980"),
                                     (0.9999, "0.9999"), (0.904021, "0.904")])
def test_scores_below_one_never_show_as_one(x, shown):
    assert page._score(x) == shown


def test_same_settings_claim_follows_the_saved_settings(views):
    a = _json("models/experiment_a/selection.json")["tuned_params"]
    b = _json("models/experiment_b/selection.json")["tuned_params"]
    text = _all_text(views["compare"])
    assert ("with the same settings" in text) == (a == b)
