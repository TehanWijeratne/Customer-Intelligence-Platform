"""Step 6.8: the Prediction Laboratory page.

The page sends the same hypothetical values to both verified models, each on its own,
and shows the two results separately. These tests check the form (ten fields, ranges,
example values that are not records), the results (equal to a direct prediction through
`core/predict.py`, each at its own threshold), the threshold boundaries, the model
checks (a failed model is turned off and never replaced), that nothing is combined or
persisted, and that nothing is written.
"""

import csv
import html
import json
import re

import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app.core import inputs, models, paths, predict
from app.views import prediction_lab as page
from app_helpers import (ROOT, copy_into, fingerprint, internal_cases_file, needs_outputs,
                         verify_files)
from churn.model_training import churn_proba
from churn.preprocessing import FEATURES
from test_app_overview_methodology import BANNED, _all_text
from test_app_pages import TIMEOUT, _page_script

pytestmark = needs_outputs

DIR = {"a": "experiment_a", "b": "experiment_b"}
THRESHOLD = {"a": 0.18, "b": 0.47}
NUMERIC = ("Age", "Tenure", "Usage Frequency", "Support Calls", "Payment Delay",
           "Total Spend", "Last Interaction")
CATEGORICAL = ("Gender", "Subscription Type", "Contract Length")
CHANGED = {"Support Calls": "2", "Contract Length": "Annual", "Payment Delay": "10",
           "Total Spend": "812.45"}            # numbers are typed into text boxes


def _specs():
    return page.form_specs({e: inputs.schema(e) for e in DIR})


def _example_widgets() -> dict:
    """What the form boxes hold at the start: the examples, numbers as text."""
    specs = _specs()
    return {f: page.widget_value(specs[f], v) for f, v in page.example_values(specs).items()}


# ------------------------------------------------------------------ helpers

@pytest.fixture(autouse=True)
def fresh_model_cache():
    """The page caches model checks per process; each test starts and ends clean."""
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


@pytest.fixture(scope="module")
def verified():
    return {exp: models.load_verified(exp) for exp in DIR}


def _app() -> AppTest:
    return AppTest.from_function(_page_script, args=(str(ROOT), "prediction_lab"),
                                 default_timeout=TIMEOUT)


def _number(at, feature):
    """The text box for a numeric feature (numbers are typed as text, step 6.8)."""
    found = [n for n in at.text_input if n.label.startswith(feature + " (")]
    assert len(found) == 1, feature
    return found[0]


def _radio(at, feature):
    found = [r for r in at.radio if r.label == feature]
    assert len(found) == 1, feature
    return found[0]


def _set(at, values: dict) -> None:
    for f, v in values.items():
        (_radio(at, f) if f in CATEGORICAL else _number(at, f)).set_value(v)


def _submit(at) -> AppTest:
    return [b for b in at.button if b.label == "Generate predictions"][0].click().run()


def _reset(at) -> AppTest:
    return [b for b in at.button if b.label == "Reset to example values"][0].click().run()


def _form_values(at) -> dict:
    """Exactly what the boxes hold (Total Spend as typed text)."""
    return {**{f: _number(at, f).value for f in NUMERIC},
            **{f: _radio(at, f).value for f in CATEGORICAL}}


def _model_values(at) -> dict:
    """The values the page sends to the models for what the boxes hold."""
    values, problems = page.collect(_specs(), _form_values(at))
    assert not problems, problems
    return values


def _stats(at) -> list[tuple[str, str]]:
    out = []
    for m in at.markdown:
        g = re.search(r'cip-stat-label">([^<]+)</div><div class="cip-stat-value cip-num">'
                      r'([^<]+)</div>', m.value)
        if g:
            out.append((html.unescape(g.group(1)), g.group(2)))
    return out


def _charts(at) -> list[dict]:
    return [json.loads(c.proto.spec) for c in at.get("plotly_chart")]


def _text(at) -> str:
    parts = [html.unescape(_all_text(at))] + [e.value for e in at.error]
    parts += [s.value for s in at.success] + [df.value.to_string() for df in at.dataframe]
    return "\n".join(parts)


def _shown_probability(text: str) -> float:
    return float(text)


@pytest.fixture(scope="module")
def submitted():
    st.cache_resource.clear()
    at = _app().run()
    _submit(at)
    return at


# ------------------------------------------------------------------ form

def test_page_renders_cleanly_with_the_notice():
    at = _app().run()
    assert not at.exception and not at.warning
    assert [t.value for t in at.title] == [page.TITLE]
    assert predict.NOTICE in _all_text(at)
    assert not [e.value for e in at.error]


def test_form_has_the_ten_features_with_their_ranges():
    at = _app().run()
    assert not at.number_input                      # no box that changes what is typed
    assert sorted(t.label.split(" (")[0] for t in at.text_input) == sorted(NUMERIC)
    assert [r.label for r in at.radio] == list(CATEGORICAL)
    assert set(NUMERIC) | set(CATEGORICAL) == set(FEATURES)
    for exp in DIR:
        with open(ROOT / f"reports/audit/{'train' if exp == 'a' else 'test'}"
                  "_numeric_summary.csv", encoding="utf-8") as fh:
            rows = {r["column"]: r for r in csv.DictReader(fh)}
        for f in NUMERIC:
            label = _number(at, f).label
            lo, hi = float(rows[f]["min"]), float(rows[f]["max"])
            want = (f"{lo:,.2f}–{hi:,.2f}" if f == "Total Spend"
                    else f"{int(lo)}–{int(hi)}")
            assert label == f"{f} ({want})", label
    for f in CATEGORICAL:
        assert tuple(_radio(at, f).options) == inputs.schema("a")[f].levels
    assert "CustomerID" not in _all_text(at)
    assert not any("customer" in n.label.lower()
                   for n in list(at.number_input) + list(at.text_input))


def test_example_values_are_the_middle_of_each_range_and_labelled():
    at = _app().run()
    specs = page.form_specs({e: inputs.schema(e) for e in DIR})
    want = page.example_values(specs)
    assert _form_values(at) == _example_widgets()
    assert _number(at, "Total Spend").value == "550.00"
    assert _model_values(at) == want
    assert want["Age"] == (18 + 65) // 2 and want["Total Spend"] == 550.0
    assert want["Subscription Type"] == "Standard"
    assert "The starting values are examples" in _all_text(at)
    assert "not a real customer" in _all_text(at)


@pytest.mark.needs_internal_cases
def test_example_values_are_not_a_saved_case_or_holdout_row():
    specs = page.form_specs({e: inputs.schema(e) for e in DIR})
    ex = page.example_values(specs)
    for exp in DIR:
        with open(ROOT / f"reports/explainability/{DIR[exp]}/tables/local_cases.csv",
                  encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                same = sum(str(ex[f]) == row[f] or (row[f].replace(".", "", 1).isdigit()
                           and float(row[f]) == float(ex[f])) if f in NUMERIC
                           else ex[f] == row[f] for f in FEATURES)
                assert same < len(FEATURES), row["case"]
    src = (ROOT / "app/views/prediction_lab.py").read_text(encoding="utf-8")
    code = src.split('"""', 2)[2]
    for banned in ("local_cases", "reference_cases", "case_frame", "_sample", "holdout"):
        assert banned not in code, banned


def test_form_specs_use_only_values_both_models_accept():
    a, b = inputs.schema("a"), inputs.schema("b")
    narrower = inputs.Schema("b", {**b.features, "Age": inputs.FeatureSpec(
        "Age", "int", 20.0, 60.0, source="x"), "Gender": inputs.FeatureSpec(
        "Gender", "category", levels=("Male",), source="x")}, b.sources)
    specs = page.form_specs({"a": a, "b": narrower})
    assert (specs["Age"].minimum, specs["Age"].maximum) == (20.0, 60.0)
    assert specs["Gender"].levels == ("Male",)
    apart = inputs.Schema("b", {**b.features, "Age": inputs.FeatureSpec(
        "Age", "int", 70.0, 80.0, source="x")}, b.sources)
    with pytest.raises(inputs.SchemaUnavailable):
        page.form_specs({"a": a, "b": apart})


def test_no_results_before_submitting():
    at = _app().run()
    assert not _stats(at) and not _charts(at)
    assert any("Results appear here" in i.value for i in at.info)


# ------------------------------------------------------------------ results

def _check_results(at, values, verified):
    stats = _stats(at)
    assert len(stats) == 6
    for i, exp in enumerate(DIR):
        p = predict.predict(verified[exp], values, exp)
        prob, thr, cls = stats[3 * i: 3 * i + 3]      # output, threshold, class: in order
        assert prob[0] == "Churn probability (model output)"
        assert prob[1] == page._prob(p.probability, p.threshold)
        assert thr == ("Threshold", f"{THRESHOLD[exp]:g}")
        assert cls == ("Predicted class", page.CLASS_TEXT[p.predicted_class])
        assert abs(_shown_probability(prob[1]) - p.probability) < 5e-4
        ch = _charts(at)[i]
        assert ch["data"][1]["x"] == [p.probability]
        assert ch["layout"]["shapes"][0]["x0"] == p.threshold == THRESHOLD[exp]
        assert ch["layout"]["xaxis"]["range"] == [0, 1]
        assert page.explanation(p).replace("**", "") in _text(at).replace("**", "")


def test_default_submission_equals_direct_predictions(submitted, verified):
    assert not submitted.exception
    _check_results(submitted, _model_values(submitted), verified)
    text = _text(submitted)
    for exp in DIR:
        assert f"threshold of {THRESHOLD[exp]:g}" in text
    assert "Why the two results can differ" in text


def test_thresholds_are_the_phase3_values():
    for exp in DIR:
        m = json.loads((ROOT / f"reports/models/{DIR[exp]}/metrics.json").read_text(
            encoding="utf-8"))
        assert float(m["threshold"]) == THRESHOLD[exp]


def test_changing_inputs_and_submitting_again_updates_both(verified):
    at = _app().run()
    _submit(at)
    first = _stats(at)
    _set(at, CHANGED)
    _submit(at)
    assert _stats(at) != first                          # A moves from churn to no churn
    assert all(_form_values(at)[f] == v for f, v in CHANGED.items())
    _check_results(at, _model_values(at), verified)
    shown = dict(zip(at.dataframe[0].value["Input"], at.dataframe[0].value["Value"]))
    assert shown["Total Spend"] == "812.45" and shown["Contract Length"] == "Annual"


def test_reset_restores_examples_and_clears_results():
    at = _app().run()
    _set(at, CHANGED)
    _submit(at)
    assert _stats(at)
    _reset(at)
    assert _form_values(at) == _example_widgets()
    assert not _stats(at)
    assert any("Results appear here" in i.value for i in at.info)


@pytest.mark.parametrize("feature,value,message", [
    ("Age", "99", "Age = 99 is outside 18–65"),
    ("Age", "17", "Age = 17 is outside 18–65"),
    ("Age", "41.5", "Age must be a whole number; 41.5 has decimals"),
    ("Age", "forty", "Age must be a plain number"),
    ("Support Calls", "11", "Support Calls = 11 is outside 0–10"),
    ("Tenure", "0", "Tenure = 0 is outside 1–60"),
    ("Last Interaction", "", "Last Interaction has no value"),
    ("Total Spend", "1000.01", "Total Spend = 1000.01 is outside 100–1000"),
    ("Total Spend", "99.99", "Total Spend = 99.99 is outside 100–1000"),
    ("Total Spend", "500.005", "Total Spend can have at most 2 decimal places"),
    ("Total Spend", "500.0000000000000001", "more digits than can be used without rounding"),
    ("Total Spend", "1,000", "Total Spend must be a plain number"),
    ("Total Spend", "abc", "Total Spend must be a plain number"),
    ("Total Spend", "", "Total Spend has no value"),
])
def test_invalid_values_are_explained_and_never_predicted(feature, value, message):
    at = _app().run()
    _set(at, {feature: value})
    _submit(at)
    assert not at.exception
    errors = "\n".join(e.value for e in at.error)
    assert message in errors, errors
    if "outside" in message:                        # each model checks its own file's range
        assert "Model A learned from" in errors and "Model B learned from" in errors
    else:                                           # same rule for both: shown once
        assert errors.count(message) == 1
    assert not _stats(at) and not _charts(at)
    assert _number(at, feature).value == value      # the box still shows what was typed


def test_total_spend_text_is_kept_exactly_as_typed():
    """The fix for the hidden third decimal: the box shows the text itself."""
    at = _app().run()
    _set(at, {"Total Spend": "500.005"})
    _submit(at)
    assert _number(at, "Total Spend").value == "500.005"
    assert "500.005 has more" in "\n".join(e.value for e in at.error)
    _set(at, {"Total Spend": "500.10"})
    _submit(at)
    assert _number(at, "Total Spend").value == "500.10"
    assert _model_values(at)["Total Spend"] == 500.1 and len(_stats(at)) == 6


def test_number_text_parser_never_rounds():
    s = _specs()["Total Spend"]
    exact = {"550.00": 550.0, " 812.45 ": 812.45, "500.005": 500.005, "1000": 1000.0,
             "-5": -5.0, ".5": 0.5}
    for text, want in exact.items():
        assert page.parse_number_text(s, text) == (want, None), text
    assert page.parse_number_text(s, "") == (None, None)         # the validator says missing
    assert page.parse_number_text(s, 550.0) == (550.0, None)     # not text: left to validate
    for text in ("1,000", "$500", "abc", "1e3", "12.3.4", "5 00", "inf", "nan", "0x10"):
        value, problem = page.parse_number_text(s, text)
        assert value is None and "must be a plain number" in problem, text
    for text in ("500.0000000000000001", "100.00000000000000000001"):
        value, problem = page.parse_number_text(s, text)
        assert value is None and "without rounding" in problem, text
    _, problem = page.parse_number_text(s, "$5*_x_")
    assert "\\$5\\*\\_x\\_" in problem                     # echoed literally, not as markdown


def test_a_form_text_problem_blocks_both_models_without_running_them(monkeypatch):
    calls = []
    monkeypatch.setattr(predict, "predict", lambda *a, **k: calls.append(a))
    raw = {**_example_widgets(), "Total Spend": "abc"}
    out = page.submit(_specs(), raw)
    assert not calls
    assert {exp: r[0] for exp, r in out["results"].items()} == {"a": "input", "b": "input"}


def test_invalid_values_after_a_valid_run_replace_the_old_results():
    at = _app().run()
    _submit(at)
    assert _stats(at)
    _set(at, {"Age": "99"})
    _submit(at)
    assert not _stats(at) and at.error


def test_missing_and_wrong_values_are_refused_by_both_models(verified):
    good = page.example_values(page.form_specs({e: inputs.schema(e) for e in DIR}))
    for bad in ({**good, "Age": None}, {**good, "Tenure": float("nan")},
                {**good, "Gender": "Other"}, {**good, "Usage Frequency": 2.5},
                {k: v for k, v in good.items() if k != "Last Interaction"},
                {**good, "CustomerID": 1}, {**good, "Total Spend": "500"}):
        out = page.run(bad)
        assert set(out) == set(DIR)
        assert all(r[0] == "input" and r[1] for r in out.values()), bad


@pytest.mark.parametrize("exp", ["a", "b"])
def test_boundary_around_each_threshold(exp):
    t = THRESHOLD[exp]
    for p, cls in ((t, 1), (np.nextafter(t, 0), 0), (np.nextafter(t, 1), 1),
                   (t - 1e-7, 0), (t + 1e-7, 1), (0.0, 0), (1.0, 1)):
        pred = predict.Prediction(exp, float(p), t, predict.apply_threshold(p, t),
                                  predict.apply_threshold(p, 0.5), "x", "x", "x")
        assert pred.predicted_class == cls
        text = page._prob(pred.probability, t)
        assert (float(text) >= t) == bool(cls), (p, text)    # shown value on the right side
        side = "at or above" if cls else "below"
        assert f"is {side} Model {exp.upper()}'s threshold of {t:g}" in page.explanation(pred)


def test_shown_probability_never_rounds_to_0_or_1_when_it_is_not():
    assert page._prob(0.00001, 0.18) != "0.000"
    assert page._prob(0.99999, 0.47) != "1.000"
    assert page._prob(1.0, 0.47) == "1.000" and page._prob(0.0, 0.18) == "0.000"


# ------------------------------------------------------------------ independence

def test_each_model_scores_only_its_own_experiment(monkeypatch):
    calls = []
    real = predict.predict

    def spy(model, values, exp, schema=None):
        calls.append((model.exp, exp, dict(values)))
        values["Age"] = -1                      # a mutation must not reach the other model
        return real(model, {**values, "Age": 40}, exp, schema)
    monkeypatch.setattr(predict, "predict", spy)
    good = page.example_values(page.form_specs({e: inputs.schema(e) for e in DIR}))
    out = page.run(good)
    assert [(c[0], c[1]) for c in calls] == [("a", "a"), ("b", "b")]
    assert calls[1][2]["Age"] == good["Age"]
    assert good["Age"] != -1
    assert {k: r[1].exp for k, r in out.items()} == {"a": "a", "b": "b"}


def test_no_combined_prediction_or_ranking(submitted):
    text = _text(submitted).lower()
    for bad in ("average", "combined probability", "consensus", "overall prediction",
                "more accurate", "more reliable model", "better model", "recommend",
                "ensemble", "mean of"):
        assert bad not in text, bad
    assert "neither result is more correct" in text or "doesn't make the result" in text
    assert len(_stats(submitted)) == 6 and len(_charts(submitted)) == 2
    for exp, ch in zip(DIR, _charts(submitted)):
        assert len(ch["data"][1]["x"]) == 1                # one model per chart
        assert ch["data"][1]["marker"]["color"] == page.charts.theme.EXPERIMENT_COLOUR[exp]
    code = (ROOT / "app/views/prediction_lab.py").read_text(encoding="utf-8")
    assert not re.search(r"probability\s*\+", code) and "np.mean" not in code


def test_page_explains_why_results_differ_and_gives_no_feature_explanation(submitted):
    text = _text(submitted)
    assert "Model A learned from the training file and Model B from the testing file" in text
    assert "out-of-fold predictions" in text and "not set from the costs" in text
    assert "doesn't calculate explanations for new values" in text
    assert f"See {page.nav.TITLES[paths.EXPLAIN]}" in text or \
        any(p.proto.label == f"See {page.nav.TITLES[paths.EXPLAIN]}"
            for p in submitted.get("page_link"))
    assert predict.PROBABILITY_NOTE in text
    code = (ROOT / "app/views/prediction_lab.py").read_text(encoding="utf-8").split('"""', 2)[2]
    for banned in ("shap", "TreeExplainer", "explain.", "waterfall", "importance"):
        assert banned not in code.lower(), banned


def test_no_banned_wording(submitted):
    text = _text(submitted).lower()
    assert not [p for p in BANNED if p in text]
    assert "caused" not in text and "because of" not in text


# ------------------------------------------------------------------ model integrity

def test_both_models_pass_their_checks_and_are_shown(submitted):
    success = " ".join(s.value for s in submitted.success)
    internal = all((ROOT / internal_cases_file(e)).is_file() for e in DIR)
    for key in "AB":
        if internal:
            assert f"Model {key} passed all 11 checks" in success
        else:                                       # a public copy: internal cases absent
            assert f"Model {key} passed 10 of 11 checks" in success
            assert "internal-case check was not run" in success
    assert not submitted.error and not submitted.warning     # no "turned off" banner


def test_internal_check_not_run_is_said_not_hidden(tmp_path, monkeypatch):
    """Without the internal cases (as in a fresh clone) both models still work, and the
    page says the optional check was not run instead of counting it as passed."""
    root = copy_into(tmp_path / "root", *verify_files("a", internal=False),
                     *verify_files("b", internal=False))
    monkeypatch.setenv("CIP_ROOT", str(root))
    at = _app().run()
    _submit(at)
    assert not at.exception and not at.error and not at.warning
    success = " ".join(s.value for s in at.success)
    for key in "AB":
        assert f"Model {key} passed 10 of 11 checks" in success
    assert success.count("internal-case check was not run") == 2
    assert "Not run" in " ".join(df.value.to_string() for df in at.dataframe)
    assert len(_stats(at)) == 6                     # both models gave a result


def test_page_uses_the_verified_pipeline_with_spend_precision(verified):
    good = page.example_values(page.form_specs({e: inputs.schema(e) for e in DIR}))
    for exp in DIR:
        steps = str(verified[exp].pipeline)
        assert "SpendPrecision" in steps
        frame = inputs.validate(good, exp)
        assert list(frame.columns) == FEATURES
        direct = float(churn_proba(verified[exp].pipeline, frame)[0])
        assert page.run(good)[exp][1].probability == direct


def _broken_root(tmp_path, monkeypatch, broken: str, how: str):
    root = copy_into(tmp_path / "root", *verify_files("a"), *verify_files("b"))
    f = root / f"models/{DIR[broken]}/random_forest_tuned.joblib"
    if how == "missing":
        f.unlink()
    else:
        with open(f, "ab") as fh:
            fh.write(b"corrupted")
    monkeypatch.setenv("CIP_ROOT", str(root))
    return root


@pytest.mark.parametrize("broken,how,check", [("b", "corrupted", "file"),
                                              ("a", "missing", "file")])
def test_a_broken_model_is_turned_off_and_never_replaced(tmp_path, monkeypatch, broken,
                                                         how, check):
    _broken_root(tmp_path, monkeypatch, broken, how)
    at = _app().run()
    _submit(at)
    assert not at.exception
    errors = "\n".join(e.value for e in at.error)
    key = broken.upper()
    assert f"Model {key} is turned off: the {check} check failed" in errors
    assert "No other model is used in its place" in errors
    warnings = "\n".join(w.value for w in at.warning)          # banner at the top
    assert f"**Model {key} is turned off:** the {check} check failed" in warnings
    assert "Only the other model can be used" in warnings
    if how == "missing":
        assert "part of the repository" in warnings and "run_experiment" not in warnings
    (button,) = [b for b in at.button if b.label == "Generate predictions"]
    assert not button.disabled
    assert "Why the two results can differ" not in _text(at)   # only one result
    stats = _stats(at)
    assert len(stats) == 3                         # only the working model's card
    assert len(_charts(at)) == 1
    ok = "a" if broken == "b" else "b"
    p = predict.predict(models.load_verified(ok), _model_values(at), ok)
    assert stats == [("Churn probability (model output)",
                      page._prob(p.probability, p.threshold)),
                     ("Threshold", f"{THRESHOLD[ok]:g}"),
                     ("Predicted class", page.CLASS_TEXT[p.predicted_class])]
    assert f"threshold of {THRESHOLD[ok]:g}" in _text(at)


def test_changed_bytes_fail_the_fingerprint_before_loading(tmp_path, monkeypatch):
    root = copy_into(tmp_path / "root", *verify_files("a"), *verify_files("b"))
    f = root / "models/experiment_b/random_forest_tuned.joblib"
    data = bytearray(f.read_bytes())
    data[-10] ^= 0xFF                              # same size, different bytes
    f.write_bytes(bytes(data))
    monkeypatch.setenv("CIP_ROOT", str(root))
    loads = []
    real_load = models.joblib.load

    def counting_load(*a, **k):
        loads.append(1)
        return real_load(*a, **k)
    monkeypatch.setattr(models.joblib, "load", counting_load)
    out = page.run(page.example_values(page.form_specs({e: inputs.schema(e) for e in DIR})))
    assert out["b"][0] == "model" and "fingerprint" in out["b"][1]
    assert "No other model is used in its place" in out["b"][1]
    assert out["a"][0] == "ok" and out["a"][1].exp == "a"
    assert len(loads) == 1                          # only A was unpickled; B never was


def test_wrong_scikit_learn_version_turns_both_models_off(monkeypatch):
    monkeypatch.setattr(models.sklearn, "__version__", "1.8.0")
    at = _app().run()
    assert not at.exception
    errors = "\n".join(e.value for e in at.error)
    for key in "AB":
        assert f"**Model {key} is turned off:** the versions check failed" in errors
        assert f"Model {key} is turned off: the versions check failed" in errors  # panel
    assert "No prediction can be made until a model passes its checks" in _text(at)
    (button,) = [b for b in at.button if b.label == "Generate predictions"]
    assert button.disabled                          # nothing can be submitted
    (panel,) = [e for e in at.expander if e.label == "Model checks run before any prediction"]
    assert panel.proto.expanded                     # the checks panel opens by itself
    assert not _stats(at) and not _charts(at)
    assert "Why the two results can differ" not in _text(at)


def test_missing_input_summaries_show_a_panel_not_a_form(tmp_path, monkeypatch):
    root = copy_into(tmp_path / "root", *verify_files("a"), *verify_files("b"))
    (root / "reports/audit/test_numeric_summary.csv").unlink()
    monkeypatch.setenv("CIP_ROOT", str(root))
    at = _app().run()
    assert not at.exception
    assert any("test_numeric_summary.csv" in w.value for w in at.warning)
    assert not at.number_input and not at.text_input


# ------------------------------------------------------------------ statelessness

def test_results_live_only_in_the_session():
    at = _app().run()
    _submit(at)
    assert page.RESULTS in at.session_state
    other = _app().run()                            # a new visitor's session
    assert page.RESULTS not in other.session_state and not _stats(other)


def test_page_code_never_writes_or_logs():
    code = (ROOT / "app/views/prediction_lab.py").read_text(encoding="utf-8").split('"""', 2)[2]
    for banned in ("open(", ".write", "to_csv", "json.dump", "pickle", "joblib", "logging",
                   "print(", "requests", "urllib", "sqlite", "st.cache_data", "experimental_",
                   "query_params", "fit("):
        assert banned not in code, banned
    assert code.count("@st.cache_resource") == 1      # model checks only, never inputs


def test_a_full_interaction_writes_nothing():
    watched = ("app", "reports", "models", "data", "docs", "src", "scripts")

    def listing():
        return {p.relative_to(ROOT).as_posix() for d in watched
                for p in (ROOT / d).rglob("*")
                if p.is_file() and "__pycache__" not in p.parts}
    before, files = fingerprint(), listing()
    at = _app().run()
    _submit(at)
    _set(at, CHANGED)
    _submit(at)
    _set(at, {"Age": "99"})
    _submit(at)
    _reset(at)
    assert fingerprint() == before
    assert listing() == files
