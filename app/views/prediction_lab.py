"""Prediction Laboratory (step 6.8).

A visitor enters ten hypothetical values and gets one output from each of the two
verified final models (tuned random forests, Phase 3, included in the repository). Each
model is checked first by `core/models.py` (manifest, scikit-learn version, size, SHA-256
before unpickling, the custom `SpendPrecision` step, pipeline, threshold, and a re-score of
its hypothetical reference inputs; the internal cases are re-scored too where that file
exists). A model that fails any check is turned off, the page says so at the top, and
nothing takes its place.

The same values go to both models, but each prediction is made on its own by
`core/predict.py`: each model validates the values against its own file's input rules
and applies its own threshold. The two results are shown in separate cards. They are
never averaged, combined or ranked, and the page doesn't say which one is right.

What the page does not do:
- no SHAP or other per-input explanation (the app has no verified on-demand explainer),
  so nothing here says which feature produced an output;
- no saved holdout rows, reference cases or waterfalls as presets: the example values
  are the middle of each allowed range;
- nothing is written anywhere. Values and results live only in this browser session's
  memory and are gone when the session ends or "Reset" is pressed.
"""

from __future__ import annotations

import re
from decimal import Decimal

import pandas as pd
import streamlit as st

from app.core import inputs, models, paths, predict
from app.ui import charts, nav
from app.ui import components as ui

TITLE = "Prediction Laboratory"
NOTICE = predict.NOTICE

PURPOSE = ("Enter values for a hypothetical customer and see what each saved model "
           "outputs. It shows how the two models behave, nothing more.")

STATUS = {True: "Passed", False: "Failed", None: "Not run"}
RESULTS = "lab_results"
CLASS_TEXT = {1: "Churn", 0: "No churn"}


def _key(feature: str) -> str:
    return "lab_" + feature.lower().replace(" ", "_")


# =========================================================================== models

@st.cache_resource(show_spinner="Checking the saved model…")
def _status(exp: str) -> models.ModelStatus:
    """Checked once per server process. The manifest is never written here."""
    return models.verify(exp)


def _model_banner() -> int:
    """Say at the top of the page when a model is turned off. Returns how many models
    passed their checks."""
    off = {exp: _status(exp) for exp in paths.EXPERIMENTS if not _status(exp).ok}
    for exp, status in off.items():
        bad = status.failure
        key = paths.EXPERIMENTS[exp]["key"]
        reason = (f"the {bad.name} check failed. {bad.detail}" if bad
                  else "it did not pass its checks.")
        text = f"**Model {key} is turned off:** {reason}"
        if len(off) == len(paths.EXPERIMENTS):
            st.error(text, icon=":material/block:")
        else:
            st.warning(text + " Only the other model can be used.", icon=":material/block:")
    if len(off) == len(paths.EXPERIMENTS):
        st.markdown("No prediction can be made until a model passes its checks. Details "
                    "are under **Model checks run before any prediction** below.")
    return len(paths.EXPERIMENTS) - len(off)


def _checks_panel() -> None:
    any_off = not all(_status(exp).ok for exp in paths.EXPERIMENTS)
    with st.expander("Model checks run before any prediction", expanded=any_off):
        st.caption("Each model is checked before use: manifest, scikit-learn version, file "
                   "size, SHA-256 fingerprint (before the file is loaded), custom "
                   "preprocessing step, loading, pipeline settings, threshold, and a "
                   "re-score of its hypothetical reference inputs. The reference inputs are "
                   "made-up values, not customer records; matching them shows the model "
                   "behaves exactly like the original, not that it is accurate. The last "
                   "check re-scores internal reference cases where that file exists. It is "
                   "kept out of the public repository, so elsewhere it shows as not run, "
                   "and the cases are never shown.")
        tabs = st.tabs([f"Model {paths.EXPERIMENTS[x]['key']} "
                        f"({paths.EXPERIMENTS[x]['source']})" for x in paths.EXPERIMENTS])
        for tab, exp in zip(tabs, paths.EXPERIMENTS):
            with tab:
                status = _status(exp)
                key = paths.EXPERIMENTS[exp]["key"]
                if status.ok:
                    n, done = len(status.checks), sum(c.ok is True for c in status.checks)
                    if done == n:
                        st.success(f"Model {key} passed all {n} checks and can be used "
                                   "for predictions.", icon=":material/verified:")
                    else:
                        st.success(f"Model {key} passed {done} of {n} checks and can be "
                                   "used for predictions. The optional internal-case check "
                                   "was not run: that file is not in this copy.",
                                   icon=":material/verified:")
                else:
                    bad = status.failure
                    st.error(f"Model {key} is turned off: the {bad.name} check failed. "
                             f"{bad.detail}", icon=":material/block:")
                st.dataframe(pd.DataFrame({
                    "Check": [c.name for c in status.checks],
                    "Result": [STATUS[c.ok] for c in status.checks],
                    "Detail": [c.detail + "".join(f" Note: {w}" for w in c.warnings)
                               for c in status.checks],
                }), hide_index=True, width="stretch")


# =========================================================================== inputs

def form_specs(schemas: dict[str, inputs.Schema]) -> dict[str, inputs.FeatureSpec]:
    """What the form accepts: values every model's own rules accept.

    Both files currently have the same ranges and levels. If they ever differ, the form
    offers only the overlap, so no entered value is outside either model's range.
    """
    out = {}
    for f in inputs.FEATURES:
        specs = [s[f] for s in schemas.values()]
        first = specs[0]
        if first.kind == "category":
            levels = tuple(v for v in first.levels if all(v in s.levels for s in specs))
            if not levels:
                raise inputs.SchemaUnavailable(f"The two files share no level of {f}.")
            out[f] = inputs.FeatureSpec(f, "category", levels=levels, source=first.source)
        else:
            lo = max(s.minimum for s in specs)
            hi = min(s.maximum for s in specs)
            if lo > hi:
                raise inputs.SchemaUnavailable(f"The two files' ranges of {f} don't overlap.")
            out[f] = inputs.FeatureSpec(f, first.kind, lo, hi, first.decimals,
                                        source=first.source)
    return out


def example_values(specs: dict[str, inputs.FeatureSpec]) -> dict:
    """Hypothetical starting values: the middle of each allowed range, and the middle
    level in the listed order. They are not taken from any customer record."""
    out = {}
    for f, s in specs.items():
        if s.kind == "category":
            out[f] = s.levels[len(s.levels) // 2]
        elif s.kind == "int":
            out[f] = int((s.minimum + s.maximum) // 2)
        else:
            out[f] = round((s.minimum + s.maximum) / 2, s.decimals)
    return out


def _range_text(s: inputs.FeatureSpec) -> str:
    if s.kind == "int":
        return f"{int(s.minimum)}–{int(s.maximum)}"
    return f"{s.minimum:,.2f}–{s.maximum:,.2f}"


def widget_value(s: inputs.FeatureSpec, v):
    """What the form box holds for a value: numbers are text (see `_widget`)."""
    if s.kind == "float":
        return f"{v:.{s.decimals}f}"
    return str(v) if s.kind == "int" else v


# A plain decimal number: digits, at most one decimal point, an optional minus sign.
PLAIN_NUMBER = re.compile(r"-?(\d+\.?\d*|\.\d+)")
MARKDOWN_CHARS = re.compile(r"([\\`*_{}\[\]<>()#+!|$~])")    # escaped when echoed


def parse_number_text(s: inputs.FeatureSpec, text):
    """Turn the text of a number box into a number without rounding it.

    Returns (value, problem). The value goes to `inputs.validate`, which applies the
    usual rules (whole numbers, at most two decimal places for Total Spend, the allowed
    range). Text that isn't a plain
    number, or that has more digits than a float holds exactly (so converting it would
    round it), gives a problem instead and neither model is run.
    """
    if not isinstance(text, str):
        return text, None
    t = text.strip()
    if not t:
        return None, None                         # reported as missing by the validator
    shown = t if len(t) <= 30 else t[:30] + "…"
    shown = MARKDOWN_CHARS.sub(lambda m: "\\" + m.group(1), shown)   # echoed as typed
    if not PLAIN_NUMBER.fullmatch(t):
        example = "550.00" if s.kind == "float" else "15"
        return None, (f"{s.name} must be a plain number such as {example} (digits and one "
                      f"decimal point, no commas, spaces or currency signs); "
                      f"\"{shown}\" isn't.")
    x = float(t)
    if Decimal(t) != Decimal(repr(x)):
        return None, (f"{s.name} = {shown} has more digits than can be used without "
                      "rounding it. " + (f"It can have at most {s.decimals} decimal places."
                                         if s.kind == "float" else "It must be a whole number."))
    return x, None


def _reset(defaults: dict, specs: dict) -> None:
    for f, v in defaults.items():
        st.session_state[_key(f)] = widget_value(specs[f], v)
    st.session_state.pop(RESULTS, None)


def _widget(s: inputs.FeatureSpec) -> None:
    key = _key(s.name)
    if s.kind == "category":
        st.radio(s.name, list(s.levels), key=key, horizontal=True,
                 help=f"One of: {', '.join(s.levels)}.")
        return
    # Text boxes, not number boxes, for all seven numbers. Streamlit's number box changes
    # what was typed without saying so: with a two-decimal format it shows 500.005 as
    # "500.00", a whole-number box turns 41.5 into 41, and with min/max set it keeps the
    # last valid number while showing the rejected one. A text box shows exactly what was
    # typed; `parse_number_text` reads it without rounding, and `inputs.validate` applies
    # the usual rules (whole numbers, decimal places, range) and blocks the prediction.
    if s.kind == "int":
        hint = f"A whole number from {_range_text(s)}, the range in both files."
    else:
        hint = (f"A number from {_range_text(s)} with at most {s.decimals} decimal "
                f"places, for example 550.00. No commas or currency signs.")
    st.text_input(f"{s.name} ({_range_text(s)})", key=key, max_chars=40, help=hint)


NUMERIC_ORDER = ("Age", "Tenure", "Usage Frequency", "Support Calls", "Payment Delay",
                 "Total Spend", "Last Interaction")
CATEGORY_ORDER = ("Gender", "Subscription Type", "Contract Length")


def _form(specs: dict[str, inputs.FeatureSpec], disabled: bool = False) -> bool:
    with st.form("lab_form", border=True):
        st.markdown("**Hypothetical customer**")
        st.caption("The starting values are examples (the middle of each allowed range), "
                   "not a real customer. The ranges are the values found in the two files; "
                   "the models have no information outside them.")
        left, right = st.columns(2)
        with left:
            for f in NUMERIC_ORDER[:4]:
                _widget(specs[f])
        with right:
            for f in NUMERIC_ORDER[4:]:
                _widget(specs[f])
        for col, f in zip(st.columns(len(CATEGORY_ORDER)), CATEGORY_ORDER):
            with col:
                _widget(specs[f])
        return st.form_submit_button("Generate predictions", type="primary",
                                     icon=":material/play_arrow:", disabled=disabled)


# =========================================================================== predicting

def run(values: dict) -> dict:
    """Each model on its own: a `Prediction`, or the reason there is none.

    Returns {exp: ("ok", Prediction) | ("input", [messages]) | ("model", message)}.
    A model that failed its checks is never replaced by another one.
    """
    out = {}
    for exp in paths.EXPERIMENTS:
        status = _status(exp)
        if not status.ok:
            bad = status.failure
            out[exp] = ("model", f"Model {paths.EXPERIMENTS[exp]['key']} is turned off: "
                                 f"the {bad.name} check failed. No other model is used "
                                 "in its place.")
            continue
        try:
            out[exp] = ("ok", predict.predict(status.model, dict(values), exp))
        except inputs.InputError as err:
            out[exp] = ("input", [p.message for p in err.problems])
        except predict.PredictionError as err:
            out[exp] = ("model", str(err))
    return out


def _prob(p: float, threshold: float) -> str:
    """Three decimals, or more where rounding would put the shown value on the other
    side of the threshold, or show 0 or 1 for an output that isn't exactly 0 or 1."""
    for d in (3, 6, 9, 12):
        text = f"{p:.{d}f}"
        shown = float(text)
        if (shown >= threshold) == (p >= threshold) and (shown != 0 or p == 0) \
                and (shown != 1 or p == 1):
            return text
    return repr(float(p))


def explanation(pred: predict.Prediction) -> str:
    e = paths.EXPERIMENTS[pred.exp]
    p = _prob(pred.probability, pred.threshold)
    side = "at or above" if pred.predicted_class else "below"
    return (f"The output {p} is {side} Model {e['key']}'s threshold of "
            f"{pred.threshold:g}, so Model {e['key']} puts these values in the "
            f"**{CLASS_TEXT[pred.predicted_class].lower()}** class.")


def _card(exp: str, result: tuple) -> None:
    e = paths.EXPERIMENTS[exp]
    with st.container(border=True):
        ui.experiment_heading(exp)
        kind, value = result
        if kind == "model":
            st.error(value, icon=":material/block:")
            return
        if kind == "input":
            st.error("These values can't be used with Model " + e["key"] + ":\n\n"
                     + "\n".join(f"- {m}" for m in value), icon=":material/error:")
            return
        pred: predict.Prediction = value
        p = _prob(pred.probability, pred.threshold)
        # Read left to right: the output, the fixed cut-off, and the class that follows
        # from comparing them.
        out_col, thr_col, cls_col = st.columns(3)
        with out_col:
            ui.stat("Churn probability (model output)", p, "Model output, 0 to 1")
        with thr_col:
            ui.stat("Threshold", f"{pred.threshold:g}",
                    f"Fixed for Model {e['key']}, not a probability")
        with cls_col:
            ui.stat("Predicted class", CLASS_TEXT[pred.predicted_class],
                    "Output " + ("at or above" if pred.predicted_class else "below")
                    + " the threshold")
        st.plotly_chart(charts.lab_probability(exp, pred.probability, pred.threshold, p),
                        config=charts.CONFIG, width="stretch", key=f"lab_chart_{exp}")
        st.markdown(explanation(pred))
        if pred.class_at_0_5 != pred.predicted_class:
            st.caption(f"At a cut-off of 0.5 instead, the class would be "
                       f"{CLASS_TEXT[pred.class_at_0_5].lower()}: the class depends on "
                       "the threshold, not only on the output.")
        st.caption(predict.PROBABILITY_NOTE)


def _why_different(results: dict) -> None:
    ok = {exp: r[1] for exp, r in results.items() if r[0] == "ok"}
    st.markdown("**Why the two results can differ**")
    lines = ["Model A learned from the training file and Model B from the testing file. "
             "The two files follow different feature–churn patterns, so the models learned "
             "different patterns too (see Experiment A vs B)."]
    if len(ok) == 2:
        ta, tb = ok["a"].threshold, ok["b"].threshold
        mid = round((ta + tb) / 2, 2)
        lines.append(f"Each model has its own threshold ({ta:g} and {tb:g}). An output of "
                     f"{mid:.2f}, for example, would be above A's threshold but below B's.")
        if ok["a"].predicted_class != ok["b"].predicted_class:
            lines.append("Here the two models put the same values in different classes. "
                         "Neither result is more correct; the research can't say which "
                         "model, if either, fits a real customer.")
        else:
            lines.append("Here both models give the same class. That doesn't make the "
                         "result more reliable: they are separate models of two different "
                         "files.")
    st.markdown("\n".join(f"- {x}" for x in lines))
    st.caption("Both thresholds were chosen in Phase 3 as the value that maximised F1 on "
               "out-of-fold predictions. They were not set from the costs of real "
               "decisions.")


def _threshold_sources() -> None:
    """Always shown: where each verified model's threshold comes from (none for a model
    that failed its checks)."""
    with st.expander("Where the thresholds come from"):
        for exp, e in paths.EXPERIMENTS.items():
            status = _status(exp)
            if status.ok:
                m = status.model
                st.markdown(predict.THRESHOLD_NOTE.format(
                    key=e["key"], threshold=m.threshold, source=e["source"],
                    threshold_source=m.threshold_source))
            else:
                st.markdown(f"Model {e['key']} is turned off, so no threshold is shown.")


def _no_feature_explanation() -> None:
    st.markdown("**Why there is no feature-by-feature explanation**")
    st.markdown("Each output comes from the combined patterns its model learned from its "
                "own file. The app doesn't calculate explanations for new values, so it "
                "can't say which input moved this output or by how much, and nothing here "
                "means that changing an input would change whether a customer churns. What "
                "each model relies on overall is shown on the explainability pages.")
    nav.link(paths.EXPLAIN)
    nav.link(paths.COMPARE)


def _results(specs: dict) -> None:
    saved = st.session_state.get(RESULTS)
    if not saved:
        st.info("Results appear here after you press **Generate predictions**.",
                icon=":material/info:")
        return
    results = saved["results"]
    if all(r[0] == "input" for r in results.values()):
        msgs = list(dict.fromkeys(m for r in results.values() for m in r[1]))
        st.error("These values can't be used:\n\n" + "\n".join(f"- {m}" for m in msgs),
                 icon=":material/error:")
        return
    st.markdown("#### Predictions")
    st.caption("Each model scored the values below on its own. The results are not "
               "combined or ranked.")
    cols = st.columns(2)
    for col, exp in zip(cols, paths.EXPERIMENTS):
        with col:
            _card(exp, results[exp])
    with st.expander("Values used for these predictions"):
        st.dataframe(pd.DataFrame({
            "Input": list(saved["values"]),
            "Value": [f"{v:.2f}" if isinstance(v, float) else str(v)
                      for v in saved["values"].values()],
        }), hide_index=True, width="stretch")
    n_ok = sum(r[0] == "ok" for r in results.values())
    if n_ok == len(paths.EXPERIMENTS):
        _why_different(results)
    if n_ok:
        _no_feature_explanation()


# =========================================================================== page

def collect(specs: dict, raw: dict) -> tuple[dict, list[str]]:
    """The form's values for the models, and any problem found before they are run."""
    values, problems = {}, []
    for f in inputs.FEATURES:
        v = raw.get(f)
        if f in specs and specs[f].kind in ("int", "float"):
            v, problem = parse_number_text(specs[f], v)
            if problem:
                problems.append(problem)
        values[f] = v
    return values, problems


def submit(specs: dict, raw: dict) -> dict:
    """One submission. A problem in the form text blocks both models."""
    values, problems = collect(specs, raw)
    if problems:
        return {"values": values, "results": {exp: ("input", problems)
                                              for exp in paths.EXPERIMENTS}}
    return {"values": values, "results": run(values)}


def render() -> None:
    ui.page_header(TITLE, "")
    st.markdown(f'<p class="cip-lead">{PURPOSE}</p>', unsafe_allow_html=True)
    ui.notice(NOTICE)
    usable = _model_banner()
    try:
        schemas = {exp: inputs.schema(exp) for exp in paths.EXPERIMENTS}
        specs = form_specs(schemas)
    except inputs.SchemaUnavailable as err:
        ui.unavailable(err)
        _checks_panel()
        return
    defaults = example_values(specs)
    for f, v in defaults.items():
        st.session_state.setdefault(_key(f), widget_value(specs[f], v))

    submitted = _form(specs, disabled=usable == 0)
    st.button("Reset to example values", on_click=_reset, args=(defaults, specs),
              icon=":material/restart_alt:")
    if submitted:
        with st.spinner("Running both models…"):
            raw = {f: st.session_state.get(_key(f)) for f in inputs.FEATURES}
            st.session_state[RESULTS] = submit(specs, raw)
    _results(specs)
    _threshold_sources()
    _checks_panel()
    st.caption(predict.SEPARATION_NOTE)
