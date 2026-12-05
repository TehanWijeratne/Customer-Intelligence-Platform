"""Model Performance (step 6.5).

How the Phase 3 models were built, how the final model was chosen, how it scored on its
own experiment's holdout, how the threshold was set, how well its probabilities are
calibrated, and what the near-perfect scores do and don't mean.

One experiment at a time: the selector at the top shows Experiment A or Experiment B in
six tabs (sections A-F of the step 6.5 brief). Only "Compare A and B" puts the two side
by side, each result labelled with its experiment and scored on that experiment's own
holdout. Holdouts and metrics are never pooled, and B is not a validation of A.

Every number comes from `core/performance.py` or `core/facts.py`, which read the saved
Phase 3 outputs and cross-check them (see those modules). Each block reads its numbers
first, so a missing or contradicted file replaces only that block with a "not
available" panel. ROC and precision-recall curves were saved only as a figure, so the
saved PNG is shown; no curve points are rebuilt.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.core import facts, paths
from app.core import performance as perf
from app.ui import charts, fmt, nav
from app.ui import components as ui

TITLE = "Model Performance"

PURPOSE = ("How the churn models were built and chosen, how they scored on data they "
           "hadn't seen, and what those scores do and don't show.")

VIEWS = {"a": "Experiment A (training file)",
         "b": "Experiment B (testing file)",
         "compare": "Compare A and B"}
TABS = ("Overview", "Model comparison", "Holdout", "Threshold", "Calibration",
        "Generalisation")

NOT_VALIDATION = ("Experiment B is not a validation of Experiment A. Each model was "
                  "trained, tuned and scored inside its own file, and each holdout is "
                  "reported on its own; the two are never pooled.")
NOT_COSTS = ("The tuned threshold maximises F1 on out-of-fold predictions. It is not "
             "based on the cost of a missed churner or of a false alarm: this project "
             "has no cost data.")
NOT_REAL_WORLD = ("Near-perfect scores here describe how closely this file's labels follow "
                  "its features. They are not evidence that the model could predict churn "
                  "for real customers.")

# What each model is (docs/03_model_development.md, section 4). Checked against the
# model list saved in config.json, so a model can't be missing or extra.
MODEL_NOTES = {
    "dummy_majority": ("Predicts the most common class for everyone",
                       "The floor: a model that can't beat it has learned nothing"),
    "logistic_regression": ("A weighted sum of the features, one straight boundary",
                            "A simple, readable baseline"),
    "decision_tree": ("Yes/no questions on single features, unlimited depth",
                      "Can represent threshold rules exactly"),
    "random_forest": ("Averages many deep trees grown on resampled rows",
                      "Reduces a single tree's variance"),
    "hist_gradient_boosting": ("Shallow trees built one after another, each fixing the "
                               "last ones' errors", "A strong default for tables"),
    "xgboost": ("Regularised gradient boosting", "A common benchmark for tables"),
}

CV_METRICS = {"PR-AUC": "average_precision", "ROC-AUC": "roc_auc", "F1": "f1",
              "Balanced accuracy": "balanced_accuracy", "Brier score": "brier_score"}
HOLDOUT_METRICS = {"Accuracy": "accuracy", "Balanced accuracy": "balanced_accuracy",
                   "Precision": "precision", "Recall": "recall", "F1": "f1",
                   "ROC-AUC": "roc_auc", "PR-AUC": "average_precision"}


def _name(code: str) -> str:
    """'random_forest_tuned@0.18' -> 'Tuned random forest at 0.18'. Only the first letter
    is raised, so 'XGBoost' and 'HistGradientBoosting' keep their capitals."""
    name = _lname(code)
    return name[:1].upper() + name[1:]


def _lname(code: str) -> str:
    """The name as it reads inside a sentence: 'tuned HistGradientBoosting'."""
    if "@" in code:
        base, thr = code.split("@")
        return f"{fmt.model_name(base)} at {float(thr):g}"
    return fmt.model_name(code)


def _exp_name(exp: str) -> str:
    e = paths.EXPERIMENTS[exp]
    return f"{e['label']} ({e['source']})"


def _score(x: float) -> str:
    """Scores near 1 need more decimals to show any difference; others get three. A score
    that is not 1 never shows as 1.0000: it gets the six decimals it was saved with."""
    x = float(x)
    if 0.99995 <= x < 1:
        return f"{x:.6f}"
    return f"{x:.4f}" if x >= 0.99 else f"{x:.3f}"


# =========================================================================== A. overview

def _objective(exp: str) -> None:
    s = perf.setup(exp)
    st.subheader("What the models were built to do")
    st.markdown(
        "Each model predicts the Churn label of one row from its ten features. The aim was "
        "to find out how far different kinds of model get on this file, and to evaluate "
        "the chosen one once, on rows it never saw. Every choice (features, model, "
        "settings, threshold) was made before the holdout was scored.")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.stat("Final model", _name(s["final_model"]).removeprefix("Tuned ").capitalize(),
                "tuned; chosen by the rule below")
    with c2:
        ui.stat("Training portion", fmt.count(s["training_portion"]),
                f"rows; {s['folds']}-fold cross-validation")
    with c3:
        ui.stat("Holdout", fmt.count(s["holdout"]),
                f"rows ({fmt.pct(s['holdout_share'], 0)}), scored once")
    with c4:
        ui.stat("Tuned threshold", f"{s['threshold']:g}", "maximises out-of-fold F1")
    ui.sources(*s["sources"])


def _models(exp: str) -> None:
    s = perf.setup(exp)
    if list(MODEL_NOTES) != list(s["models"]):
        raise facts.FactError("The models listed in config.json don't match the six "
                              "described on this page.")
    st.subheader("Baselines and candidates")
    df = pd.DataFrame({"Model": [_name(m) for m in MODEL_NOTES],
                       "What it does": [v[0] for v in MODEL_NOTES.values()],
                       "Why it's here": [v[1] for v in MODEL_NOTES.values()]})
    st.dataframe(df, hide_index=True, width="stretch")
    st.caption(f"The same six models were run in both experiments with seed {s['seed']}. "
               f"The top {s['tune_top_k']} tree models and logistic regression were then "
               f"tuned ({s['tree_candidates']} and {s['linear_candidates']} candidate "
               "settings, scored by CV PR-AUC on the training portion only).")
    ui.source_line(s["sources"][2], "docs/03_model_development.md")


def _configuration(exp: str) -> None:
    s = perf.setup(exp)
    st.subheader("The final model's settings")
    p = s["tuned_params"]
    labels = {"n_estimators": "Trees", "max_depth": "Maximum depth",
              "max_features": "Share of features tried at each split",
              "min_samples_leaf": "Minimum rows in a leaf"}
    st.dataframe(pd.DataFrame({"Setting": [labels.get(k, k) for k in p],
                               "Value": [f"{v:g}" if isinstance(v, float) else str(v)
                                         for v in p.values()],
                               "Parameter": list(p)}), hide_index=True, width="stretch")
    st.caption(f"Total Spend kept as recorded (\"{s['spend_mode']}\"); rounding and "
               "truncating it made no difference in cross-validation.")
    ui.source_line(s["sources"][1])


def _pipeline(exp: str) -> None:
    s = perf.setup(exp)
    io = facts.id_order(exp)
    st.subheader("Inputs and preprocessing")
    ui.labelled("O", f"{len(s['features'])} features; {fmt.listing(s['excluded'])} "
                     "excluded",
                f"The models see {fmt.listing(s['features'])}.")
    ui.labelled("S", "Why CustomerID is left out",
                f"Phase 2 found that CustomerID order relates to churn "
                f"(r = {fmt.signed(io.value['effect_size'], 2)}) because the rows are "
                "grouped by label, not because of anything about customers. A model given "
                "the ID could learn the file's row order. It is dropped twice: it is never "
                "put among the inputs, and the preprocessing step drops any column it "
                "wasn't given.")
    with st.expander("The preprocessing pipeline"):
        st.code("SpendPrecision (original)\n"
                "└─ ColumnTransformer\n"
                "   ├─ 7 numeric columns → median imputer → StandardScaler "
                "(logistic regression only)\n"
                "   └─ 3 categorical columns → most-frequent imputer → OneHotEncoder\n"
                "→ 15 model inputs", language=None)
        st.markdown(
            "- Every model is one scikit-learn pipeline, so in each CV fold the imputers, "
            "scaler and encoder are fitted on that fold's training rows only.\n"
            "- Only logistic regression is scaled: trees split on thresholds, which "
            "scaling doesn't change.\n"
            "- The data has no missing values; the imputers keep the pipeline from breaking "
            "on a later file.\n"
            "- The split is shuffled and stratified, because the rows are sorted by label.")
    ui.source_line(io.source, s["sources"][2], "docs/03_model_development.md")


def _two_experiments(exp: str) -> None:
    st.subheader("Two independent experiments")
    st.markdown(
        f"This tab shows {_exp_name(exp)} only. The other file was modelled separately, "
        "with its own split, cross-validation, tuning, threshold and holdout. Neither "
        "model was ever scored on the other file. Use \"Compare A and B\" at the top to see "
        "both side by side.")


def _overview_tab(exp: str) -> None:
    ui.guarded(_objective, exp)
    ui.guarded(_models, exp)
    ui.guarded(_configuration, exp)
    ui.guarded(_pipeline, exp)
    _two_experiments(exp)


# =========================================================================== B. comparison

def _cv_chart(exp: str, label: str) -> None:
    t = perf.cv_summary(exp)
    final = perf.setup(exp)["final_model"]
    d = t.data
    key = CV_METRICS[label]
    st.plotly_chart(charts.cv_scores(
        exp, label, [_name(m) for m in d["model"]],
        [float(v) for v in d[f"val_{key}_mean"]], [float(v) for v in d[f"val_{key}_sd"]],
        [float(v) for v in d[f"train_{key}_mean"]], _name(final),
        lower_is_better=key == "brier_score"), config=charts.CONFIG, width="stretch")
    st.caption("Filled dots: mean over the 5 validation folds, with whiskers of one fold "
               "SD (often too small to see). Open diamonds: mean on the training folds. "
               "The selected model is in colour. The axis covers the metric's full range, "
               "so near-perfect models sit together at the right; the table gives the "
               "exact values.")
    ui.source_line(t.sources[0])


def _cv_table(exp: str) -> None:
    t = perf.cv_summary(exp)
    final = perf.setup(exp)["final_model"]
    d = t.data
    df = pd.DataFrame({
        "Model": [_name(m) + (" (selected)" if m == final else "") for m in d["model"]],
        "PR-AUC": [f"{m:.6f} ± {s:.6f}" for m, s in zip(d["val_average_precision_mean"],
                                                      d["val_average_precision_sd"])],
        "ROC-AUC": d["val_roc_auc_mean"].map(lambda v: f"{v:.6f}"),
        "F1": d["val_f1_mean"].map(lambda v: f"{v:.6f}"),
        "Brier": d["val_brier_score_mean"].map(lambda v: f"{v:.6f}"),
        "Training F1": d["train_f1_mean"].map(lambda v: f"{v:.6f}"),
    })
    st.dataframe(df, hide_index=True, width="stretch")
    st.caption("Mean over the validation folds (PR-AUC ± fold SD), on the training portion "
               "only. Six decimals, because most models differ only there.")
    ui.source_line(*t.sources)


def _mid(label: str) -> str:
    """A metric label inside a sentence: "Balanced accuracy" -> "balanced accuracy"; keeps PR-AUC, F1."""
    return label[0].lower() + label[1:] if label[1:2].islower() else label


def _selection(exp: str) -> None:
    s = perf.setup(exp)
    d = perf.cv_summary(exp).data.set_index("model")
    final = s["final_model"]
    st.subheader("Why this model was chosen")
    ui.labelled("O", f"Chosen: {_lname(final)}",
                f"The rule was fixed before the run: take the best mean validation PR-AUC "
                f"(here {_lname(s['best_mean_model'])}, "
                f"{s['best_mean_pr_auc']:.6f}); treat every model within one standard error "
                f"of it (SE = {s['one_se']:.6f}, as saved to six decimals) as equally good; "
                "pick the simplest of those. "
                f"Within one SE were {fmt.listing(_lname(m) for m in s['within_1se'])}. "
                "In the order I fixed (random forest before HistGradientBoosting, untuned "
                "before tuned), the tuned random forest was the simplest.")
    better, gaps = [], []
    for label, key, higher in (("F1", "f1", True), ("ROC-AUC", "roc_auc", True),
                               ("Brier score", "brier_score", False)):
        col = d[f"val_{key}_mean"].round(6)
        mine = col[final]
        beats = [m for m in col.index if m != final and
                 (col[m] > mine if higher else col[m] < mine)]
        if beats:
            better.append(f"{label}: {fmt.listing(_lname(m) for m in beats)}")
            gaps.append(max(abs(col[m] - mine) for m in beats))
    body = ("It was not the best model on every metric. On mean validation score, these "
            "models did better than it: " + "; ".join(better) + "."
            if better else "No other model beat it on mean validation F1, ROC-AUC or Brier "
                           "score.")
    if gaps:
        body += f" The largest of those differences is {max(gaps):.6f}."
    tied = [m for m in s["within_1se"]]
    brier_pick = min(tied, key=lambda m: d.loc[m, "val_brier_score_mean"])
    body += (" With scores tied this close to 1, the choice came down to my complexity "
             "order, which is a judgement call.")
    if brier_pick != final:
        body += (f" A tie-break on CV Brier score would have picked "
                 f"{_lname(brier_pick)} "
                 f"({d.loc[brier_pick, 'val_brier_score_mean']:.6f} against "
                 f"{d.loc[final, 'val_brier_score_mean']:.6f}). I kept the rule as written, "
                 "because changing it after seeing the results would be choosing on them.")
    ui.labelled("O", "Not the best on every metric", body)
    with st.expander("The rule as saved"):
        st.markdown(f"> {s['rule']}")
    ui.source_line(s["sources"][1], "docs/03_model_development.md")


def _comparison_tab(exp: str) -> None:
    st.markdown("Five-fold cross-validation on the training portion. The holdout played no "
                "part in anything on this tab.")
    label = st.segmented_control("Metric", list(CV_METRICS), default="PR-AUC",
                                 key=f"mp_cv_metric_{exp}") or "PR-AUC"
    ui.guarded(_cv_chart, exp, label)
    ui.guarded(_cv_table, exp)
    ui.guarded(_selection, exp)


# =========================================================================== C. holdout

def _holdout_cards(exp: str) -> None:
    h = perf.holdout(exp).data
    s = perf.setup(exp)
    final = h[h["model"] == s["final_model"]].iloc[0]
    st.subheader("The final model on its holdout")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.stat("PR-AUC", _score(final["average_precision"]), "threshold-free")
    with c2:
        ui.stat("ROC-AUC", _score(final["roc_auc"]), "threshold-free")
    with c3:
        ui.stat("F1 at 0.5", _score(final["f1"]),
                f"precision {_score(final['precision'])}, recall {_score(final['recall'])}")
    with c4:
        errors = int(final["fp"]) + int(final["fn"])
        ui.stat("Errors at 0.5", fmt.count(errors),
                f"of {fmt.count(final['n'])} rows ({int(final['fp'])} FP, "
                f"{int(final['fn'])} FN)")
    st.caption(f"Scored once, on {fmt.count(final['n'])} rows of {_exp_name(exp)} that no "
               "model saw during training, tuning or threshold selection.")


def _holdout_chart(exp: str) -> None:
    t = perf.holdout(exp)
    s = perf.setup(exp)
    d = t.data[~t.data["at_threshold"]]
    st.plotly_chart(charts.holdout_scores(
        exp, list(HOLDOUT_METRICS),
        [(_name(r["model"]), [float(r[k]) for k in HOLDOUT_METRICS.values()],
          r["model"] == s["final_model"]) for _, r in d.iterrows()]),
        config=charts.CONFIG, width="stretch")
    dummy = d[d["model"] == "dummy_majority"].iloc[0]
    st.caption(f"The baseline that predicts the majority class scores "
               f"{fmt.num(dummy['accuracy'])} accuracy and {fmt.num(dummy['f1'])} F1 while "
               f"learning nothing, which is why no single metric is enough. Balanced "
               f"accuracy ({fmt.num(dummy['balanced_accuracy'])}) and ROC-AUC "
               f"({fmt.num(dummy['roc_auc'])}) show it for what it is.")


def _holdout_table(exp: str) -> None:
    t = perf.holdout(exp)
    d = t.data
    df = pd.DataFrame({
        "Model": [_name(m) for m in d["model"]],
        "Threshold": d["threshold"].map(lambda v: f"{v:g}"),
        **{lab: d[key].map(_score) for lab, key in HOLDOUT_METRICS.items()},
        "Brier": d["brier"].map(lambda v: f"{v:.6f}"),
        "FP": d["fp"].astype(int).map(fmt.count),
        "FN": d["fn"].astype(int).map(fmt.count),
    })
    st.dataframe(df, hide_index=True, width="stretch")
    st.caption("ROC-AUC, PR-AUC and Brier don't depend on the threshold, so they are the "
               "same at both cut-offs of the final model.")
    ui.source_line(*t.sources)


def _confusion(exp: str) -> None:
    t = perf.holdout(exp)
    s = perf.setup(exp)
    d = t.data.set_index("model")
    final = s["final_model"]
    at_thr = d.index[t.data["at_threshold"].to_numpy()][0]
    st.subheader("Confusion matrices")
    cols = st.columns(2, gap="medium")
    for col, code, title in ((cols[0], final, "final model at 0.5"),
                             (cols[1], at_thr, f"final model at {s['threshold']:g}")):
        r = d.loc[code]
        with col:
            st.plotly_chart(charts.confusion_matrix(exp, title, int(r["tn"]), int(r["fp"]),
                                                    int(r["fn"]), int(r["tp"])),
                            config=charts.CONFIG, width="stretch")
    with st.expander("Baselines: logistic regression and the majority-class model"):
        cols = st.columns(2, gap="medium")
        for col, code in zip(cols, ("logistic_regression", "dummy_majority")):
            r = d.loc[code]
            with col:
                st.plotly_chart(charts.confusion_matrix(
                    exp, _lname(code) + " at 0.5", int(r["tn"]), int(r["fp"]),
                    int(r["fn"]), int(r["tp"])), config=charts.CONFIG, width="stretch")
    f0, f1 = d.loc[final], d.loc[at_thr]
    ui.labelled("O", "What the errors are",
                f"A **false positive** is a customer who stayed but was flagged as a "
                f"churner; a **false negative** is a churner the model missed. At 0.5 the "
                f"final model makes {int(f0['fp'])} false positives and {int(f0['fn'])} "
                f"false negatives; at {s['threshold']:g} it makes {int(f1['fp'])} and "
                f"{int(f1['fn'])}. Which kind matters more would depend on the cost of each "
                "in a real setting, which this project doesn't have.")
    st.caption("Rows: actual class. Columns: predicted class. Each cell shows its count and "
               "its share of the actual class; colour follows that share.")
    ui.source_line(*t.sources)


def _curves(exp: str) -> None:
    ui.figure_frame("models.fig.roc_pr", exp, "ROC and precision-recall curves",
                    "Saved Phase 3 figure. The curve points were not saved as a table, so "
                    "this chart isn't redrawn here. A curve that hugs the top-left (ROC) or "
                    "top-right (precision-recall) corner means the scores separate the "
                    "classes almost completely.",
                    f"ROC and precision-recall curves on the holdout, {_exp_name(exp)}.")


def _holdout_tab(exp: str) -> None:
    ui.guarded(_holdout_cards, exp)
    ui.guarded(_holdout_chart, exp)
    ui.guarded(_holdout_table, exp)
    ui.guarded(_confusion, exp)
    _curves(exp)
    ui.notice(NOT_REAL_WORLD)


# =========================================================================== D. threshold

def _threshold_summary(exp: str) -> None:
    tc = perf.threshold_curve(exp)
    st.subheader("How the threshold was chosen")
    ui.notice(NOT_COSTS)
    ties = [t for t in tc["ties"] if t != tc["threshold"]]
    ui.labelled("O", f"Threshold {tc['threshold']:g}",
                "Every row of the training portion was scored by a model that hadn't seen "
                "it (out-of-fold predictions). The saved curve below gives precision, "
                "recall and F1 at each threshold from 0.05 to 0.95; the one with the "
                f"highest {tc['metric'].upper()} was kept, with ties going to the value "
                "closest to 0.5."
                + (f" Here {fmt.listing(f'{t:g}' for t in ties)} tied with it."
                   if ties else "")
                + " The holdout played no part.")
    zoom = st.toggle("Zoom the score axis", key=f"mp_zoom_{exp}",
                     help="Narrows the vertical axis to the range of the values, so small "
                          "differences become visible. Differences then look larger than "
                          "they are.")
    d = tc["data"]
    st.plotly_chart(charts.threshold_curve(
        exp, [float(x) for x in d["threshold"]], [float(x) for x in d["precision"]],
        [float(x) for x in d["recall"]], [float(x) for x in d["f1"]], tc["threshold"],
        zoom=zoom), config=charts.CONFIG, width="stretch")
    lo = float(d[["precision", "recall", "f1"]].min().min())
    st.caption(f"On the full axis the lines look flat: across every saved threshold, "
               f"precision, recall and F1 stay at or above {fmt.num(lo, 4)}. The zoomed "
               "axis shows the trade-off, but exaggerates its size.")
    ui.source_line(*tc["sources"])


def _threshold_effect(exp: str) -> None:
    h = perf.holdout(exp).data
    o = perf.oof(exp).data
    s = perf.setup(exp)
    rows = []
    for part, d in (("Out-of-fold (training portion)", o), ("Holdout", h)):
        for _, r in d[d["model"].str.startswith(s["final_model"])].iterrows():
            rows.append({"Data": part, "Threshold": f"{r['threshold']:g}",
                         "Precision": _score(r["precision"]), "Recall": _score(r["recall"]),
                         "F1": _score(r["f1"]), "FP": fmt.count(r["fp"]),
                         "FN": fmt.count(r["fn"])})
    st.subheader("What changing the threshold did")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    h0 = h[h["model"] == s["final_model"]].iloc[0]
    h1 = h[h["at_threshold"]].iloc[0]
    o0 = o[o["model"] == s["final_model"]].iloc[0]
    o1 = o[o["at_threshold"]].iloc[0]
    direction = "lower" if s["threshold"] < 0.5 else "higher"
    ui.labelled("O", "Precision against recall",
                f"A {direction} threshold flags "
                + ("more" if direction == "lower" else "fewer")
                + " rows as churners, which trades false positives against false "
                  f"negatives. Out-of-fold, moving from 0.5 to {s['threshold']:g} changed "
                  f"the errors from {int(o0['fp'])} FP / {int(o0['fn'])} FN to "
                  f"{int(o1['fp'])} FP / {int(o1['fn'])} FN. On the holdout it changed "
                  f"them from {int(h0['fp'])} / {int(h0['fn'])} to {int(h1['fp'])} / "
                  f"{int(h1['fn'])}"
                + (", one more error than at 0.5: a threshold chosen on one set of rows "
                   "doesn't have to help on another."
                   if int(h1['fp']) + int(h1['fn']) > int(h0['fp']) + int(h0['fn'])
                   else ".")
                + " With the classes this well separated, the threshold makes little "
                  "difference to this model.")
    ui.source_line(*perf.holdout(exp).sources[:1], *perf.oof(exp).sources)


def _threshold_tab(exp: str) -> None:
    ui.guarded(_threshold_summary, exp)
    ui.guarded(_threshold_effect, exp)


# =========================================================================== E. calibration

def _calibration(exp: str, part: str) -> None:
    final = perf.setup(exp)["final_model"]
    cal = {m: perf.calibration(exp, m, part) for m in ("logistic_regression", final)}
    title = ("calibration on the holdout" if part == "holdout"
             else "calibration out-of-fold")
    st.plotly_chart(charts.calibration(exp, title, [
        (_name(m), [float(x) for x in c["data"]["mean_predicted"]],
         [float(x) for x in c["data"]["observed_rate"]], [int(x) for x in c["data"]["n"]],
         m == final) for m, c in cal.items()]), config=charts.CONFIG, width="stretch")
    st.caption("Ten bins of predicted probability. Each point: the bin's mean predicted "
               "probability against the share of its rows that churned. Marker size "
               "follows the number of rows; bins with no rows are not saved.")
    df = pd.DataFrame({"Model": [_name(m) for m in cal],
                       "Brier score": [f"{c['brier']:.6f}" for c in cal.values()],
                       "ECE": [f"{c['ece']:.6f}" for c in cal.values()],
                       "Predictions between 0.1 and 0.9":
                           [fmt.pct(c["middle_share"], 1) for c in cal.values()]})
    st.dataframe(df, hide_index=True, width="stretch")
    f, lr = cal[final], cal["logistic_regression"]
    ui.labelled("O", "Read the final model's calibration with care",
                f"Its ECE ({f['ece']:.4f}) is lower than logistic regression's "
                f"({lr['ece']:.4f}), but only {fmt.pct(f['middle_share'], 1)} of its "
                "predictions fall between 0.1 and 0.9. Nearly every prediction is close to "
                "0 or 1 and nearly all of those are right, so the bins that hold almost all "
                "rows are well matched. The middle bins rest on very few rows, so the saved "
                "outputs can't show whether a predicted 0.6 really means a 60% chance.")
    ui.labelled("O", "Logistic regression spreads its predictions",
                f"{fmt.pct(lr['middle_share'], 1)} of its predictions fall between 0.1 and "
                "0.9, and its points stay close to the diagonal, so its calibration is "
                "tested across the whole range of probabilities.")
    with st.expander("What Brier score and ECE measure"):
        st.markdown(
            "- **Brier score**: the mean squared difference between the predicted "
            "probability and the actual outcome (0 or 1). Lower is better. It mixes how "
            "well the model separates the classes with how honest its probabilities are.\n"
            "- **ECE** (expected calibration error): the gap between predicted probability "
            "and observed churn rate in each of the ten bins, averaged with each bin "
            "weighted by its rows. 0 means perfectly matched. Because of the weighting, "
            "bins with few rows hardly count.")
    ui.source_line(*dict.fromkeys(s for c in cal.values() for s in c["sources"]))


def _calibration_tab(exp: str) -> None:
    st.subheader("Are the predicted probabilities trustworthy?")
    part = st.segmented_control("Rows", ["holdout", "oof"], default="holdout",
                                format_func={"holdout": "Holdout",
                                             "oof": "Out-of-fold (training portion)"}.get,
                                key=f"mp_cal_part_{exp}") or "holdout"
    ui.guarded(_calibration, exp, part)


# =========================================================================== F. generalisation

def _cv_vs_holdout(exp: str) -> None:
    t = perf.cv_vs_holdout(exp)
    final = perf.setup(exp)["final_model"]
    d = t.data[t.data["model"].isin(["logistic_regression", final])]
    labels = {"average_precision": "PR-AUC", "roc_auc": "ROC-AUC", "f1": "F1",
              "balanced_accuracy": "Balanced accuracy", "accuracy": "Accuracy",
              "brier_score": "Brier score"}
    metrics = list(labels)
    st.subheader("Cross-validation against the holdout")
    rows = []
    for m in ("logistic_regression", final):
        part = d[d["model"] == m].set_index("metric").loc[metrics]
        rows.append((_name(m), [float(x) for x in part["holdout_minus_cv"]],
                     [float(x) for x in part["cv_val_sd"]], m == final))
    st.plotly_chart(charts.cv_holdout_difference(exp, [labels[m] for m in metrics], rows),
                    config=charts.CONFIG, width="stretch")
    biggest = d.loc[d["holdout_minus_cv"].abs().idxmax()]
    ui.labelled("S", "The CV estimates held on unseen rows",
                f"Every holdout score is within {abs(float(biggest['holdout_minus_cv'])):.4f} "
                f"of its CV mean. The largest gap is {_lname(biggest['model'])}'s "
                f"{_mid(labels[biggest['metric']])} ({fmt.signed(float(biggest['holdout_minus_cv']), 4)}"
                f", fold SD {float(biggest['cv_val_sd']):.4f}). So CV was a good guide to "
                "unseen rows from the same file. It says nothing about other files.")
    with st.expander("The values"):
        st.dataframe(pd.DataFrame({
            "Model": [_name(m) for m in d["model"]],
            "Metric": [labels[m] for m in d["metric"]],
            "CV training mean": d["cv_train_mean"].map(lambda v: f"{v:.6f}"),
            "CV validation mean": d["cv_val_mean"].map(lambda v: f"{v:.6f}"),
            "Fold SD": d["cv_val_sd"].map(lambda v: f"{v:.6f}"),
            "Holdout": d["holdout"].map(lambda v: f"{v:.6f}"),
            "Holdout − CV": d["holdout_minus_cv"].map(lambda v: fmt.signed(v, 6)),
        }), hide_index=True, width="stretch")
    ui.source_line(*t.sources)


def _gaps(exp: str) -> None:
    t = perf.train_val_gaps(exp)
    final = perf.setup(exp)["final_model"]
    d = t.data
    st.subheader("Training against validation")
    st.plotly_chart(charts.train_val_gaps(exp, [_name(m) for m in d["model"]],
                                          [float(x) for x in d["gap_f1"]], _name(final), "F1"),
                    config=charts.CONFIG, width="stretch")
    top = d.loc[d["gap_f1"].idxmax()]
    ui.labelled("S", "Small gaps between training and validation folds",
                f"The largest training-minus-validation F1 gap is "
                f"{float(top['gap_f1']):.4f} ({_lname(top['model'])}). Trees fit "
                "their training folds almost perfectly and lose very little on validation "
                "folds. On new rows of this file they score almost as well as on the rows they "
                "were fitted on.")
    ui.source_line(*t.sources)


def _leakage(exp: str) -> None:
    c = perf.checks(exp)
    p = c["permutation"]
    st.subheader("Leakage checks")
    yes = lambda ok: "yes" if ok else "NO"  # noqa: E731
    st.markdown("\n".join(f"- {ui.evidence_badge_html('O')}{t}" for t in (
        f"CustomerID not among the inputs: {yes(c['id_not_in_features'])}",
        f"Training portion and holdout share no rows or IDs: {yes(c['ids_disjoint'])}",
        f"Holdout rows whose ten feature values exactly match a training row: "
        f"{fmt.count(c['identical_feature_rows'])}",
        f"Churn rate gap between training portion and holdout: {c['churn_rate_gap']:.6f}",
    )), unsafe_allow_html=True)
    ui.labelled("O", "Shuffled-label refit: the scores fall to chance",
                f"Refitted on shuffled labels, the final model's validation ROC-AUC falls to "
                f"{fmt.num(p['val_roc_auc_mean'])} (chance is 0.5) and its PR-AUC to "
                f"{fmt.num(p['val_average_precision_mean'])} (chance is the churn rate, "
                f"{fmt.num(p['churn_rate'])}), while it still fits its training folds "
                f"(ROC-AUC {fmt.num(p['train_roc_auc_mean'], 4)}). If information about the "
                "label reached the model some other way, such as row order or the ID, it "
                "would still score well here. So this check found no sign of leakage; my reading "
                "is that the scores come from the ten features.")
    ui.source_line(*c["sources"])


def _interpretation(exp: str) -> None:
    h = perf.holdout(exp).data.set_index("model")
    final = perf.setup(exp)["final_model"]
    lr, rf = h.loc["logistic_regression"], h.loc[final]
    st.subheader("Why near-perfect scores need care")
    body = (f"Logistic regression, which can draw only one straight boundary, reaches "
            f"holdout F1 {fmt.num(lr['f1'])}; the random forest reaches "
            f"{_score(rf['f1'])}. Trees can represent sharp cut-offs and combinations. My "
            "reading is that the labels in this file are close to a function of a few "
            "thresholds on the features.")
    if exp == "a":
        agree = facts.rules_label_agreement("a").value
        body += (f" Nine round-number rules found in Phase 2 match "
                 f"{fmt.pct(agree['agreement'], 3)} of this file's labels.")
    ui.labelled("O", "The labels follow the features almost exactly", body)
    ui.labelled("H", "Possible explanation: rule-generated labels",
                "Data whose labels were produced by rules on the features lets a tree model "
                "recover those rules and score near 100%. Real churn depends on things a "
                "table like this doesn't record, so real data rarely allows this. I can't "
                "confirm how this dataset was made.")
    ui.notice(NOT_REAL_WORLD)
    nav.link(paths.DATA)


def _generalisation_tab(exp: str) -> None:
    ui.guarded(_cv_vs_holdout, exp)
    ui.guarded(_gaps, exp)
    ui.guarded(_leakage, exp)
    ui.guarded(_interpretation, exp)
    st.caption("How this experiment differs from the other one is shown under \"Compare A "
               "and B\" at the top of this page.")


# =========================================================================== one experiment

def _experiment(exp: str) -> None:
    ui.experiment_heading(exp)
    st.caption(f"Everything in these tabs describes {_exp_name(exp)} only.")
    tabs = st.tabs(list(TABS))
    for tab, render in zip(tabs, (_overview_tab, _comparison_tab, _holdout_tab,
                                  _threshold_tab, _calibration_tab, _generalisation_tab)):
        with tab:
            render(exp)


# =========================================================================== compare A and B

def _compare_card(exp: str) -> None:
    s = perf.setup(exp)
    h = perf.holdout(exp).data
    final = h[h["model"] == s["final_model"]].iloc[0]
    rate = facts.churn_rate(exp).value
    with st.container(border=True):
        ui.experiment_heading(exp)
        c1, c2 = st.columns(2)
        with c1:
            ui.stat("Holdout rows", fmt.count(final["n"]),
                    f"churn rate {fmt.pct(final['churn_rate'])}")
            ui.stat("Final model", _name(s["final_model"]).removeprefix("Tuned ")
                    .capitalize(), f"tuned; threshold {s['threshold']:g}")
        with c2:
            ui.stat("Holdout PR-AUC", _score(final["average_precision"]))
            ui.stat("Errors at 0.5", fmt.count(int(final["fp"]) + int(final["fn"])),
                    f"of {fmt.count(final['n'])} rows")
        st.caption(f"Whole-file churn rate {fmt.pct(rate['rate'])}.")


def _compare_cards() -> None:
    st.subheader("Each experiment's final model on its own holdout")
    cols = st.columns(2, gap="medium")
    for col, exp in zip(cols, paths.EXPERIMENTS):
        with col:
            ui.guarded(_compare_card, exp)
    st.caption("The holdouts differ in size and class mix, so the error counts describe "
               "each file. They don't rank the two models.")


def _compare_scores() -> None:
    t = perf.headline()
    d = t.data
    models = ["dummy_majority", "logistic_regression", "final: random_forest_tuned"]
    names = ["Majority-class baseline", "Logistic regression", "Tuned random forest at 0.5"]
    st.subheader("Holdout scores side by side")
    cols = st.columns(2, gap="medium")
    for col, (metric, key) in zip(cols, (("PR-AUC", "holdout_average_precision"),
                                         ("F1", "holdout_f1"))):
        vals = {e: [float(d[(d["experiment"] == e.upper()) & (d["model"] == m)][key].iloc[0])
                    for m in models] for e in paths.EXPERIMENTS}
        with col:
            st.plotly_chart(charts.holdout_a_vs_b(metric, names, vals["a"], vals["b"]),
                            config=charts.CONFIG, width="stretch")
    lr = {e: d[(d["experiment"] == e.upper()) & (d["model"] == "logistic_regression")]
          .iloc[0] for e in paths.EXPERIMENTS}
    dm = {e: d[(d["experiment"] == e.upper()) & (d["model"] == "dummy_majority")].iloc[0]
          for e in paths.EXPERIMENTS}
    ui.labelled("O", "B is harder for a straight boundary",
                f"Logistic regression reaches holdout PR-AUC "
                f"{fmt.num(lr['a']['holdout_average_precision'])} in A and "
                f"{fmt.num(lr['b']['holdout_average_precision'])} in B, while the tuned "
                "random forest is near 1 in both. My reading (not tested) is that B's labels "
                "depend more on thresholds and combinations of features, and less on smooth "
                "one-direction trends.")
    ui.labelled("O", "The majority-class baselines differ",
                f"In A most rows churned, so the baseline flags everyone (F1 "
                f"{fmt.num(dm['a']['holdout_f1'])}); in B most stayed, so it flags no one "
                f"(F1 {fmt.num(dm['b']['holdout_f1'])}). The same do-nothing model looks "
                "very different on the two files, another reason not to read one metric "
                "alone.")
    ui.source_line(*t.sources)


def _compare_checks() -> None:
    perm = {e: perf.checks(e)["permutation"] for e in paths.EXPERIMENTS}
    gaps = {e: perf.train_val_gaps(e).data for e in paths.EXPERIMENTS}
    st.subheader("Checks in both experiments")
    st.dataframe(pd.DataFrame({
        "Check": ["Shuffled-label refit: validation ROC-AUC",
                  "Shuffled-label refit: validation PR-AUC",
                  "Churn rate in the training portion",
                  "Largest training − validation F1 gap"],
        **{paths.EXPERIMENTS[e]["label"]: [
            fmt.num(perm[e]["val_roc_auc_mean"]), fmt.num(perm[e]["val_average_precision_mean"]),
            fmt.num(perm[e]["churn_rate"]), f"{float(gaps[e]['gap_f1'].max()):.4f}"]
           for e in paths.EXPERIMENTS},
    }), hide_index=True, width="stretch")
    st.caption("Each column comes from its own experiment's files.")
    ui.source_line(*(perf.checks(e)["sources"][0] for e in paths.EXPERIMENTS),
                   perf.train_val_gaps("a").sources[0].split(" (")[0])


def _compare_thresholds() -> None:
    s = {e: perf.setup(e) for e in paths.EXPERIMENTS}
    st.subheader("Same model, different thresholds")
    same = s["a"]["tuned_params"] == s["b"]["tuned_params"]
    ui.labelled("O", "Both experiments chose a tuned random forest"
                + (" with the same settings" if same else ", with different settings"),
                f"The thresholds differ: {s['a']['threshold']:g} in A and "
                f"{s['b']['threshold']:g} in B, each the highest out-of-fold F1 in its own "
                "file. Neither threshold is based on costs.")
    ui.labelled("H", "My working explanation: the two files were labelled differently",
                "The same kind of model fits both files almost perfectly, yet the files "
                "differ in how hard they are for a linear model, and Phase 4 found the two "
                "models rely on different features. That fits two separate labelling "
                "processes. I haven't tested this.")
    nav.link(paths.COMPARE)


def _compare() -> None:
    st.markdown(f"#### {VIEWS['compare']}")
    ui.notice(NOT_VALIDATION)
    _compare_cards()
    ui.guarded(_compare_scores)
    ui.guarded(_compare_checks)
    ui.guarded(_compare_thresholds)


# =========================================================================== page

def _selector() -> str:
    current = st.query_params.get("exp", "a")
    if current not in VIEWS:
        current = "a"
    choice = st.segmented_control("Choose what to look at", list(VIEWS),
                                  format_func=VIEWS.get, default=current,
                                  key="mp_view", selection_mode="single")
    if choice is None:
        choice = current
    if st.query_params.get("exp") != choice:
        st.query_params["exp"] = choice
    return choice


def render() -> None:
    ui.page_header(TITLE, "")
    st.markdown(f'<p class="cip-lead">{PURPOSE}</p>', unsafe_allow_html=True)
    st.caption("Each claim carries its evidence label: O observed, S statistical, "
               "H hypothesis (hover over a label for its meaning). Every number is read "
               "from a saved Phase 3 output, named under each block.")
    view = _selector()
    if view == "compare":
        _compare()
    else:
        _experiment(view)
