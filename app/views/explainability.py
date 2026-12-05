"""Model Explainability (step 6.6).

What each experiment's final model learned, read from the saved Phase 4 outputs: which
features it relies on, how its predictions change across a feature's values, which
features it combines, where the average picture hides very different rows, and how the
explanations were produced and checked.

One experiment at a time: the selector shows Experiment A or Experiment B in six tabs.
"Compare A and B" puts only a few summaries side by side, each labelled with its own
experiment; nothing is pooled and B is not a validation of A.

Every number comes from `core/explain.py`, which reads the saved outputs and cross-checks
them. SHAP is not rerun and no model is loaded. Each block reads its numbers first, so a
missing or contradicted file replaces only that block with a "not available" panel.

Privacy: the 25 Stage 3 cases and their waterfall plots are not shown. Each waterfall
prints one customer's full set of feature values, which the step 6.6 brief rules out.
Tables built from saved summaries leave out any group of fewer than
`explain.MIN_GROUP_ROWS` rows.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.core import explain, paths
from app.ui import charts, fmt, nav
from app.ui import components as ui

TITLE = "Model Explainability"

PURPOSE = ("What each churn model learned from its own file: which features it relies on, "
           "how its predictions move with them, and where that average picture breaks "
           "down.")

VIEWS = {"a": "Experiment A (training file)",
         "b": "Experiment B (testing file)",
         "compare": "Compare A and B"}
TABS = ("Global importance", "Feature effects", "Interactions", "PDP and ICE",
        "Individual explanations", "Method and limitations")

NOT_VALIDATION = ("Experiment B is not a validation of Experiment A. Each model was trained "
                  "and explained inside its own file, on 2,000 rows of its own holdout. A "
                  "pattern found in one experiment is never confirmed or rejected by the "
                  "other.")
NOT_CAUSAL = ("Everything on this page describes how the model's predictions respond to its "
              "inputs. It does not show that changing a feature would change whether a "
              "customer churns.")

TOP_PAIRS = 12      # pairs shown in the interaction chart


def _exp_name(exp: str) -> str:
    e = paths.EXPERIMENTS[exp]
    return f"{e['label']} ({e['source']})"


def _reading(shows: str, not_shows: str) -> None:
    """The two-line note under every major chart."""
    st.markdown(f"**What this shows:** {shows}  \n**What it doesn't establish:** {not_shows}")


def _figure(artefact_id: str, exp: str, title: str, how_to_read: str, alt: str) -> None:
    """A saved figure; some exist for Experiment A only and are stored without the
    experiment folder in their registry path."""
    per_exp = paths.REGISTRY[artefact_id].per_experiment
    ui.figure_frame(artefact_id, exp if per_exp else None, title, how_to_read, alt)


def _chart(fig) -> None:
    st.plotly_chart(fig, config=charts.CONFIG, width="stretch")


def _feature_picker(label: str, options: list[str], key: str, default: str) -> str:
    choice = st.segmented_control(label, options, default=default, key=key,
                                  selection_mode="single")
    return choice or default


# =========================================================================== 1. global

def _importance(exp: str) -> None:
    t, rho = explain.importance(exp)
    d = t.data
    st.subheader("Which features the model relies on most")
    _chart(charts.shap_importance(exp, list(d["feature"]), list(d["mean_abs_shap"]),
                                  list(d["ci_low"]), list(d["ci_high"])))
    _reading("For each feature, the average size of its SHAP value over 2,000 holdout rows: "
             "how far, on average, it moves a prediction away from the model's base value, "
             "in either direction. The whiskers are bootstrap 95% intervals.",
             "Which way the feature pushes, or whether it matters for customers outside "
             "this file. A large value means the model uses the feature a lot, not that the "
             "feature has any effect on churn.")
    top = d.head(3)
    ui.labelled("M", f"Top three: {fmt.listing(top['feature'])}",
                "Mean |SHAP| " + ", ".join(fmt.num(v) for v in top["mean_abs_shap"])
                + f". Together they account for {fmt.pct(top['share_of_total'].sum(), 0)} of "
                "the total.")
    stable = d[d["share_resamples_same_rank"] >= 0.95]
    ui.labelled("S", "How stable the ranking is",
                f"In 1,000 bootstrap resamples, {len(stable)} of 10 features kept the same "
                "rank at least 95% of the time. Where the rank range below spans more than "
                "one place, neighbouring features are too close to order with confidence.")
    table = pd.DataFrame({
        "Rank": d["rank"].astype(int),
        "Feature": d["feature"],
        "Mean |SHAP|": [fmt.num(v, 4) for v in d["mean_abs_shap"]],
        "95% CI": [f"{lo:.4f} – {hi:.4f}" for lo, hi in zip(d["ci_low"], d["ci_high"])],
        "Rank range (95%)": [f"{int(a)}" if a == b else f"{int(a)}–{int(b)}"
                             for a, b in zip(d["rank_ci_low"], d["rank_ci_high"])],
        "Same rank in resamples": [fmt.pct(v, 1) for v in d["share_resamples_same_rank"]],
        "Share of total": [fmt.pct(v, 1) for v in d["share_of_total"]],
        "Permutation rank (Phase 3)": d["permutation_rank"].astype(int),
    })
    st.dataframe(table, hide_index=True, width="stretch")
    ui.labelled("M", "SHAP and permutation importance broadly agree",
                f"The Spearman rank correlation between the two orderings is {fmt.num(rho)}. "
                "Permutation importance (Phase 3) measures how much holdout PR-AUC drops "
                "when one feature is shuffled; SHAP measures how much the feature moves "
                "each prediction. They answer different questions, so close agreement is "
                "useful but not required.")
    ui.source_line(*t.sources)


def _signed(exp: str) -> None:
    t, _ = explain.importance(exp)
    d = t.data
    st.subheader("Size versus direction")
    st.markdown(
        "Mean |SHAP| (above) averages the **size** of each feature's contribution, ignoring "
        "its sign. The signed mean SHAP below keeps the sign, so pushes toward churn and "
        "away from it cancel out. A feature can have a large mean |SHAP| and a signed mean "
        "near zero: it matters a lot for individual rows, but in opposite directions for "
        "different rows.")
    _chart(charts.signed_levels(exp, list(d["feature"]), list(d["mean_shap"]),
                                "signed mean SHAP per feature"))
    _reading("The average signed SHAP value of each feature over the same 2,000 rows. The "
             "signed values add up to the gap between the sample's mean prediction and the "
             "base value.",
             "That a feature is 'good' or 'bad' for churn. A signed mean near zero can hide "
             "large pushes in both directions.")
    ui.source_line(t.sources[0])


def _levels(exp: str) -> None:
    t = explain.category_levels(exp)
    d = t.data
    st.subheader("Category features, level by level")
    st.markdown(
        "The model sees each category as several yes/no columns (one-hot encoding). Their "
        "SHAP values were added up per row, so each category gets one contribution. Below, "
        "that contribution is averaged within each level.")
    labels = [f"{f}: {lv}" for f, lv in zip(d["feature"], d["level"])]
    _chart(charts.signed_levels(exp, labels, list(d["mean_shap"]),
                                "mean SHAP per category level"))
    _reading("For rows at each level, the average grouped SHAP value of that category, "
             "with the number of rows in the table below. Each category's level averages, "
             "weighted by rows, add back to its signed mean above (checked).",
             "How customers at one level differ from customers at another. It describes "
             "what the model does with the level, on this sample.")
    st.dataframe(pd.DataFrame({
        "Feature": d["feature"], "Level": d["level"], "Rows": d["rows"].map(fmt.count),
        "Mean SHAP": [fmt.signed(v, 4) for v in d["mean_shap"]],
        "Rows pushed toward churn": [fmt.pct(v, 1) for v in d["share_positive"]],
    }), hide_index=True, width="stretch")
    ui.source_line(*t.sources)


def _beeswarm(exp: str) -> None:
    ui.figure_frame("explain.fig.beeswarm", exp, "Every row's SHAP values (saved beeswarm)",
                    "Each dot is one of the 2,000 sample rows; its colour shows whether the "
                    "row's value is low or high (for categories, which level it has). Dots "
                    "right of zero push the prediction toward churn. The plot shows spread "
                    "and direction, not cause.",
                    "SHAP beeswarm plot, one row per feature in importance order.")


def _global_tab(exp: str) -> None:
    ui.guarded(_importance, exp)
    ui.guarded(_signed, exp)
    ui.guarded(_levels, exp)
    _beeswarm(exp)


# =========================================================================== 2. dependence

def _dependence(exp: str, feature: str) -> None:
    colour = explain.colour_feature(exp, feature)
    ui.figure_frame(f"explain.fig.dependence.{paths.feature_slug(feature)}", exp,
                    f"SHAP dependence: {feature} (saved figure)",
                    f"Each dot is one sample row: its {feature} value across, its SHAP value "
                    f"for {feature} up. Colour shows {colour['colour']}, picked because it "
                    f"explains the most within-value spread "
                    f"({fmt.pct(colour['explained'], 1)}); that choice is a heuristic, not a "
                    "test of an interaction.",
                    f"Scatter of {feature} against its SHAP value, coloured by "
                    f"{colour['colour']}.")


def _by_value(exp: str, feature: str) -> None:
    t = explain.by_value(exp, feature)
    d = t.data
    kept = d[d["rows"] >= explain.MIN_GROUP_ROWS]
    dropped = len(d) - len(kept)
    categorical = feature in explain.CATEGORICAL
    step = None
    if not categorical:
        st_ = explain.steps(exp).data.set_index("feature")
        if feature in st_.index:
            r = st_.loc[feature]
            mid = (float(r["shap_from"]) + float(r["shap_to"])) / 2
            step = (mid, f"{float(r['shap_from']):g} → {float(r['shap_to']):g}")
    x = list(kept["value"]) if categorical else [float(v) for v in kept["value"]]
    _chart(charts.shap_by_value(exp, feature, x, list(kept["mean_shap"]),
                                [int(v) for v in kept["rows"]], step, categorical))
    note = (f" {dropped} value{'s' if dropped != 1 else ''} with fewer than "
            f"{explain.MIN_GROUP_ROWS} rows {'are' if dropped != 1 else 'is'} left out."
            if dropped else "")
    bins = " Total Spend is grouped into 40 bins." if feature == "Total Spend" else ""
    _reading("The average SHAP value of the feature at each of its values, so the shape of "
             "the dependence plot above is easier to read. Larger markers mean more rows."
             + bins + note,
             "What would happen to a customer whose value changed. The rows at two values "
             "differ in their other features too.")
    ui.source_line(*t.sources)


def _steps(exp: str) -> None:
    t = explain.steps(exp)
    d = t.data
    st.subheader("Where the model's response jumps")
    st.markdown(
        "For each numeric feature, the pair of neighbouring values where the mean SHAP "
        "changes most. Phase 2 found churn-rate jumps in the same file before any model "
        "was trained; the last columns show whether the model's largest step and the "
        "partial dependence step fall in the same place.")
    has_p2 = d["phase2_step"].notna() if "phase2_step" in d else pd.Series(False, d.index)
    table = pd.DataFrame({
        "Feature": d["feature"],
        "Largest SHAP step": [f"{a:g} → {b:g}" for a, b in zip(d["shap_from"], d["shap_to"])],
        "Step size": [fmt.signed(v, 3) for v in d["shap_step"]],
        "Phase 2 churn-rate step": [s if ok else "—" for s, ok in zip(d.get("phase2_step"),
                                                                      has_p2)],
        "Phase 2 jump (95% CI)": [
            f"{fmt.signed(j, 3)} ({lo:+.3f} to {hi:+.3f})" if ok else "—"
            for j, lo, hi, ok in zip(d.get("phase2_jump"), d.get("phase2_ci_low"),
                                     d.get("phase2_ci_high"), has_p2)],
        "Same place (SHAP / PDP)": [
            ("yes" if s else "no") + " / " + ("yes" if p else "no") if ok else "not compared"
            for s, p, ok in zip(d.get("shap_matches"), d.get("pdp_matches"), has_p2)],
    })
    st.dataframe(table, hide_index=True, width="stretch")
    same = d[has_p2 & d.get("shap_matches", False).fillna(False).astype(bool)]
    ui.labelled("M", f"{len(same)} of {int(has_p2.sum())} step locations match Phase 2",
                "Where they match, the model has picked up the same thresholds that are "
                "visible in the raw churn rates. Total Spend was binned in Phase 2, so it "
                "isn't compared.")
    ui.labelled("H", "Why steps rather than slopes",
                "A random forest splits on thresholds, so a sharp change is what it does "
                "naturally. My reading (not tested) is that the labels in this file were set "
                "by thresholds too. A step in the model is not evidence that customers "
                "behave differently on either side of it.")
    ui.source_line(*t.sources)


def _age_support_calls() -> None:
    ph = explain.posthoc_age_support_calls()
    sp = explain.suspected_pairs().data.set_index("pair").loc["Age x Support Calls"]
    st.subheader("Age × Support Calls (Experiment A)")
    _figure("explain.fig.dependence_age_by_support_calls", "a",
                    "Age dependence, split by Support Calls (saved figure)",
                    "Each panel holds the rows with one number of support calls. Red dashed "
                    "line: the Phase 2 rule boundary (Age = 10 × Support Calls); dotted "
                    "line: Age 50 → 51. The size and pattern of the Age contribution differ "
                    "from panel to panel, which is what an interaction looks like in the "
                    "model.",
                    "SHAP dependence of Age, one panel per Support Calls group.")
    ui.labelled("M", "The model's strongest pair in A",
                f"Age × Support Calls ranks first of 45 pairs (mean |interaction| "
                f"{fmt.num(sp['mean_abs_interaction'], 4)}, 95% CI "
                f"{sp['ci_low']:.4f}–{sp['ci_high']:.4f}).")
    d = ph.data
    shown = d[d["rows"] >= explain.MIN_GROUP_ROWS]
    hidden = int((d["rows"] < explain.MIN_GROUP_ROWS).sum())
    st.dataframe(pd.DataFrame({
        "Support Calls": shown["support_calls_band"],
        "Age below 10 × Support Calls": shown["age_below_10x_support_calls"]
        .map({True: "yes", False: "no"}),
        "Rows": shown["rows"].map(fmt.count),
        "Mean pair interaction": [fmt.signed(v, 3) for v in shown["mean_pair_interaction"]],
        "95% CI": [f"{lo:+.3f} to {hi:+.3f}" for lo, hi in zip(shown["ci_low"],
                                                                shown["ci_high"])],
    }), hide_index=True, width="stretch")
    in_cell = d[d["age_below_10x_support_calls"].astype(bool)]
    parts = " and ".join(f"{fmt.count(r)} rows with {b.removeprefix('SC ')} calls"
                         for b, r in zip(in_cell["support_calls_band"], in_cell["rows"]))
    ui.labelled("H", "Post hoc: the rule cell splits in two",
                f"The Phase 2 rule cell (Support Calls ≥ 2 and Age < 10 × Support Calls) "
                f"holds {fmt.count(int(sp['rule_cell_rows']))} sample rows: {parts}. The "
                "interaction pushes toward churn in the first group and away from it in the "
                "second, so the average over the whole cell is slightly negative. This split "
                "was chosen after looking at the results, so it is a lead to check, not a "
                "finding."
                + (f" One band with fewer than {explain.MIN_GROUP_ROWS} rows is not shown."
                   if hidden == 1 else
                   f" {hidden} bands with fewer than {explain.MIN_GROUP_ROWS} rows are not "
                   "shown." if hidden else ""))
    ui.source_line(*ph.sources, *explain.suspected_pairs().sources)


def _effects_tab(exp: str) -> None:
    st.markdown("Pick a feature to see how the model's contribution for it changes across "
                "its values. These are " + _exp_name(exp) + " patterns only.")
    top = explain.importance(exp)[0].data["feature"].iloc[0]
    feature = _feature_picker("Feature", list(paths.FEATURES), f"me_dep_{exp}", top)
    ui.guarded(_dependence, exp, feature)
    ui.guarded(_by_value, exp, feature)
    ui.guarded(_steps, exp)
    if exp == "a":
        ui.guarded(_age_support_calls)
    else:
        st.caption("The Phase 2 pair rules, including Age × Support Calls, were found in "
                   "the training file and belong to Experiment A. They are not applied to "
                   "B. B's own strongest pairs are under Interactions.")


# =========================================================================== 3. interactions

def _interaction_overview(exp: str) -> None:
    i = explain.interactions(exp)
    c = i["counts"]
    st.subheader("Which features the model combines")
    st.markdown(
        "A SHAP interaction value splits each feature's contribution into a part that "
        "depends on that feature alone and parts that depend on it together with each "
        "other feature. For each of the 45 pairs, the mean |interaction| says how much the "
        "model's output for the pair is more (or less) than the two features' separate "
        "effects.")
    cols = st.columns(3)
    for col, (k, desc) in zip(cols, (
            ("clear", "lower 95% CI bound ≥ 0.01"),
            ("weak", "lower bound ≥ 0.002"),
            ("negligible", "lower bound below 0.002"))):
        with col:
            ui.stat(k.capitalize(), f"{c[k]} of 45", desc)
    st.caption("The labels were fixed before the results were seen (Stage 4): they use "
               "the lower bound of each pair's bootstrap 95% interval for mean |pair "
               "interaction|, so a pair counts as clear only if even its low estimate is at "
               "least 0.01 on the probability scale. 'Negligible' means too small to "
               "separate from zero at this sample size, not proof of no interaction.")
    d = i["data"].head(TOP_PAIRS)
    _chart(charts.interaction_pairs(exp, list(d["pair"]), list(d["mean_abs_interaction"]),
                                    list(d["ci_low"]), list(d["ci_high"]),
                                    list(d["strength"])))
    _reading(f"The {TOP_PAIRS} pairs with the largest mean |interaction|, with bootstrap 95% "
             "intervals, coloured by the pre-set label.",
             "That the two features act together among customers. It shows how this model "
             "combines them; a different model trained on the same data could split the "
             "work differently.")
    top = i["data"].iloc[0]
    ui.labelled("M", f"Strongest pair: {top['pair']}",
                f"Mean |interaction| {fmt.num(top['mean_abs_interaction'], 4)} (95% CI "
                f"{top['ci_low']:.4f}–{top['ci_high']:.4f}); it ranked first in "
                f"{fmt.pct(top['share_resamples_same_rank'], 1)} of resamples.")
    ui.source_line(*i["sources"])


def _interaction_heatmap(exp: str) -> None:
    ui.figure_frame("explain.fig.interaction_heatmap", exp,
                    "All 45 pairs at once (saved heatmap)",
                    "Each cell is a pair's mean |pair total interaction| (twice its SHAP "
                    "interaction value); darker means larger. The grey diagonal shows each "
                    "feature's own main effect, which is not on the colour scale. Only one "
                    "half is drawn because the matrix is symmetric.",
                    "Heatmap of mean absolute SHAP interaction values for every feature pair.")


def _interaction_share(exp: str) -> None:
    t = explain.interaction_by_feature(exp)
    d = t.data
    st.subheader("How much of each feature's effect comes through pairs")
    _chart(charts.interaction_share(exp, list(d["feature"]), list(d["interaction_share"])))
    _reading("For each feature, the share of its SHAP contribution that sits in pair terms "
             "rather than in its own main effect.",
             "Importance. A feature with a high share can still matter little overall; "
             "compare with its mean |SHAP| under Global importance.")
    ui.source_line(*t.sources)


def _sign_pattern(exp: str) -> None:
    t = explain.sign_pattern(exp)
    d = t.data
    with st.expander("How the strongest pairs behave row by row"):
        st.markdown(
            "For each of the strongest pairs, the sample rows are split by whether the two "
            "features push the same way. 'Opposes the shared push' means that when both "
            "push toward churn (or both away), the interaction pulls back, the way a "
            "probability that can't pass 0 or 1 has to flatten out.")
        st.dataframe(pd.DataFrame({
            "Pair": d["pair"],
            "Both push up: rows": d["both_push_up_rows"].map(fmt.count),
            "Both push down: rows": d["both_push_down_rows"].map(fmt.count),
            "Opposite ways: rows": d["push_opposite_ways_rows"].map(fmt.count),
            "Pattern": d["pattern"],
        }), hide_index=True, width="stretch")
        ui.source_line(*t.sources)


def _phase2_rules() -> None:
    t = explain.suspected_pairs()
    d = t.data
    st.subheader("Phase 2 pair rules against the model (Experiment A)")
    st.markdown(
        "Phase 2 explored the training file and wrote down four pair rules: places where the "
        "churn rate for a combination looked different from what either feature alone "
        "suggested. Phase 4 then asked whether the model's interaction values agree. This is "
        "a comparison between an exploratory finding and a model, both from the same file.")
    st.dataframe(pd.DataFrame({
        "Pair": d["pair"], "Phase 2 rule": d["phase2_rule"],
        "Rank of 45": d["rank_of_45"].astype(int), "Strength": d["strength"],
        "Rows in rule cell": d["rule_cell_rows"].map(fmt.count),
        "Mean interaction in cell (95% CI)": [
            f"{fmt.signed(m, 3)} ({lo:+.3f} to {hi:+.3f})"
            for m, lo, hi in zip(d["rule_cell_mean_interaction"], d["rule_cell_ci_low"],
                                 d["rule_cell_ci_high"])],
        "Reading": d["evidence"],
    }), hide_index=True, width="stretch")
    toward = d[d["rule_cell_ci_low"] > 0]
    ui.labelled("M", f"{len(toward)} of {len(d)} rules line up with the model",
                "In those rule cells the pair interaction pushes toward churn, with the whole "
                "interval above zero. For Age × Support Calls the pair is the model's "
                "strongest, but inside the rule cell it pushes slightly away from churn; "
                "the post-hoc split under Feature effects shows why.")
    ui.labelled("H", "Caveats",
                "The rules were found by looking at the same file the model was trained on, "
                "so agreement is expected rather than independent support. The rule cells "
                "are small for two of the rules (rows in the table). And the comparison "
                "checks the model, not customers: neither source shows that the combination "
                "affects churn.")
    ui.source_line(*t.sources)


def _interactions_tab(exp: str) -> None:
    ui.guarded(_interaction_overview, exp)
    _interaction_heatmap(exp)
    ui.guarded(_interaction_share, exp)
    ui.guarded(_sign_pattern, exp)
    if exp == "a":
        ui.guarded(_phase2_rules)
    else:
        st.caption("The Phase 2 pair rules come from the training file (Experiment A) and are "
                   "not tested on B.")
    ui.labelled("M", "Limits of these interaction values",
                "They come from path-dependent TreeSHAP only (interventional interaction "
                "values were not computed). Each pair total is split evenly between the two "
                "features. Category pairs add up the one-hot columns, so they include terms "
                "between levels of the same category.")


# =========================================================================== 4. PDP / ICE

def _pdp_overview(exp: str) -> None:
    t = explain.pdp_summary(exp)
    d = t.data
    st.subheader("Average effect versus row-by-row effect")
    st.markdown(
        "A partial dependence plot (PDP) sets one feature to each value in turn for every "
        "sample row, keeps everything else as it is, and averages the model's predictions. "
        "Individual conditional expectation (ICE) keeps each row's own curve. Below, at each "
        "feature's largest PDP step, the rows are split by how their own prediction "
        "changes.")
    labels = [f"{f} ({a} → {b})" for f, a, b in zip(d["feature"], d["jump_from"], d["jump_to"])]
    _chart(charts.pdp_row_shares(exp, labels, list(d["share_rows_unaffected"]),
                                 list(d["share_rows_same_direction"]),
                                 list(d["share_rows_opposite_direction"])))
    _reading("At the step where the average curve moves most, the share of rows whose own "
             "prediction barely moves (less than 0.01), moves with the average, or moves "
             "against it.",
             "That changing the feature would change anything for a real customer. These "
             "are the model's responses to edited rows.")
    flagged = int(d["pdp_conceals_variation"].astype(bool).sum())
    ui.labelled("M", f"The average hides large differences for {flagged} of {len(d)} features",
                "A feature is flagged when the spread of the rows' own changes (standard "
                "deviation) is larger than the PDP step itself. That is true for every "
                "feature here: the average step is a blend of rows that jump a lot and rows "
                "that don't move.")
    st.dataframe(pd.DataFrame({
        "Feature": d["feature"],
        "PDP step": labels,
        "Average change": [fmt.signed(v, 3) for v in d["pdp_jump"]],
        "Spread of row changes (SD)": [fmt.num(v, 3) for v in d["row_change_sd"]],
        "Rows unaffected": [fmt.pct(v, 1) for v in d["share_rows_unaffected"]],
        "Rows moving with it": [fmt.pct(v, 1) for v in d["share_rows_same_direction"]],
        "Rows moving against it": [fmt.pct(v, 1) for v in d["share_rows_opposite_direction"]],
    }), hide_index=True, width="stretch")
    ui.source_line(*t.sources)


def _pdp_highlight(exp: str) -> None:
    d = explain.pdp_summary(exp).data.set_index("feature")
    feature = "Age" if exp == "a" else "Payment Delay"
    r = d.loc[feature]
    step = f"{r['jump_from']} → {r['jump_to']}"
    st.subheader(f"{feature} {step}: one average, two groups of rows")
    ui.labelled("M", f"Average change {fmt.signed(r['pdp_jump'], 3)}",
                f"Moving every row's {feature} from {r['jump_from']} to {r['jump_to']} raises "
                f"the average predicted churn probability by {fmt.num(r['pdp_jump'], 3)}. But "
                f"{fmt.pct(r['share_rows_unaffected'], 1)} of rows barely move, "
                f"{fmt.pct(r['share_rows_same_direction'], 1)} move with the average and "
                f"{fmt.pct(r['share_rows_opposite_direction'], 1)} move against it. The "
                f"median row changes by {fmt.signed(r['row_change_median'], 3)}; the "
                f"90th-percentile row by {fmt.signed(r['row_change_p90'], 3)}.")
    st.caption(f"{fmt.pct(r['share_rows_over_twice_jump'], 1)} of rows change by more than "
               "twice the average, so the average step describes few rows well. Which rows "
               "jump depends on their other features; the saved ICE figure below splits them "
               "by " + str(r["ice_groups"]) + ".")


def _pdp_feature(exp: str, feature: str) -> None:
    t, small = explain.pdp_curves(exp, feature)
    d = t.data
    categorical = feature in explain.CATEGORICAL
    thr = explain.crossing(exp)["threshold"]
    curves = []
    for g in ["all rows"] + sorted(x for x in d["group"].unique() if x != "all rows"):
        part = d[d["group"] == g]
        x = list(part["value"]) if categorical else [float(v) for v in part["value"]]
        name = g if g == "all rows" else f"{g} ({fmt.count(int(part['rows'].iloc[0]))} rows)"
        curves.append((name, x, list(part["mean_predicted_probability"])))
    _chart(charts.pdp_curves(exp, feature, curves, thr, categorical))
    note = (f" Groups with fewer than {explain.MIN_GROUP_ROWS} rows are left out "
            f"({len(small)})." if small else "")
    _reading("The average prediction as this feature is set to each value (dotted dark "
             "line), and "
             "the same average within groups of a partner feature (thinner lines). The "
             "dashed line is the experiment's tuned threshold." + note,
             "The effect of changing the feature for any one row; the group curves "
             "already differ, and single rows differ more (see the ICE figure).")
    ui.source_line(*t.sources)
    _figure(f"explain.fig.pdp_ice.{paths.feature_slug(feature)}", exp,
                    f"PDP and ICE: {feature} (saved figure)",
                    "Left: 200 of the 2,000 rows drawn as thin lines (ICE), coloured by "
                    "partner group, with the PDP over all rows in black. Right: the PDP "
                    "within each group. Where the thin lines split into bundles, the "
                    "average describes almost none of them.",
                    f"Partial dependence and ICE curves for {feature}.")


def _pdp_tab(exp: str) -> None:
    ui.guarded(_pdp_overview, exp)
    ui.guarded(_pdp_highlight, exp)
    try:
        options = list(explain.pdp_summary(exp).data["feature"])
    except explain.facts.FactError:
        options = []
    if options:
        st.subheader("One feature at a time")
        default = "Age" if exp == "a" else "Payment Delay"
        feature = _feature_picker("Feature", options, f"me_pdp_{exp}", default)
        ui.guarded(_pdp_feature, exp, feature)
    if exp == "b":
        st.caption("Last Interaction and Subscription Type have almost no SHAP importance in "
                   "B, so Stage 4 did not compute their PDP.")
    ui.figure_frame("explain.fig.pdp_ice_heterogeneity", exp,
                    "How much the rows disagree, feature by feature (saved figure)",
                    "For each feature: the PDP's change at its largest step (diamond), the "
                    "median row's own change (circle) and the 10th–90th percentile band of "
                    "the rows' changes. A wide band, or a median far from the diamond, means "
                    "the average hides how differently rows respond.",
                    "Summary of PDP step against the spread of ICE changes.")
    ui.labelled("M", "Limits of changing one feature at a time",
                "Each curve edits one feature and holds the other nine where they are. That "
                "creates combinations that may not occur in the file (for example a long "
                "tenure with a very low total spend), and the model's output there is an "
                "extrapolation. Features that move together in the data are pulled apart. "
                "Numeric grids use whole values, so a step is located to the nearest unit. "
                "None of this describes what a customer would do.")


# =========================================================================== 5. individual

def _how_to_read(exp: str) -> None:
    m = explain.method(exp)
    st.subheader("How a single prediction is explained")
    st.markdown(
        f"For any one row, SHAP starts from the base value, the model's average prediction "
        f"over the background rows ({fmt.num(m['base_path'], 4)} in this experiment), and "
        "adds one contribution per feature. The contributions add up exactly to that row's "
        "predicted churn probability. A waterfall plot draws this as a chain of bars from "
        "the base value to the prediction.")
    ui.labelled("M", "The sums were checked",
                f"Base value plus contributions matched the model's prediction to within "
                f"{m['additivity']['path_dependent_grouped']} for every sample row (tolerance "
                f"{m['additivity']['tolerance']}).")
    ui.source_line(m["sources"][0])


def _cases(exp: str) -> None:
    c = explain.cases_overview(exp)
    st.subheader("Worked examples are kept internal")
    ui.notice("Stage 3 drew waterfall plots for a small set of holdout rows. Each one prints "
              "the full set of one customer's feature values, so they are not shown on this "
              "public page, and neither are the cases' values or predictions. The app uses "
              "them only as internal reference checks.")
    kinds = ", ".join(f"{fmt.count(v)} {k}" for k, v in c["counts"].items())
    st.caption(f"Cases drawn in this experiment: {kinds} ({c['total']} in all). Their "
               f"additivity error was at most {c['additivity']}.")
    ui.source_line(*c["sources"])


ERROR_NOTES = {
    "a": ("Stage 3 found that A's false negatives all fall under one of the two rarest "
          "Phase 2 pair rules (Tenure with Usage Frequency, or a Basic plan with short "
          "Tenure), which are also A's weakest rule-based interactions. Its false "
          "positives all come from the Total Spend split described below."),
    "b": ("Stage 3 found that none of B's errors at its threshold was a confident mistake: "
          "each sat close to the threshold, and the same feature (Usage Frequency) gave "
          "the largest push toward churn in all of them."),
}


def _errors(exp: str) -> None:
    st.subheader("False positives and false negatives")
    st.markdown(
        "A **false positive** is a row the model flags as churn that stayed; a **false "
        "negative** is a churner the model let through. For an error, the waterfall shows "
        "which features carried the prediction across the threshold, or failed to. The "
        "explanation is of the mistake the model made, not of the customer.")
    ui.labelled("M", "What the Stage 3 errors had in common", ERROR_NOTES[exp])
    ui.labelled("H", "My reading of the errors",
                "With near-perfect holdout scores, the few errors are rows whose label "
                "doesn't follow the pattern the rest of the file follows. I can't tell from "
                "SHAP whether that is noise in the label or a pattern the model missed.")
    ui.source_line("reports/explainability/stage5_comparative_report.md (section 8)")
    nav.link(paths.PERFORMANCE)


def _crossing(exp: str) -> None:
    c = explain.crossing(exp)
    d = c["data"]
    st.subheader("How close the predictions are to the threshold")
    st.markdown(
        f"For every sample row, Stage 4 asked: can changing just one feature, within the "
        f"range seen in training, move this row's prediction to the other side of the "
        f"threshold ({c['threshold']:g})? The chart shows, for each feature, the share of "
        "each outcome group where it can.")
    groups = list(c["groups"])
    feats = list(dict.fromkeys(d["feature"]))
    series = []
    for g in groups:
        part = d[d["outcome_at_threshold"] == g].set_index("feature")
        series.append((f"{g} ({fmt.count(c['groups'][g])} rows)",
                       [float(part.loc[f, "share_can_cross"]) for f in feats]))
    _chart(charts.crossing_shares(exp, feats, series))
    _reading("For each correctly predicted group, how often a single-feature edit can flip "
             "the model's decision, and so how far from the threshold the predictions "
             "sit.",
             "That such a change is possible or likely for a customer. Many of the edits "
             "are large, and they ignore how features move together.")
    for g in groups:
        rows, none = c["no_single"][g]
        ui.labelled("M", f"{g[:1].upper() + g[1:]}: {fmt.count(none)} of {fmt.count(rows)} "
                         "rows can't be "
                         "flipped by any one feature",
                    f"That is {fmt.pct(none / rows, 1)} of the group.")
    if c["hidden"]:
        hidden = ", ".join(f"'{k}'" for k in c["hidden"])
        st.caption(f"Groups with fewer than {explain.MIN_GROUP_ROWS} rows in the sample are "
                   f"not shown ({hidden}).")
    ui.source_line(*c["sources"])


def _spend_500() -> None:
    s = explain.spend_near_500()
    h = s["holdout"]
    st.subheader("Total Spend around 500 (Experiment A)")
    ui.labelled("M", f"{s['splits']} of {s['trees']} trees split Total Spend at "
                     f"{s['split']:g}",
                "Almost every tree in the forest uses the same cut, just above 500.")
    ui.labelled("O", "Churn rates on each side, in A's holdout",
                f"Just below 500: {fmt.count(h['499_to_below_500']['churners'])} of "
                f"{fmt.count(h['499_to_below_500']['rows'])} rows churned. Exactly 500.00: "
                f"{fmt.count(h['exactly_500']['churners'])} of "
                f"{fmt.count(h['exactly_500']['rows'])}. Just above (to 501): "
                f"{fmt.count(h['above_500_to_501']['churners'])} of "
                f"{fmt.count(h['above_500_to_501']['rows'])}.")
    ui.labelled("H", "This fits some of A's false positives",
                "Rows at exactly 500.00 fall on the churn side of the split, where nearly "
                "all rows churned; a row there that stayed would be flagged. That is "
                "consistent with the false positives Stage 3 looked at, but I haven't tested "
                "it beyond those cases.")
    ui.source_line(*s["sources"])


def _individual_tab(exp: str) -> None:
    ui.guarded(_how_to_read, exp)
    ui.guarded(_cases, exp)
    _errors(exp)
    ui.guarded(_crossing, exp)
    if exp == "a":
        ui.guarded(_spend_500)


# =========================================================================== 6. method

def _methods(exp: str) -> None:
    m = explain.method(exp)
    d = m["data"]
    a = m["agreement"]
    st.subheader("Two ways to compute SHAP for trees")
    st.markdown(
        "**Path-dependent TreeSHAP** (used for everything on this page) follows the trees' "
        "own splits and uses the training rows that reached each branch to fill in "
        "missing features. It is exact for the model and fast, but when features move "
        "together it can share credit between them in ways that reflect the data, not just "
        "the model.  \n"
        f"**Interventional TreeSHAP** fills in missing features from a fixed background set "
        f"({fmt.count(m['settings']['n_background'])} training rows). It describes the model "
        "more directly but can evaluate combinations that don't occur in the data. Stage 2 "
        f"ran both on {fmt.count(a['rows'])} rows as a check.")
    _chart(charts.method_agreement(exp, list(d["feature"]), list(d["mean_abs_path_dependent"]),
                                   list(d["mean_abs_interventional"])))
    _reading("Mean |SHAP| for each feature under both methods, on the same rows.",
             "Which method is right. They answer slightly different questions.")
    flagged = list(a["features_with_substantial_disagreement"])
    crit = a["criteria"]
    ui.labelled("M", f"Rank correlation {fmt.num(a['spearman_rank_correlation'])}; "
                     f"{len(flagged)} feature{'s' if len(flagged) != 1 else ''} flagged",
                (f"The methods disagree substantially on {fmt.listing(flagged)}. "
                 if flagged else "No feature disagrees substantially. ")
                + f"A feature is flagged if its rank moves by at least "
                f"{crit['rank_shift_at_least']} places, its mean |SHAP| differs by more than "
                f"{fmt.pct(crit['relative_difference_above'], 0)}, or its row-level values "
                f"correlate below {crit['row_correlation_below']}. "
                + f"Same top three under both methods: {'yes' if a['same_top3'] else 'no'}. "
                f"The top feature is the same for {fmt.pct(a['share_rows_same_top_feature'], 1)} "
                "of rows.")
    ui.source_line(m["sources"][1], m["sources"][0])


def _checks(exp: str) -> None:
    m = explain.method(exp)
    st.subheader("Scale and checks")
    st.markdown(
        "SHAP values here are on the **probability scale**. For a random forest the "
        "explained output is the average of the trees' leaf churn fractions, which is the "
        "predicted probability itself, so a SHAP value of 0.10 means the feature moves "
        "that row's predicted churn probability by 10 percentage points from the base "
        f"value. The base value ({fmt.num(m['base_path'], 4)}) is close to the sample's "
        f"churn rate ({fmt.num(m['sample_churn_rate'], 4)}).")
    ic = m["interaction_checks"]
    st.dataframe(pd.DataFrame({
        "Check": ["Path-dependent: base + SHAP = prediction",
                  "Path-dependent, categories grouped",
                  "Interventional: base + SHAP = prediction",
                  "Interaction rows add up to SHAP values",
                  "Interactions + base = prediction",
                  "Interaction matrix symmetric",
                  "ICE at each row's own value = its prediction",
                  "Threshold check reproduces each row's prediction",
                  "Second run gives identical values"],
        "Largest error": [m["additivity"]["path_dependent_onehot"],
                          m["additivity"]["path_dependent_grouped"],
                          m["additivity"]["interventional_onehot"],
                          ic["rows_sum_to_shap_values"],
                          ic["total_plus_base_equals_prediction"], ic["symmetric"],
                          m["ice_gap"], m["crossing_gap"],
                          "identical" if m["repeat_identical"] else "differs"],
    }), hide_index=True, width="stretch")
    st.caption(f"Tolerance {m['additivity']['tolerance']}. Settings: seed "
               f"{m['settings']['seed']}, {fmt.count(m['settings']['n_explain'])} rows "
               f"from the {m['settings']['sample_from']}, "
               f"{fmt.count(m['settings']['n_bootstrap'])} bootstrap resamples.")
    ui.source_line(*m["sources"])


def _limitations() -> None:
    st.subheader("Known limitations")
    items = (
        ("Model, not customers",
         "SHAP, PDP and ICE explain this model's predictions. A different model fitted to "
         "the same file could explain the labels differently."),
        ("One sample",
         "Everything is computed on 2,000 holdout rows per experiment. Intervals cover "
         "resampling of those rows, not a different sample of customers."),
        ("Interaction values",
         "Only the path-dependent kind was computed. Each pair total is split evenly between "
         "the two features, and pairs that include a category add up its one-hot columns."),
        ("One-hot grouping",
         "Category SHAP values are the sum of their level columns. The sum is exact, but "
         "a level's own column also carries part of what the other levels mean."),
        ("Colour of the dependence plots",
         "The colour feature was picked by a heuristic (the one explaining most spread at "
         "each value). It points to a possible partner; it is not a test."),
        ("One feature at a time",
         "PDP, ICE and the threshold check edit one feature and hold the rest, which can "
         "create combinations the data doesn't contain."),
        ("Small groups",
         f"Groups with fewer than {explain.MIN_GROUP_ROWS} rows are not shown on this page."),
    )
    for title, body in items:
        ui.labelled("M", title, body)
    st.markdown("**How claims are labelled on this page.** O: counted directly in the data. "
                "S: a statistical estimate with its interval. M: describes the model. H: my "
                "hypothesis, not tested.")
    nav.link(paths.METHOD)


def _method_tab(exp: str) -> None:
    ui.guarded(_methods, exp)
    ui.guarded(_checks, exp)
    _limitations()


# =========================================================================== one experiment

def _experiment(exp: str) -> None:
    ui.experiment_heading(exp)
    st.caption(f"Everything in these tabs describes {_exp_name(exp)} only.")
    tabs = st.tabs(list(TABS))
    for tab, render in zip(tabs, (_global_tab, _effects_tab, _interactions_tab, _pdp_tab,
                                  _individual_tab, _method_tab)):
        with tab:
            render(exp)


# =========================================================================== compare A and B

def _compare_importance() -> None:
    t = explain.compare_importance()
    d = t.data
    a = d[d["experiment"] == paths.EXPERIMENTS["a"]["key"]].set_index("feature")
    b = d[d["experiment"] == paths.EXPERIMENTS["b"]["key"]].set_index("feature")
    order = list(a.sort_values("rank").index)
    st.subheader("What each model relies on")
    _chart(charts.importance_a_vs_b(order, [float(a.loc[f, "mean_abs_shap"]) for f in order],
                                    [float(b.loc[f, "mean_abs_shap"]) for f in order]))
    _reading("Mean |SHAP| per feature, each experiment's own model on 2,000 rows of its own "
             "holdout, in A's order.",
             "That one ordering is more correct. They are two models of two files.")
    ui.source_line(*t.sources)


def _compare_overview() -> None:
    o = explain.compare_overview()
    rho = o["rho"]
    st.subheader("How similar the explanations are")
    within = [k for k in rho if k.startswith("within")]
    across = [k for k in rho if k.startswith("across")]
    st.dataframe(pd.DataFrame({
        "Comparison": [k.split(": ", 1)[1] for k in within + across],
        "Where": [k.split(": ", 1)[0] for k in within + across],
        "Spearman ρ": [fmt.num(rho[k]) for k in within + across],
    }), hide_index=True, width="stretch")
    st.caption(f"Rank correlations over the {o['features']} features.")
    shap_across = rho["across files: Phase 4 mean |SHAP|, A vs B"]
    ui.labelled("O", "Consistent within each file, different between them",
                f"Within each experiment, Phase 2, Phase 3 and Phase 4 rank the features "
                f"almost the same way (ρ {min(rho[k] for k in within):.3f} to "
                f"{max(rho[k] for k in within):.3f}). Across the files, the SHAP orderings "
                f"barely agree (ρ {fmt.num(shap_across)}). Top three in A: "
                f"{fmt.listing(o['top3']['a'])}; in B: {fmt.listing(o['top3']['b'])}.")
    rows = []
    for exp in paths.EXPERIMENTS:
        s, c, tp = o["steps"][exp], o["interactions"][exp], o["top_pair"][exp]
        rows.append({"Experiment": paths.EXPERIMENTS[exp]["label"],
                     "SHAP steps matching Phase 2": f"{s['shap']} of {s['features']}",
                     "PDP steps matching Phase 2": f"{s['pdp']} of {s['features']}",
                     "Pairs clear / weak / negligible":
                         f"{c['clear']} / {c['weak']} / {c['negligible']}",
                     "Strongest pair": str(tp["pair"])})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Each row is read from its own experiment's files.")
    ui.source_line(*o["sources"])


def _compare_crossing() -> None:
    st.subheader("Which side of the threshold is harder to move")
    rows = []
    for exp in paths.EXPERIMENTS:
        c = explain.crossing(exp)
        for g, (n, none) in c["no_single"].items():
            rows.append({"Experiment": paths.EXPERIMENTS[exp]["label"], "Group": g,
                         "Rows": fmt.count(n), "No single feature flips it": fmt.count(none),
                         "Share": fmt.pct(none / n, 1)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    share = {(e, g): none / n for e in paths.EXPERIMENTS
             for g, (n, none) in explain.crossing(e)["no_single"].items()}
    churn, stay = "churner, predicted churn", "non-churner, predicted stay"
    ui.labelled("M", "The harder side differs",
                f"In A, {fmt.pct(share[('a', churn)], 1)} of correctly predicted churners "
                f"can't be moved back by one feature, against "
                f"{fmt.pct(share[('a', stay)], 1)} of predicted stayers. In B it is the "
                f"stayers that resist more ({fmt.pct(share[('b', stay)], 1)} against "
                f"{fmt.pct(share[('b', churn)], 1)}). Each experiment uses its own threshold "
                "and sample, so this describes the two models, not one compared with the "
                "other.")
    ui.labelled("H", "My working explanation",
                "The two files look as if they were labelled by different processes, which "
                "would explain why the models rely on different features. I haven't tested "
                "this.")
    nav.link(paths.COMPARE)


def _compare() -> None:
    st.markdown(f"#### {VIEWS['compare']}")
    ui.notice(NOT_VALIDATION)
    ui.guarded(_compare_importance)
    ui.guarded(_compare_overview)
    ui.guarded(_compare_crossing)


# =========================================================================== page

def _selector() -> str:
    current = st.query_params.get("exp", "a")
    if current not in VIEWS:
        current = "a"
    choice = st.segmented_control("Choose what to look at", list(VIEWS),
                                  format_func=VIEWS.get, default=current,
                                  key="me_view", selection_mode="single")
    if choice is None:
        choice = current
    if st.query_params.get("exp") != choice:
        st.query_params["exp"] = choice
    return choice


def render() -> None:
    ui.page_header(TITLE, "")
    st.markdown(f'<p class="cip-lead">{PURPOSE}</p>', unsafe_allow_html=True)
    ui.evidence_badge("M", "Everything on this page describes the model, not customers.")
    ui.notice(NOT_CAUSAL)
    st.caption("Each claim carries its evidence label: O observed, S statistical, M "
               "model-derived, H hypothesis (hover over a label for its meaning). Every "
               "number is read from a saved Phase 4 output, named under each block.")
    view = _selector()
    if view == "compare":
        _compare()
    else:
        _experiment(view)
