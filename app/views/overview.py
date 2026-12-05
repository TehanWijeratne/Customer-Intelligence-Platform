"""Executive Overview (step 6.3).

Every number on this page comes from `core/facts.py`, which reads it from a saved
output and cross-checks it where a second file holds the same value. The findings are
the ones already written in docs 01-03 and the Stage 4/5 reports, in my own words, each
with its evidence label (O / S / M / H) and a link to the page with the detail.

Each block reads all of its numbers first. If one of them can't be read, that block
shows a "not available" panel and the rest of the page still works.
"""

from __future__ import annotations

import streamlit as st

from app.core import facts, paths
from app.ui import charts, fmt, nav
from app.ui import components as ui

TITLE = "Executive Overview"

PURPOSE = ("A study of customer churn in a public Kaggle dataset: what I found in the "
           "data, how the models behave, and what the results can and can't support.")
IS_AND_ISNT = ("This app reads the saved results of my research and lets you try the two "
               "saved models on values you enter. It doesn't score real customers or "
               "suggest retention actions.")
SUITABILITY = ("Not suitable for real-world churn prediction. Neither the data nor the "
               "models should be used for decisions about real customers.")


# --------------------------------------------------------------------------- blocks

def _objectives() -> None:
    st.subheader("What the project set out to do")
    st.markdown(
        "I wanted to find out what a churn dataset can actually support, one step at a "
        "time, checking each step before moving on:\n"
        "1. **Audit the data** before trusting it (Phase 1).\n"
        "2. **Measure how each feature relates to churn**, with tests and confidence "
        "intervals (Phase 2).\n"
        "3. **Build and evaluate churn models**, making every choice before the holdout "
        "was scored (Phase 3).\n"
        "4. **Explain what the final models rely on** and check the explanations against "
        "the raw data, then compare the two experiments (Phase 4, including Stage 5).\n\n"
        "Phase 5 (risk scoring and retention) hasn't been started, so nothing in this app "
        "is about retention.")


def _experiment_card(exp: str) -> None:
    # Read everything first (see ui.guarded).
    raw = facts.raw_rows(exp)
    n = facts.rows(exp)
    rate = facts.churn_rate(exp)
    feats = facts.features(exp)
    sel = facts.selection(exp)
    thr = facts.threshold(exp)
    hold = facts.holdout_rows(exp)
    err05 = facts.holdout_errors(exp, "0.5")
    err_thr = facts.holdout_errors(exp, "threshold")

    removed = raw.value["empty_rows"]
    with st.container(border=True):
        ui.experiment_heading(exp)
        c1, c2, c3 = st.columns(3)
        with c1:
            ui.stat("Rows after cleaning", fmt.count(n.value),
                    f"{fmt.count(removed)} empty row removed" if removed == 1 else
                    f"{fmt.count(removed)} empty rows removed" if removed else
                    "no rows removed")
        with c2:
            r = rate.value
            ui.stat("Churn rate", fmt.pct(r["rate"]),
                    f"95% CI {fmt.pct_range(r['ci_low'], r['ci_high'])}")
        with c3:
            ui.stat("Model inputs", str(len(feats.value["features"])),
                    f"features; {fmt.listing(feats.value['excluded'])} excluded")
        c4, c5, c6 = st.columns(3)
        with c4:
            name = fmt.model_name(sel.value["chosen"])
            tuned = name.startswith("tuned ")
            ui.stat("Final model", name.removeprefix("tuned ").capitalize(),
                    ("tuned; " if tuned else "")
                    + f"{sel.value['tuned_params'].get('n_estimators', '?')} trees, chosen "
                    "before the holdout was scored")
        with c5:
            ui.stat("Threshold", f"{thr.value:g}", "maximised F1 on out-of-fold predictions")
        with c6:
            ui.stat("Holdout errors", fmt.count(err05.value["errors"]),
                    f"of {fmt.count(hold.value)} rows at 0.5; "
                    f"{fmt.count(err_thr.value['errors'])} at {thr.value:g}")
        ui.sources(*(f.source for f in (n, raw, rate, feats, sel, thr, hold)))


def _experiments() -> None:
    st.subheader("Two separate experiments")
    st.markdown(
        "The Kaggle download has two files. Phase 2 showed that they follow different "
        "relationships between the features and churn, so I treat them as two separate "
        "studies. Each has its own split, model, threshold and holdout. They are never "
        "pooled, and Experiment B is not a validation of Experiment A.")
    cols = st.columns(2, gap="medium")
    for col, exp in zip(cols, paths.EXPERIMENTS):
        with col:
            ui.guarded(_experiment_card, exp)
    st.caption("Each model is scored on its own holdout, which differ in size and class "
               "mix. The error counts describe each file; they don't rank the two models.")


def _finding_rules() -> None:
    a = facts.rules_label_agreement("a").value
    b = facts.rules_label_agreement("b").value
    src = facts.rules_label_agreement("a").source
    with st.container(border=True):
        ui.labelled("O", "The training file's labels follow simple rules",
                    f"Nine yes/no rules at round cut-offs, such as Age over 50, match "
                    f"**{fmt.pct(a['agreement'], 3)}** of Experiment A's labels. In "
                    f"Experiment B they match only **{fmt.pct(b['agreement'])}**, below the "
                    f"{fmt.pct(b['majority_share'])} you'd get by labelling everyone "
                    "\"stayed\". I found the rules by searching the training file, so they "
                    "are patterns of that file, not validated business rules.")
        nav.link(paths.DATA)
        ui.source_line(src)


def _finding_scores() -> None:
    bars, perm = {}, {}
    for exp in paths.EXPERIMENTS:
        bars[exp] = [facts.holdout_error_rate(exp, m) for m in ("majority", "linear", "final")]
        perm[exp] = facts.label_permutation(exp)
    fa, fb = bars["a"][2].value, bars["b"][2].value
    la, lb = bars["a"][1].value, bars["b"][1].value
    with st.container(border=True):
        ui.labelled("O", "Near-perfect scores describe the data, not churn prediction",
                    f"The tuned random forest gets **{fmt.count(fa['errors'])} of "
                    f"{fmt.count(fa['rows'])}** holdout rows wrong in A and "
                    f"**{fmt.count(fb['errors'])} of {fmt.count(fb['rows'])}** in B. "
                    f"Logistic regression, which can only draw one straight boundary, gets "
                    f"{fmt.pct(la['rate'])} and {fmt.pct(lb['rate'])} wrong. When the "
                    f"labels are shuffled, validation ROC-AUC falls to "
                    f"{fmt.num(perm['a'].value['val_roc_auc_mean'])} and "
                    f"{fmt.num(perm['b'].value['val_roc_auc_mean'])}, which is chance, so "
                    "the scores don't come from leakage. They show that each file's labels "
                    "are close to a function of its own features.")
        cols = st.columns(2, gap="medium")
        for col, exp in zip(cols, paths.EXPERIMENTS):
            with col:
                fig = charts.holdout_error_rates(exp, [
                    (fmt.model_name(f.value["model"].replace("final: ", "")).capitalize(),
                     f.value["errors"], f.value["rows"]) for f in bars[exp]])
                st.plotly_chart(fig, config=charts.CONFIG, width="stretch")
        st.caption("Each chart uses its own experiment's holdout. The bars show how far each "
                   "kind of model gets on that file; they are not a comparison of the files.")
        nav.link(paths.PERFORMANCE)
        ui.source_line(bars["a"][0].source, perm["a"].source.replace("experiment_a",
                                                                     "experiment_*"))


def _finding_disagree() -> None:
    ten = facts.relationship("Tenure")
    last = facts.relationship("Last Interaction")
    con = facts.relationship("Contract Length")
    t, li, c = ten.value, last.value, con.value
    with st.container(border=True):
        ui.labelled("S", "The two files disagree",
                    f"Tenure's relationship with churn reverses (rank-biserial r "
                    f"{fmt.signed(t['effect_size_a'])} in A, {fmt.signed(t['effect_size_b'])} "
                    f"in B; both confidence intervals exclude 0). Last Interaction's "
                    f"disappears in B (r {fmt.signed(li['effect_size_a'])} → "
                    f"{fmt.signed(li['effect_size_b'])}), and Contract Length weakens "
                    f"(Cramér's V {fmt.num(c['effect_size_a'])} → "
                    f"{fmt.num(c['effect_size_b'])}). So there is no single stable "
                    "relationship in this dataset for a model to learn.")
        nav.link(paths.COMPARE)
        ui.source_line(ten.source)


def _finding_own_file() -> None:
    wa, wb = facts.rank_rho_within("a"), facts.rank_rho_within("b")
    across = facts.rank_rho_across("phase4_shap")
    ta, tb = facts.top3_shap("a"), facts.top3_shap("b")
    with st.container(border=True):
        ui.labelled("M", "Each model follows its own file",
                    f"Within each experiment, three separate rankings of the features "
                    f"(Phase 2 effect sizes, Phase 3 permutation importance, Phase 4 SHAP) "
                    f"agree closely: ρ {fmt.num_range(wa.value['low'], wa.value['high'])} "
                    f"in A and {fmt.num_range(wb.value['low'], wb.value['high'])} in B. "
                    f"Across the experiments the SHAP rankings correlate at only "
                    f"ρ = {fmt.num(across.value['rho'], 2)}. The top three SHAP features "
                    f"are {fmt.listing(ta.value)} in A, and {fmt.listing(tb.value)} in B. "
                    f"These ρ values cover only {across.value['features']} features and are "
                    "descriptive, not a formal test. SHAP describes the models, not "
                    "customers.")
        nav.link(paths.EXPLAIN)
        ui.source_line(across.source, ta.source)


def _finding_steps() -> None:
    a, b = facts.steps_matching("a"), facts.steps_matching("b")
    # Stage 5 report, section 1: B's one unmatched feature has no real step in that file.
    note = (" The Stage 5 report notes that B's remaining feature, Last Interaction, has "
            "no real step in that file." if b.value["shap"] == b.value["features"] - 1 else "")
    with st.container(border=True):
        ui.labelled("M", "The models' steps sit on their own file's cut-offs",
                    f"The largest SHAP step and the largest PDP step fall on the same pair "
                    f"of values as the largest churn-rate step Phase 2 measured in the raw "
                    f"data for {a.value['shap']} of {a.value['features']} numeric features "
                    f"in A and {b.value['shap']} of {b.value['features']} in B.{note} Each "
                    "model has picked up its own file's cut-offs.")
        nav.link(paths.EXPLAIN)
        ui.source_line(a.source)


def _finding_hypothesis() -> None:
    with st.container(border=True):
        ui.labelled("H", "My working explanation: the files were labelled differently",
                    "The evidence above fits the idea that the two files were labelled by "
                    "different processes and that each model has recovered its own file's "
                    "process. I haven't tested this. Without documentation of how the "
                    "dataset was made, I can't rule out other explanations, such as one "
                    "process with different settings or added noise.")
        nav.link(paths.METHOD, "See the hypotheses in Methodology & Limitations")


def _findings() -> None:
    st.subheader("What the research found")
    st.markdown("Six findings, each marked with how strong its evidence is. Hover over a "
                "label for its meaning: **O** observed, **S** statistical, **M** "
                "model-derived, **H** hypothesis.")
    for block in (_finding_rules, _finding_scores, _finding_disagree, _finding_own_file,
                  _finding_steps, _finding_hypothesis):
        ui.guarded(block)


def _synthetic() -> None:
    ida, idb = facts.id_order("a"), facts.id_order("b")
    ra, rb = facts.churn_rate("a"), facts.churn_rate("b")
    st.subheader("Signs that the data was generated")
    st.markdown(
        f"- {ui.evidence_badge_html('O')}**No documentation.** The download has no column "
        "definitions, units, time periods or description of how the data was made.\n"
        f"- {ui.evidence_badge_html('O')}**Rule-like labels.** See the first finding above.\n"
        f"- {ui.evidence_badge_html('O')}**Step-shaped features.** Values sit in flat blocks "
        "with jumps at round numbers, and the tree models split exactly on those jumps.\n"
        f"- {ui.evidence_badge_html('S')}**Rows sorted by label.** CustomerID order relates "
        f"to churn with rank-biserial r = {fmt.num(ida.value['effect_size'], 2)} in A and "
        f"{fmt.num(idb.value['effect_size'], 2)} in B, so CustomerID is left out of every "
        "model.\n"
        f"- {ui.evidence_badge_html('O')}**Unusual churn rates.** {fmt.pct(ra.value['rate'])} "
        f"and {fmt.pct(rb.value['rate'])}, far above what is usual for real customers.\n"
        f"- {ui.evidence_badge_html('H')}**Together these suggest the data is synthetic.** "
        "I can't confirm it from the files alone.",
        unsafe_allow_html=True)
    ui.source_line(ida.source, "docs/01_data_quality_report.md",
                   "docs/02_exploratory_data_analysis.md")


def _suitability() -> None:
    st.subheader("Real-world suitability")
    ui.notice(SUITABILITY)
    st.markdown(
        "This is my assessment from the evidence above (Stage 5 report, section 12). The "
        "labels look rule-made, the dataset has no documentation, its two files contradict "
        "each other, the timing of the measurements is unknown, and each model was tested "
        "only on a holdout from its own file. What the project does show is a careful "
        "workflow: separate experiments kept separate, leakage checks, a holdout scored "
        "once, and explanations checked against the raw data.")
    nav.link(paths.METHOD, "See the full limitations in Methodology & Limitations")


EXPLORE = (
    (paths.DATA, "Audit results, distributions, statistical tests and the rule search."),
    (paths.PERFORMANCE, "Cross-validation, holdout scores, thresholds and calibration."),
    (paths.EXPLAIN, "SHAP, partial dependence, interactions and threshold crossing."),
    (paths.COMPARE, "The two experiments side by side, with their caveats."),
    (paths.LAB, "Try either saved model on values you enter (a demonstration)."),
    (paths.METHOD, "How each step was done, the evidence labels and the limitations."),
)


def _explore() -> None:
    st.subheader("Explore the research")
    cols = st.columns(3, gap="medium")
    for i, (page_id, text) in enumerate(EXPLORE):
        with cols[i % 3]:
            nav.link(page_id, nav.TITLES[page_id])
            st.caption(text)


def render() -> None:
    ui.page_header(TITLE, "")
    st.markdown(f'<p class="cip-lead">{PURPOSE}</p>', unsafe_allow_html=True)
    st.caption(IS_AND_ISNT)
    _objectives()
    _experiments()
    _findings()
    ui.guarded(_synthetic)
    _suitability()
    _explore()
