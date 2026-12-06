"""Methodology & Limitations (step 6.3).

How each step of the research was done, how to read the evidence labels, and what the
results can't support. The wording follows docs 01-03 and the Stage 4/5 reports; the
settings and numbers (seeds, split sizes, tuned settings, check results) are read from
the saved outputs through `core/facts.py`, never typed in.

Every claim carries an O / S / M / H label. Hypotheses are listed under their own
heading and always say that they are untested.
"""

from __future__ import annotations

import streamlit as st

from app.core import evidence, facts, paths
from app.ui import fmt, nav
from app.ui import components as ui

TITLE = "Methodology & Limitations"

TAB_NAMES = ["Workflow", "Data", "Models", "Explainability", "Reproducibility",
             "Limitations"]

# The sections this page must cover (checked by a test).
SECTIONS = (
    "Research workflow", "Two experiments, kept apart", "How to read the evidence labels",
    "Data sources and initial audit", "Data quality investigation",
    "Exploratory data analysis", "Statistical testing",
    "Experiment A and Experiment B design", "Data splitting and validation",
    "Model selection and comparison", "Hyperparameter tuning", "Evaluation metrics",
    "SHAP explainability", "Comparative analysis",
    "Reproducibility and testing", "Dataset limitations", "Model limitations",
    "Real-world suitability", "Untested hypotheses",
)

REPORTS = (
    ("docs/01_data_quality_report.md", "Phase 1: data audit"),
    ("docs/02_exploratory_data_analysis.md", "Phase 2: EDA and statistical tests"),
    ("docs/03_model_development.md", "Phase 3: models and evaluation"),
    ("reports/explainability/stage4_methods_and_results.md",
     "Phase 4, Stage 4: interactions, PDP/ICE and threshold crossing"),
    ("reports/explainability/stage5_comparative_report.md",
     "Phase 4, Stage 5: Experiment A and B compared"),
    ("docs/06_application_architecture.md", "Phase 6: how this app is built"),
)


def _b(code: str) -> str:
    return ui.evidence_badge_html(code)


# --------------------------------------------------------------------------- Workflow

# (phase, what I did, done when), from docs/ROADMAP.md. A list rather than a table, so
# it reads on a phone.
WORKFLOW = (
    ("Data audit", "Checked both files for missing values, duplicates, types, ranges and "
                   "identifiers.",
     "every figure in the report traces back to `reports/audit/`."),
    ("EDA and statistics", "Churn by feature in each file, tests with effect sizes and "
                           "confidence intervals, and a look at four suspicious patterns.",
     "every claim has a plot or test behind it, with no causal language."),
    ("Models", "Six models per experiment, cross-validation, tuning, a selection rule fixed "
               "in advance, threshold and calibration, and one holdout score.",
     "every choice was made before the holdout was scored."),
    ("Explainability", "SHAP, partial dependence, interactions and threshold crossing on "
                       "the saved models, then the A vs B comparison (Stage 5).",
     "the findings are written up next to the audit findings."),
    ("Risk scoring and retention", "Not started.", ""),
    ("This app (in progress)", "Reads the saved outputs and checks the saved models before "
                               "use.", "it runs locally with no errors."),
)


def _workflow() -> None:
    st.subheader("Research workflow")
    st.markdown(
        "Each phase had a \"done when\" check, and I only moved on once it passed. The "
        "app reads the saved results of Phases 1–4 and adds nothing new to them.\n\n"
        + "\n".join(f"{i}. **{name}.** {did}" + (f" *Done when* {done}" if done else "")
                    for i, (name, did, done) in enumerate(WORKFLOW, start=1)))
    ui.source_line("docs/ROADMAP.md")


def _option_c() -> None:
    st.subheader("Two experiments, kept apart")
    st.markdown(
        "The Kaggle download has a training file and a testing file. Phase 2 showed that "
        "they follow different relationships between the features and churn, so a model "
        "trained on one and scored on the other would measure the difference between the "
        "files, not how well the model works. I therefore ran two separate studies "
        "(\"Option C\" in the ROADMAP decision log):\n"
        "- **Experiment A** uses only the training file;\n"
        "- **Experiment B** uses only the testing file.\n\n"
        "Each has its own split, cross-validation, holdout, model, threshold and "
        "explanations. The files are never pooled, no model is scored on the other "
        "experiment's rows, and B is not a validation of A.")


def _labels() -> None:
    st.subheader("How to read the evidence labels")
    st.markdown("Every finding in this app carries one of four labels, defined as in the "
                "Stage 5 report:")
    st.markdown("\n".join(f"- {_b(code)}**{lab.name}.** {lab.meaning}"
                          for code, lab in evidence.LABELS.items()),
                unsafe_allow_html=True)
    st.markdown("A hypothesis is never stated as a fact. The ones that matter are listed, "
                "untested, under **Limitations → Untested hypotheses**.")
    ui.source_line(evidence.SOURCE)


# --------------------------------------------------------------------------- Data

def _audit() -> None:
    raw = {e: facts.raw_rows(e) for e in paths.EXPERIMENTS}
    n = {e: facts.rows(e) for e in paths.EXPERIMENTS}
    feats = facts.features("a")
    st.subheader("Data sources and initial audit")
    st.markdown(
        "The data is the public Kaggle \"Customer Churn Dataset\": two CSV files and no "
        "documentation. Each row has an ID, "
        f"{len(feats.value['features'])} features and a churn label (1 = churned). The "
        "column meanings and units are my reading of the column names, not documented "
        "facts.\n\n"
        f"- {_b('O')}The training file has {fmt.count(raw['a'].value['rows'])} rows, "
        f"including {fmt.count(raw['a'].value['empty_rows'])} fully empty row; after "
        f"removing it, {fmt.count(n['a'].value)} rows remain (Experiment A).\n"
        f"- {_b('O')}The testing file has {fmt.count(raw['b'].value['rows'])} rows and "
        f"{fmt.count(raw['b'].value['empty_rows'])} empty rows (Experiment B, "
        f"{fmt.count(n['b'].value)} rows).\n"
        f"- {_b('O')}Neither file has duplicate rows "
        f"({fmt.count(raw['a'].value['duplicate_rows'])} and "
        f"{fmt.count(raw['b'].value['duplicate_rows'])}), and there are no other missing "
        "values. Every numeric value lies inside a tidy, round-numbered range, with no "
        "outliers by the 1.5 × IQR rule.", unsafe_allow_html=True)
    ui.source_line(raw["a"].source, n["a"].source, "docs/01_data_quality_report.md")


def _quality() -> None:
    ida, idb = facts.id_order("a"), facts.id_order("b")
    rules_a, rules_b = facts.rules_label_agreement("a"), facts.rules_label_agreement("b")
    st.subheader("Data quality investigation")
    st.markdown(
        "Phase 1 flagged four patterns that real customer data rarely shows. Phase 2 "
        "investigated each one, and Phase 3 dealt with them:\n\n"
        f"- {_b('S')}**Row order carries the label.** Both files are sorted by churn, so "
        f"CustomerID relates to churn (rank-biserial r = "
        f"{fmt.num(ida.value['effect_size'], 2)} in A, "
        f"{fmt.num(idb.value['effect_size'], 2)} in B) only through the order of the rows. "
        "*What I did:* left CustomerID out of every model and shuffled the rows before "
        "splitting.\n"
        f"- {_b('S')}**Total Spend decimals mark a batch.** In the training file, decimals "
        "appear only from one ID onwards, and that batch is mostly non-churners. Once it is held "
        "constant, decimals are unrelated to churn. *What I did:* tested original, "
        "truncated and rounded values in cross-validation; none helped, so I kept the "
        "original values.\n"
        f"- {_b('O')}**Simple rules reproduce the labels.** Nine yes/no rules match "
        f"{fmt.pct(rules_a.value['agreement'], 3)} of the training labels but only "
        f"{fmt.pct(rules_b.value['agreement'])} of the testing labels. *What I did:* kept "
        "them as exploratory patterns of the training file; they are never used as model "
        "features or applied to B.\n"
        f"- {_b('S')}**The files differ.** Feature distributions shift between the files, "
        "and so do the feature–churn relationships. *What I did:* kept the two files as "
        "separate experiments.", unsafe_allow_html=True)
    ui.source_line(ida.source, "docs/02_exploratory_data_analysis.md, section 4")


def _eda() -> None:
    st.subheader("Exploratory data analysis")
    st.markdown(
        "For each file separately I looked at:\n"
        "- the churn rate and the distribution of every feature;\n"
        "- the churn rate at every value of every feature, with Wilson 95% confidence "
        "intervals, to find where the rate jumps;\n"
        "- correlations between features and variance inflation factors, to check for "
        "redundant features;\n"
        "- a search for cut-offs where every customer churned, first on single features "
        "and then on all 45 pairs of features, and what remained after those rules "
        "(the residual analysis).\n\n"
        "Within the training file the features work through hard cut-offs and pair rules "
        "rather than smooth trends, so a single effect size understates how completely "
        "they decide churn there.")
    ui.source_line("docs/02_exploratory_data_analysis.md, section 3")


def _tests() -> None:
    ten = facts.relationship("Tenure")
    t = ten.value
    st.subheader("Statistical testing")
    st.markdown(
        "| Question | Method |\n"
        "|---|---|\n"
        "| Is a categorical feature associated with churn? | Chi-square test, with "
        "Cramér's V and a bootstrap 95% CI for its strength |\n"
        "| Do churners and stayers differ on a numeric feature? | Mann–Whitney U, with the "
        "rank-biserial correlation r and its 95% CI |\n"
        "| What is the churn rate in a group? | Wilson 95% CI |\n"
        "| How different are two churn rates? | Newcombe 95% CI |\n"
        "| Does a feature's distribution differ between the files? | Kolmogorov–Smirnov D "
        "(chi-square and V for categories) |\n"
        "| Are the labels in random order? | Wald–Wolfowitz runs test |\n"
        "| Many tests at once | Holm correction |")
    st.markdown(
        "With tens or hundreds of thousands of rows almost every p-value is tiny, even for "
        "differences that don't matter. So I judge findings by the **effect size and its "
        "confidence interval**, not by the p-value. For example, "
        f"{_b('S')}Tenure's rank-biserial r is {fmt.signed(t['effect_size_a'])} "
        f"(95% CI {fmt.num(t['ci_low_a'])} to {fmt.num(t['ci_high_a'])}) in A and "
        f"{fmt.signed(t['effect_size_b'])} ({fmt.num(t['ci_low_b'])} to "
        f"{fmt.num(t['ci_high_b'])}) in B: both intervals exclude 0, so the direction "
        "really does reverse. These are associations, not evidence of cause and "
        "effect.", unsafe_allow_html=True)
    ui.source_line(ten.source, "docs/02_exploratory_data_analysis.md, sections 1 and 5")


# --------------------------------------------------------------------------- Models

def _design() -> None:
    s = {e: facts.experiment_setup(e) for e in paths.EXPERIMENTS}
    r = {e: facts.churn_rate(e) for e in paths.EXPERIMENTS}
    st.subheader("Experiment A and Experiment B design")
    st.markdown("Both experiments run the same steps with the same settings, each on its own "
                "file. This table describes the setup; it doesn't compare results.")
    rows = ["| | Experiment A | Experiment B |", "|---|---|---|"]
    rows.append("| Source file | training file | testing file |")
    rows.append("| Training portion | " + " | ".join(
        f"{fmt.count(s[e].value['training_portion'])} rows" for e in paths.EXPERIMENTS) + " |")
    rows.append("| Holdout | " + " | ".join(
        f"{fmt.count(s[e].value['holdout'])} rows" for e in paths.EXPERIMENTS) + " |")
    rows.append("| Churn rate in the file | " + " | ".join(
        fmt.pct(r[e].value["rate"]) for e in paths.EXPERIMENTS) + " |")
    st.markdown("\n".join(rows))
    ui.source_line(s["a"].source.replace("experiment_a", "experiment_*"), r["a"].source)


def _splitting() -> None:
    s = facts.experiment_setup("a").value
    sb = facts.experiment_setup("b").value
    if (s["seed"], s["holdout_share"], s["folds"]) != (sb["seed"], sb["holdout_share"],
                                                     sb["folds"]):
        raise facts.FactError("The two experiments' saved split settings differ; this "
                              "section describes them as the same.")
    leak = {e: facts.leakage(e) for e in paths.EXPERIMENTS}
    perm = {e: facts.label_permutation(e) for e in paths.EXPERIMENTS}
    hold = round(s["holdout_share"] * 100)
    st.subheader("Data splitting and validation")
    st.markdown(
        f"1. **Split.** A shuffled, stratified split puts {100 - hold}% of each file's rows "
        f"in a training portion and {hold}% in a holdout (seed {s['seed']}). Shuffling "
        "matters because the rows are sorted by label; stratifying keeps the churn rate "
        "the same in both parts.\n"
        f"2. **Cross-validation.** Every choice (Total Spend handling, model, settings, "
        f"threshold) is made with stratified {s['folds']}-fold cross-validation on the "
        "training portion only. Preprocessing is part of each model's pipeline, so it is "
        "fitted inside each fold and never sees the validation rows.\n"
        "3. **Holdout, once.** The final model's choice is written to `selection.json` "
        "before the holdout is touched. The holdout then scores only the final model and "
        "the two baselines, once.")
    st.markdown("**Leakage checks** (from each experiment's `leakage_checks.json`):")
    yes = {True: "yes", False: "**no**"}
    st.markdown(
        "| Check | Experiment A | Experiment B |\n|---|---|---|\n"
        "| CustomerID not among the features | "
        + " | ".join(yes[leak[e].value["id_not_in_features"]] for e in paths.EXPERIMENTS)
        + " |\n| Training portion and holdout share no IDs | "
        + " | ".join(yes[leak[e].value["ids_disjoint"]] for e in paths.EXPERIMENTS)
        + " |\n| Holdout rows identical to a training row | "
        + " | ".join(fmt.count(leak[e].value["identical_feature_rows"])
                     for e in paths.EXPERIMENTS)
        + " |\n| Final model refitted on shuffled labels: validation ROC-AUC | "
        + " | ".join(fmt.num(perm[e].value["val_roc_auc_mean"]) for e in paths.EXPERIMENTS)
        + " |")
    st.markdown(
        f"{_b('O')}The shuffled-label check is the most direct one: if information about "
        "the label reached the model by another route, such as row order or the ID, the "
        "score would stay high with shuffled labels. It falls to chance (0.5) in both "
        "experiments, so the near-perfect scores come from the features themselves.",
        unsafe_allow_html=True)
    ui.source_line(leak["a"].source.replace("experiment_a", "experiment_*"))


def _selection() -> None:
    s = facts.experiment_setup("a").value
    sel = {e: facts.selection(e) for e in paths.EXPERIMENTS}
    models = [fmt.model_name(m) for m in s["models"]]
    st.subheader("Model selection and comparison")
    st.markdown(
        f"Each experiment compared the same {len(models)} models: {fmt.listing(models)}. "
        "The majority-class baseline shows whether a model has learned anything at all; "
        "logistic regression shows how far one straight boundary gets.\n\n"
        "**Selection rule, fixed before the run:** take the model with the best mean "
        "validation PR-AUC; every model within one standard error of it counts as equally "
        "good; choose the simplest of those.")
    lines = []
    for e in paths.EXPERIMENTS:
        v = sel[e].value
        lines.append(f"- {_b('O')}**{paths.EXPERIMENTS[e]['label']}:** within one "
                     f"standard error: {fmt.listing(fmt.model_name(m) for m in v['within_1se'])}. "
                     f"Chosen: **{fmt.model_name(v['chosen'])}**.")
    st.markdown("\n".join(lines), unsafe_allow_html=True)
    st.markdown(
        "A weakness I should be open about: with scores tied at or near 1.000, the choice "
        "came down to my order of complexity, which is a judgement call. A tie-break on "
        "calibration would have chosen HistGradientBoosting instead. I kept the rule as "
        "written, because changing it after seeing the holdout would mean choosing on the "
        "holdout.")
    ui.source_line(sel["a"].source.replace("experiment_a", "experiment_*"),
                   "docs/03_model_development.md, section 8")


def _tuning() -> None:
    s = facts.experiment_setup("a").value
    sel = facts.selection("a")
    selb = facts.selection("b")
    p = sel.value["tuned_params"]
    same = p == selb.value["tuned_params"]
    st.subheader("Hyperparameter tuning")
    st.markdown(
        f"I tuned logistic regression and the {s['tune_top_k']} tree models with the "
        "highest validation PR-AUC, using a randomized search on the same folds "
        f"({s['linear_candidates']} candidates for logistic regression, "
        f"{s['tree_candidates']} for each tree model). The holdout was never involved.\n\n"
        f"{_b('O')}Tuning changed nothing measurable: the best candidates were tied, or "
        "within 0.00001 of each other in PR-AUC, which is below the variation between "
        "folds. The final "
        f"random forest uses {p.get('n_estimators')} trees, maximum depth "
        f"{p.get('max_depth')}, max_features {p.get('max_features')} and min_samples_leaf "
        f"{p.get('min_samples_leaf')}"
        + (" in both experiments." if same else " in A; B's settings differ (see its "
                                                "selection.json)."),
        unsafe_allow_html=True)
    ui.source_line(sel.source.replace("experiment_a", "experiment_*"),
                   "docs/03_model_development.md, section 7")


def _metrics() -> None:
    thr = {e: facts.threshold(e) for e in paths.EXPERIMENTS}
    s = facts.experiment_setup("a").value
    st.subheader("Evaluation metrics")
    st.markdown(
        "| Metric | What it measures |\n|---|---|\n"
        "| **PR-AUC** (average precision), the main metric | Area under the "
        "precision–recall curve; focuses on the churn class. Random = the churn rate |\n"
        "| ROC-AUC | Chance that a random churner scores higher than a random stayer; "
        "0.5 = random |\n"
        "| Precision / recall / F1 | Share of flagged customers who churned / share of "
        "churners flagged / their harmonic mean |\n"
        "| Balanced accuracy | Mean recall over the two classes; every dummy scores 0.5 |\n"
        "| Brier score | Mean squared error of the probabilities (lower is better) |\n"
        f"| ECE | Gap between predicted probability and observed churn rate, over "
        f"{s['calibration_bins']} bins (0 = perfectly calibrated) |")
    st.markdown(
        "Accuracy alone can mislead: a model that calls everyone \"stayed\" can look "
        "accurate while finding no churners.\n\n"
        f"**Threshold.** Besides the default 0.5, each experiment has a threshold that "
        f"maximised {s['threshold_metric'].upper()} on out-of-fold predictions of its "
        f"training portion, with ties going to the value closest to 0.5: "
        f"{_b('O')}**{thr['a'].value:g}** in A and **{thr['b'].value:g}** in B. They were "
        "not set from the costs of real retention decisions; this project has no cost "
        "data.\n\n"
        "**Calibration.** The random forest's probabilities cluster near 0 and 1. Its "
        "calibration error is low, but the probabilities have never been checked against "
        "real outcomes, so they are not real-world churn risks.", unsafe_allow_html=True)
    ui.source_line(thr["a"].source.replace("experiment_a", "experiment_*"),
                   "docs/03_model_development.md, sections 5 and 9")


# --------------------------------------------------------------------------- Explainability

def _shap() -> None:
    sh = {e: facts.shap_settings(e) for e in paths.EXPERIMENTS}
    dis = {e: facts.shap_method_disagreement(e) for e in paths.EXPERIMENTS}
    v = sh["a"].value
    st.subheader("SHAP explainability")
    st.markdown(
        "Phase 4 explains the saved final models as they are: nothing was retrained or "
        "tuned. Each model was first checked against its Phase 3 records.\n\n"
        f"- **Rows explained:** {fmt.count(v['rows_explained'])} holdout rows per "
        f"experiment, stratified by churn (seed {v['seed']}), against "
        f"{fmt.count(v['background_rows'])} background rows from the training portion. "
        f"Uncertainty comes from {fmt.count(v['bootstrap'])} bootstrap resamples.\n"
        "- **SHAP values** (TreeSHAP, on the probability scale) split each prediction "
        "into one contribution per feature. "
        f"{_b('O')}They add up to the prediction to within {v['additivity_error']} in A and "
        f"{sh['b'].value['additivity_error']} in B (tolerance "
        f"{v['additivity_tolerance']}).\n"
        "- **Two SHAP methods**, path-dependent and interventional, as a check on each "
        f"other. {_b('S')}They disagree substantially on "
        f"{len(dis['a'].value)} features in A ({fmt.listing(dis['a'].value)}) and on "
        f"{len(dis['b'].value)} in B.\n"
        "- **Partial dependence and ICE curves** show how the predicted probability moves "
        "as one feature changes, on average and row by row.\n"
        "- **Interaction values** split each contribution into pairs of features.\n"
        "- **Threshold crossing** finds the smallest change in one feature that moves a "
        "row across its experiment's own threshold.\n\n"
        f"{_b('M')}All of these describe how the fitted models behave. They don't say why "
        "customers churn, and a threshold crossing is not a change a customer could or "
        "should make.", unsafe_allow_html=True)
    ui.source_line(sh["a"].source.replace("experiment_a", "experiment_*"), dis["a"].source,
                   "reports/explainability/stage4_methods_and_results.md")


def _comparison() -> None:
    wa, wb = facts.rank_rho_within("a"), facts.rank_rho_within("b")
    across = [facts.rank_rho_across(m) for m in facts.RANK_COMPARISONS]
    lo = min(f.value["rho"] for f in across)
    hi = max(f.value["rho"] for f in across)
    st.subheader("Comparative analysis")
    st.markdown(
        "Stage 5 puts the two experiments side by side using only saved outputs: no model "
        "was loaded, no data re-read and nothing recomputed. The only new numbers are rank "
        "correlations between importance rankings that were already saved, and simple "
        "counts.\n\n"
        f"- {_b('M')}Within each experiment, three rankings of the features agree closely "
        f"(ρ {fmt.num_range(wa.value['low'], wa.value['high'])} in A, "
        f"{fmt.num_range(wb.value['low'], wb.value['high'])} in B).\n"
        f"- {_b('M')}Across the experiments they agree poorly (ρ {fmt.num_range(lo, hi)}).\n"
        f"- These ρ values cover only {wa.value['features']} features and are descriptive, "
        "not a formal statistical test.\n"
        "- Error counts and threshold-crossing counts are measured on holdouts of "
        "different sizes, at different thresholds and with different class mixes, so "
        "they are not compared as if they were one study.", unsafe_allow_html=True)
    nav.link(paths.COMPARE)
    ui.source_line(wa.source, "reports/explainability/stage5_comparative_report.md")


# --------------------------------------------------------------------------- Reproducibility

def _reproducibility() -> None:
    sh = {e: facts.shap_settings(e) for e in paths.EXPERIMENTS}
    chk = facts.model_check_settings()
    c = chk.value
    st.subheader("Reproducibility and testing")
    st.markdown(
        "- **Fixed seeds and saved settings.** Every split, search and sample uses a fixed "
        "seed, and each run writes its settings next to its results (`config.json`, "
        "`selection.json`, `shap_summary.json`).\n"
        "- **Inputs never change.** The raw files and earlier outputs are only read; their "
        "MD5 checksums are compared before and after each run.\n"
        f"- {_b('O')}**Repeat runs match.** Running the SHAP step twice gives identical "
        f"values in A ({'yes' if sh['a'].value['repeat_identical'] else 'no'}) and B "
        f"({'yes' if sh['b'].value['repeat_identical'] else 'no'}), and the Stage 5 tables "
        "are byte-identical across two runs.\n"
        "- **Tests.** The research code has its own test suite (for example, that "
        "preprocessing is fitted inside each fold only), and the app has a separate one.\n"
        f"- **Model checks in this app.** The two final models are included in the "
        f"repository. Before one is used, it must pass {c['required_checks']} checks: its "
        f"SHA-256 fingerprint (checked before the file is loaded), scikit-learn "
        f"{c['scikit_learn']}, its pipeline and threshold, and a re-score of "
        f"{c['reference_inputs']['a']} (A) and {c['reference_inputs']['b']} (B) "
        "hypothetical reference inputs, which must reproduce their recorded outputs to "
        f"within {c['tolerance']:g}. The reference inputs are made-up values, not customer "
        "records. They only show that the model behaves exactly like the original; they "
        "say nothing about accuracy. An extra check re-scores "
        f"{c['internal_cases']['a']} (A) and {c['internal_cases']['b']} (B) internal "
        "reference cases where that file exists; it is kept out of the public repository, "
        "so elsewhere this check shows as not run. The reference cases are not displayed.",
        unsafe_allow_html=True)
    ui.source_line(chk.source, sh["a"].source.replace("experiment_a", "experiment_*"))


# --------------------------------------------------------------------------- Limitations

def _data_limits() -> None:
    ra, rb = facts.churn_rate("a"), facts.churn_rate("b")
    st.subheader("Dataset limitations")
    st.markdown(
        f"- {_b('O')}**No documentation or provenance.** No column definitions, units, time "
        "periods, collection dates or generation method. Checking the Kaggle page is still "
        "an open task.\n"
        f"- {_b('O')}**Unknown timing.** I can't tell whether the features were recorded "
        "before churn, so some leakage can't be ruled out.\n"
        f"- {_b('O')}**Rule-like labels.** Real churn depends on things a dataset never "
        "records, so real data can't be separated this cleanly.\n"
        f"- {_b('S')}**The two files contradict each other**, and without knowing which, if "
        "either, reflects real customers there is nothing stable to generalise from.\n"
        f"- {_b('O')}**Unrealistic class balance.** Churn rates of "
        f"{fmt.pct(ra.value['rate'])} and {fmt.pct(rb.value['rate'])} are far above "
        "typical rates, so thresholds, precision and recall here would not carry over.",
        unsafe_allow_html=True)
    ui.source_line(ra.source, "reports/explainability/stage5_comparative_report.md, "
                              "section 12")


def _model_limits() -> None:
    st.subheader("Model limitations")
    st.markdown(
        f"- {_b('O')}**No independent real-world validation.** Each model was tested only "
        "on a holdout from its own file. No real customer data was used anywhere.\n"
        f"- {_b('M')}**They copy each file's cut-offs.** A real customer one unit across a "
        "cut-off would get an extreme change in the model's output.\n"
        f"- {_b('O')}**Probabilities near 0 or 1** that have never been checked against "
        "real outcomes.\n"
        f"- {_b('O')}**Thresholds ignore costs.** They maximise F1 on out-of-fold "
        "predictions, with no cost of a missed churner or of a retention offer.\n"
        "- **One split and one seed per experiment**, so I can't say how much the results "
        "would vary with a different split.\n"
        "- **Nothing here is causal.** SHAP, partial dependence and threshold crossing "
        "describe the models, not customers.", unsafe_allow_html=True)
    ui.source_line("reports/explainability/stage5_comparative_report.md, sections 12 and 14",
                   "docs/03_model_development.md, section 14")


def _suitability() -> None:
    st.subheader("Real-world suitability")
    ui.notice("My assessment: neither the models nor the dataset are suitable for real-world "
              "churn prediction or for decisions about real customers.")
    st.markdown(
        "Before a model like this could be used on real customers, it would need:\n"
        "- documented real data, with features recorded before the churn date;\n"
        "- validation over time (train on earlier months, test on later ones);\n"
        "- an independent external sample;\n"
        "- realistic churn rates and cost data for choosing a threshold;\n"
        "- calibration checked on real outcomes;\n"
        "- monitoring for shift after deployment.\n\n"
        "None of this is possible with the current dataset. What the project does show is "
        "a workflow: separate experiments kept separate, leakage checks, choices made "
        "before the holdout was scored, explanations checked against the raw data and "
        "against each other, and results that can be reproduced. The near-perfect scores "
        "are a finding about the dataset, not about churn prediction.")
    ui.source_line("reports/explainability/stage5_comparative_report.md, section 12")


HYPOTHESES = (
    ("The data is synthetic",
     "Based on the observed and statistical signs: rule-like labels, step-shaped "
     "distributions, label-sorted rows and batch-specific number formatting."),
    ("The two files were labelled by different processes",
     "This fits the evidence, but without documentation I can't rule out one process with "
     "different settings or added noise."),
    ("B's labels follow combinations of three or more features",
     "Phase 2 searched single features and pairs only, so this would explain why a tree "
     "separates B almost perfectly while no simple rule does."),
    ("Feature dependence explains why the two SHAP methods disagree only in A",
     "A's features are more correlated with each other than B's."),
    ("B's labels are \"AND\"-like and A's \"OR\"-like",
     "A reading of threshold crossing: one feature can usually push A's model towards "
     "churn, while B's usually needs several conditions together. It describes the models, "
     "not how the files were made."),
)


def _hypotheses() -> None:
    st.subheader("Untested hypotheses")
    st.markdown("These are my interpretations. Each fits the evidence, but I haven't tested "
                "it, and none is stated as a finding anywhere in this app.")
    for title, why in HYPOTHESES:
        ui.labelled("H", title, f"{why} *Not tested.*")
    ui.source_line("reports/explainability/stage5_comparative_report.md, section 13")


def _reports() -> None:
    st.subheader("Full reports")
    st.markdown("The detail behind every section above is in these files in the project "
                f"repository ([{paths.REPO_URL.split('github.com/')[1]}]({paths.REPO_URL})):")
    st.markdown("\n".join(f"- `{path}`: {what}" for path, what in REPORTS))


def render() -> None:
    ui.page_header(TITLE, "How the research was done, how to read the evidence labels, and "
                          "what the results can't support.")
    tabs = st.tabs(TAB_NAMES)
    groups = (
        (_workflow, _option_c, _labels),
        (_audit, _quality, _eda, _tests),
        (_design, _splitting, _selection, _tuning, _metrics),
        (_shap, _comparison),
        (_reproducibility,),
        (_data_limits, _model_limits, _suitability, _hypotheses),
    )
    for tab, blocks in zip(tabs, groups):
        with tab:
            for block in blocks:
                ui.guarded(block)
    st.divider()
    _reports()
