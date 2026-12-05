# Roadmap

Each phase has a "done when" check. I only move to the next phase once the current one passes it.

| Phase | Work | Done when | Status |
|---|---|---|---|
| 1. Setup and data audit | Folder structure, environment, audit script, data quality report | Audit runs from a clean environment, tests pass, every report figure traces back to `reports/audit/` | **Done** |
| 2. EDA and statistical analysis | Churn by feature in both files, distribution plots, chi-square / Mann–Whitney tests with effect sizes, multiple-testing correction, investigation of ID, Total Spend precision, rules and shift | Every claim in the EDA notes has a plot or test behind it, with no causal language | **Done** |
| 3. Model development and evaluation | `ColumnTransformer` pipelines, `Total Spend` original-vs-truncate-vs-round check, shuffled stratified splits; dummy, logistic regression, decision tree, random forest, HistGradientBoosting, XGBoost; stratified 5-fold CV, randomized tuning, CV-based threshold and calibration, one holdout per experiment; leakage checks; A vs B comparison of scores and feature importance | Pipelines fit on training folds only (tested), every choice made before the holdout is scored, results for A and B side by side, A's and B's near-perfect scores explained | **Done** |
| 4. Explainability | SHAP and partial dependence; check whether the tree models just learned each file's cut-offs | SHAP findings are written up next to the audit findings | Next |
| 5. Risk scoring and retention | Risk bands from predicted probabilities, segment profiles, a simple retention scenario with clearly labelled example costs | Bands and scenarios can be reproduced from saved predictions | |
| 6. Dashboard | Streamlit app showing the EDA, model results, SHAP and risk bands | App runs locally from `requirements.txt` with no errors | |
| 7. Final documentation | README results, limitations, what I learned | Every number in the README matches a saved output | |

SQL Server: I'll only add it if Phase 5 or 6 has a clear need, such as storing scored customers for the dashboard. For a dataset this size, flat files may be enough.

## Outstanding questions

1. ~~How should the two files be used?~~ **Decided: Option C** (see the decision log).
2. ~~Truncate or round `Total Spend`?~~ **Decided: neither.** In cross-validation, truncating or rounding changed PR-AUC by at most 0.00004, never upwards, so I keep the original values (Phase 3 report, section 3.3).
3. **Check the Kaggle page** for any notes on how the data was made, and add them to the data quality report.
4. ~~Should Experiment A's models be scored on the test file at all?~~ **Decided: no.** Phase 3 compares the two experiments by what their models rely on instead (report section 12). A cross-file score would mix model quality with the difference between the files.
5. **Why is the testing file also near-deterministic?** Tree models separate its labels almost perfectly, even though the training-file rules don't hold there. Its own cut-offs could be looked at in Phase 4.

## Decision log

| Date | Decision | Reason |
|---|---|---|
| 2026-12-04 | Gave the project its own `.venv` instead of sharing the parent folder's | Keeps this project's package versions separate from my other projects |
| 2026-12-04 | Installed only pandas, NumPy and pytest | That's all the audit needs; other packages get added when a phase uses them |
| 2026-12-04 | Dropped `CustomerID` as a feature (planned) | It's a row number, and its order is linked to the label in both files |
| 2026-12-04 | Kept training and test files separate | They follow different labelling patterns, so merging them would hide the difference |
| 2026-12-04 | Shuffle with a fixed seed before any split | Both files are sorted in a way that relates to the label |
| 2026-12-05 | Option C: analyse and later model the two files as separate experiments (A = training file, B = testing file) | They differ in feature distributions and in how features relate to churn (Phase 2, section 4D) |
| 2026-12-05 | Added SciPy, statsmodels, Matplotlib and Seaborn | Needed for the Phase 2 tests, confidence intervals, Holm correction and charts |
| 2026-12-05 | Judge findings by effect size and CI, not by p-value | With 64k–440k rows almost every p-value is tiny. The CIs are approximate to about ±0.002 (rank-biserial) and ±0.003 (Cramér's V); see report section 6 |
| 2026-12-05 | Treat the nine training-file rules as exploratory patterns, and don't build them into features | They were found by searching the whole training file, don't hold in the test file, and aren't validated business rules. Building them in would leak information into cross-validation |
| 2026-12-05 | Remove the `Total Spend` precision difference in preprocessing (method to be chosen in Phase 3) | The decimals mark a batch of rows, and that batch is mostly non-churners |
| 2026-12-05 | Merged the old phases 3–5 (preprocessing, modelling, evaluation) into one Phase 3 and renumbered the later phases | The Phase 3 brief covered all three, and they depend on each other |
| 2026-12-05 | Added scikit-learn, XGBoost and joblib | Needed for the Phase 3 pipelines, models and saved models |
| 2026-12-05 | Keep `Total Spend` unchanged | Truncating and rounding made no difference in CV on either file; the models can't see the decimal batch marker anyway |
| 2026-12-05 | PR-AUC as the primary metric; holdout scored once, after `selection.json` is written | PR-AUC focuses on the churn class; scoring the holdout only once keeps it an unbiased check |
| 2026-12-05 | Final model chosen by the one-standard-error rule with a simplicity order | Fixed before the run. With scores tied at or near 1.000 the order decided the choice (random forest); next time I'll add the Brier score as a tie-break before running |
| 2026-12-05 | Leakage checks built into every run (shuffled-label refit, exact-duplicate rows, ID checks) | Near-perfect scores need a direct check that they don't come from leakage |
| 2026-12-05 | No cross-file scoring between A and B | It would measure the difference between the files, not model quality; the comparison uses coefficients and permutation importance instead |
