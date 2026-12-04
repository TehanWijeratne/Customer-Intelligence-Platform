# Roadmap

Each phase has a "done when" check. I only move to the next phase once the current one passes it.

| Phase | Work | Done when | Status |
|---|---|---|---|
| 1. Setup and data audit | Folder structure, environment, audit script, data quality report | Audit runs from a clean environment, tests pass, every report figure traces back to `reports/audit/` | **Done** |
| 2. EDA and statistical analysis | Churn by feature in both files, distribution plots, chi-square / Mann–Whitney tests with effect sizes, multiple-testing correction, investigation of ID, Total Spend precision, rules and shift | Every claim in the EDA notes has a plot or test behind it, with no causal language | **Done** |
| 3. Preprocessing and features | Cleaning function, `ColumnTransformer` pipeline, `Total Spend` truncate-vs-round check, shuffled stratified splits for Experiments A and B, any new features justified | Pipeline is unit-tested and fits on training folds only | Next |
| 4. Modelling | Dummy baseline, logistic regression, decision tree, random forest, XGBoost; stratified 5-fold CV with a fixed seed; light tuning; run separately for Experiments A and B | All models are compared on the same folds and metrics, with results saved to file | |
| 5. Evaluation | ROC/PR curves, calibration, threshold choice, error analysis, each experiment on its own held-out split | Results for A and B are reported side by side, and A's near-perfect scores are explained using the Phase 2 rule findings | |
| 6. Explainability | SHAP global and local explanations; check whether the model just learned the training cut-offs | SHAP findings are written up next to the audit findings | |
| 7. Risk scoring and retention | Risk bands from predicted probabilities, segment profiles, a simple retention scenario with clearly labelled example costs | Bands and scenarios can be reproduced from saved predictions | |
| 8. Dashboard | Streamlit app showing the EDA, model results, SHAP and risk bands | App runs locally from `requirements.txt` with no errors | |
| 9. Final documentation | README results, limitations, what I learned | Every number in the README matches a saved output | |

SQL Server: I'll only add it if Phase 7 or 8 has a clear need, such as storing scored customers for the dashboard. For a dataset this size, flat files may be enough.

## Outstanding questions

1. ~~How should the two files be used?~~ **Decided: Option C** (see the decision log).
2. **Truncate or round `Total Spend`?** Phase 2 showed the decimals mark a batch of rows, not churn. Truncating keeps the 500 cut-off exactly; rounding moves 26 rows across it. To be compared in Phase 3.
3. **Check the Kaggle page** for any notes on how the data was made, and add them to the data quality report.
4. **Should Experiment A's models be scored on the test file at all?** Phase 2 shows the files were generated differently, so that score would measure the shift between them, not generalisation. If I do it, I'll report it under that label only.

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
