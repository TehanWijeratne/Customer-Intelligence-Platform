# Roadmap

Each phase has a "done when" check. I only move to the next phase once the current one passes it.

| Phase | Work | Done when | Status |
|---|---|---|---|
| 1. Setup and data audit | Folder structure, environment, audit script, data quality report | Audit runs from a clean environment, tests pass, every report figure traces back to `reports/audit/` | **Done** |
| 2. EDA and statistical analysis | Churn by feature in both files, distribution plots, chi-square / Mann–Whitney tests with effect sizes, multiple-testing correction | Every claim in the EDA notes has a plot or test behind it, with no causal language | Next |
| 3. Preprocessing and features | Cleaning function, `ColumnTransformer` pipeline, `Total Spend` rounding check, any new features justified | Pipeline is unit-tested and fits on training folds only | |
| 4. Modelling | Dummy baseline, logistic regression, decision tree, random forest, XGBoost; stratified 5-fold CV with a fixed seed; light tuning | All models are compared on the same folds and metrics, with results saved to file | |
| 5. Evaluation | ROC/PR curves, calibration, threshold choice, error analysis, test-file results reported separately | The gap between CV and test-file results is measured and explained | |
| 6. Explainability | SHAP global and local explanations; check whether the model just learned the training cut-offs | SHAP findings are written up next to the audit findings | |
| 7. Risk scoring and retention | Risk bands from predicted probabilities, segment profiles, a simple retention scenario with clearly labelled example costs | Bands and scenarios can be reproduced from saved predictions | |
| 8. Dashboard | Streamlit app showing the EDA, model results, SHAP and risk bands | App runs locally from `requirements.txt` with no errors | |
| 9. Final documentation | README results, limitations, what I learned | Every number in the README matches a saved output | |

SQL Server: I'll only add it if Phase 7 or 8 has a clear need, such as storing scored customers for the dashboard. For a dataset this size, flat files may be enough.

## Outstanding questions

1. **How should the two files be used?** The audit shows the test file follows different labelling patterns from the training file (report section 5). The options are:
   - **A.** Train and cross-validate on the training file, and score the test file once at the end as a separate "shifted population" check. Report both results side by side.
   - **B.** Treat the test file as the main dataset: split it 80/20 with stratification, train and validate on 80%, and keep 20% as the holdout. Use the training file for comparison only.
   - **C.** Do both A and B, and compare what each model learns.

   This decision is still open.
2. **Should `Total Spend` be rounded?** My plan is to round it, but I'll measure the effect first.
3. **Check the Kaggle page** for any notes on how the data was made, and add them to the data quality report.

## Decision log

| Date | Decision | Reason |
|---|---|---|
| 2026-12-04 | Gave the project its own `.venv` instead of sharing the parent folder's | Keeps this project's package versions separate from my other projects |
| 2026-12-04 | Installed only pandas, NumPy and pytest | That's all the audit needs; other packages get added when a phase uses them |
| 2026-12-04 | Dropped `CustomerID` as a feature (planned) | It's a row number, and its order is linked to the label in both files |
| 2026-12-04 | Kept training and test files separate | They follow different labelling patterns, so merging them would hide the difference |
| 2026-12-04 | Shuffle with a fixed seed before any split | Both files are sorted in a way that relates to the label |
