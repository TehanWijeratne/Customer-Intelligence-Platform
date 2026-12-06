# Customer Intelligence Platform – Customer Churn Prediction & Explainability

I'm building this project to learn how a churn project works from start to finish: checking the data, exploring it, testing patterns statistically, building and comparing models, explaining their predictions, and showing the results in a dashboard.

**Current status: Phases 1–4 are done.** Phase 4 (explainability) includes the A vs B comparison as its Stage 5. Phase 5 (risk scoring and retention) hasn't been started. I'm now building the Streamlit app (Phase 6): all seven pages are built (steps 6.1 to 6.8), and the quality pass and deployment are still to do.

## Objectives

- Understand which customer characteristics are associated with churn in this dataset.
- Train models that output a churn probability for each customer in this dataset. These are model outputs, not checked real-world risks.
- Compare several machine learning models fairly on the same validation setup.
- Explain the models with SHAP. I studied 25 individual cases during the research, but they stay private; the app shows only patterns across many rows.
- Later, if Phase 5 goes ahead: group customers into risk bands. This isn't done, and the app doesn't do retention analysis.
- Present the results in an interactive Streamlit dashboard.

## Data

I use the [Customer Churn Dataset](https://www.kaggle.com/datasets/muhammadshahidazeem/customer-churn-dataset) from Kaggle. It has a training file with 440,833 rows and a test file with 64,374 rows, and each has 12 columns including a binary `Churn` target. The raw files aren't stored in this repository. See [data/README.md](data/README.md) for how to download them.

The data is very clean: one empty row, no duplicates, no outliers, no multicollinearity. The audit and the exploratory analysis found problems that shape the rest of the project:

- **The training labels follow simple rules.** Nine yes/no rules reproduce 99.997% of the training labels. Five use a single feature (for example Age > 50 or a Monthly contract), and four combine two (for example women whose last interaction was more than 15 days ago). The same rules match only 50.3% of the test labels. That's worse than labelling every test customer "stayed" (52.6%).

  These are exploratory patterns that I found by searching the training file. They are not validated business rules. I use them to understand the data, not to make retention decisions.
- **`CustomerID` and row order are linked to churn** in both files, because the rows are grouped by label. Within each churn class the ID is unrelated to every feature, so it's an ordering artefact. I won't use the ID as a feature, and every split will be shuffled.
- **Decimals in `Total Spend` mark a batch of rows, not churn.** In the training file, all rows from ID 204,107 onwards have decimals, whether the customer churned or stayed. Once that batch is held constant, decimals and churn are unrelated (Cramér's V = 0.001).
- **The two files are different populations.** Feature distributions shift, and some links with churn reverse or disappear. Tenure goes from slightly negative to positive, and Last Interaction drops to no association. Gender is the only relationship that stays about the same.

Because of this, I treat the two files as two separate experiments: A is the training file and B is the testing file. I don't use the testing file as a check on models from A.

Reports: [docs/01_data_quality_report.md](docs/01_data_quality_report.md) (data audit), [docs/02_exploratory_data_analysis.md](docs/02_exploratory_data_analysis.md) (EDA and statistical tests, with effect sizes and confidence intervals), [docs/03_model_development.md](docs/03_model_development.md) (models and evaluation), and for Phase 4 [reports/explainability/stage4_methods_and_results.md](reports/explainability/stage4_methods_and_results.md) (SHAP, PDP/ICE, interactions, threshold sensitivity) and [reports/explainability/stage5_comparative_report.md](reports/explainability/stage5_comparative_report.md) (A vs B comparison). The app plan is [docs/06_application_architecture.md](docs/06_application_architecture.md).

## Model results so far (Phase 3)

Each experiment has its own 80/20 split, 5-fold cross-validation on the 80%, and a holdout scored once at the end. Holdout scores:

| | Experiment A (training file) | Experiment B (testing file) |
|---|---|---|
| Majority-class dummy, PR-AUC | 0.567 | 0.474 |
| Logistic regression, PR-AUC / F1 | 0.974 / 0.904 | 0.893 / 0.819 |
| Final model (tuned random forest), PR-AUC / F1 | 1.000 / 0.9999 | 1.000 / 0.9997 |
| Final model, wrong predictions | 8 of 88,167 | 4 of 12,875 |

These near-perfect scores describe the data, not a model that's good at predicting churn. Both files' labels are almost fully determined by simple thresholds on the features, which tree models pick up exactly. Real churn data doesn't look like this.

I checked for leakage directly. Refitting the final model on shuffled labels drops its validation ROC-AUC to 0.50 in both experiments, and no holdout row duplicates a training row. CV and holdout scores agree to within 0.003.

The two files lead the models in different directions:
- Contract Length dominates logistic regression in A, and Payment Delay is the most important feature in B for both models.
- Tenure's effect changes sign between the files.
- Gender is the only relationship that stays the same.

Truncating or rounding `Total Spend` made no difference, so I kept the original values. Details, limitations and next steps are in the Phase 3 report.

The dataset belongs to its Kaggle author and is shared under the licence shown on its Kaggle page. This repository only contains code and summary tables, not the data itself.

## Planned methodology

1. **Data audit**: structure, quality, leakage checks, train/test comparison (done).
2. **Exploratory and statistical analysis**: churn rates by feature, chi-square and Mann–Whitney tests with effect sizes, confidence intervals and Holm correction, plus an investigation of the suspicious patterns (done).
3. **Model development and evaluation**: preprocessing inside scikit-learn pipelines, so nothing is fitted on validation or holdout data. Dummy and logistic regression baselines, then a decision tree, random forest, HistGradientBoosting and XGBoost, compared with stratified 5-fold cross-validation and a fixed seed, then light tuning. Evaluated with PR-AUC, ROC-AUC, precision, recall, F1 and calibration, each experiment on its own holdout (done).
4. **Explainability**: SHAP values and partial dependence, including a check of whether the models simply learned each file's cut-offs. Stage 5 compares Experiments A and B (done).
5. **Risk scoring and retention analysis**: risk bands and their profiles (not started).
6. **Dashboard**: Streamlit app that reads the saved outputs (in progress).

The full plan, with what each phase needs before it counts as done, is in [docs/ROADMAP.md](docs/ROADMAP.md).

## Technology

In use now: Python 3.12, pandas, NumPy, SciPy, statsmodels, Matplotlib, Seaborn, scikit-learn, XGBoost, joblib, SHAP, Streamlit, Plotly and pytest. SQL Server is optional, and I'll only use it if the final design has a real need for a database.

## Project structure

```
customer-intelligence-platform/
├── app/              # Streamlit app (Phase 6): reads reports/, never writes
│   ├── streamlit_app.py  # entry point and navigation
│   ├── core/         # saved-output registry and checks (no Streamlit code)
│   ├── ui/           # theme and page components
│   └── views/        # one module per page
├── data/
│   ├── raw/          # original Kaggle CSVs (not committed)
│   ├── interim/      # cleaned but not model-ready data
│   └── processed/    # model-ready data
├── docs/             # data quality report, EDA report, roadmap, decision log
├── notebooks/        # exploration notebooks
├── models/           # fitted pipelines; only the two final models are committed
├── reports/
│   ├── audit/                 # Phase 1 tables
│   ├── statistical_analysis/  # Phase 2 test results and summary.json
│   ├── eda/                   # Phase 2 figures and tables
│   ├── models/                # Phase 3: experiment_a/, experiment_b/, comparison/
│   └── explainability/        # Phase 4: experiment_a/, experiment_b/, comparison/
├── scripts/          # run_audit.py, run_statistical_analysis.py, run_eda.py,
│                     # run_experiment_a.py, run_experiment_b.py, run_model_comparison.py,
│                     # run_explainability.py, run_explainability_comparison.py
├── src/churn/        # data.py, audit.py, statistical_analysis.py, eda.py,
│                     # preprocessing.py, model_training.py, model_evaluation.py,
│                     # experiment.py, model_comparison.py, explainability*.py
└── tests/            # pytest unit tests; tests/app/ for the app
```


## How to run

To use only the app, you don't need the data or the scripts: create the environment with the first two commands below and go to [Running the app](#running-the-app).

To rerun the research, first download the two CSV files into `data/raw/` (see [data/README.md](data/README.md)). Then, from the project folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\run_audit.py
.\.venv\Scripts\python.exe scripts\run_statistical_analysis.py
.\.venv\Scripts\python.exe scripts\run_eda.py
.\.venv\Scripts\python.exe scripts\run_experiment_a.py
.\.venv\Scripts\python.exe scripts\run_experiment_b.py
.\.venv\Scripts\python.exe scripts\run_model_comparison.py
.\.venv\Scripts\python.exe scripts\run_explainability.py
.\.venv\Scripts\python.exe scripts\run_explainability_comparison.py
.\.venv\Scripts\python.exe -m pytest
```

All scripts only read `data/raw/` and write to `reports/`, plus `models/` for the fitted pipelines. Running them again gives byte-identical reports. Rerunning the Experiment A or B script also overwrites the committed model file. The app only accepts a model whose fingerprint matches the original, so if the new file's bytes differ in any way, the Prediction Laboratory turns that model off. The statistics and EDA scripts take about 75 seconds each. Experiment A takes about an hour on a 4-core laptop, mostly the random forest tuning, and Experiment B about 8 minutes.

### Running the app

The app reads the saved outputs in `reports/` and the two final models in `models/`, so it doesn't need the raw data. From the project folder:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

It's an educational demonstration built on a synthetic-looking Kaggle dataset. It isn't a production churn prediction system, and it isn't a tool for decisions about real customers.

The app has seven pages. Every claim carries a label for the kind of evidence behind it: observed, statistical, model-derived, or a hypothesis I haven't tested.

- **Executive Overview**: what I set out to do, the main findings, and why the data looks generated.
- **Data Intelligence**: data quality, each feature's link with churn and the statistical tests, for each file.
- **Model Performance**: how the models were compared and chosen, and their holdout scores, thresholds and calibration.
- **Model Explainability**: SHAP importance, partial dependence and interactions, as patterns across many rows.
- **Experiment A vs B**: the two experiments side by side. Each is described by its own file; they are never pooled, and B is not a check on A.
- **Prediction Laboratory**: enter values for a hypothetical customer and see what each saved model outputs, after the model checks below have passed.
- **Methodology & Limitations**: how the work was done and what the results can't support.

### Models

The two final models (the tuned random forests from Phase 3, 9.7 MB and 7.7 MB) are included in the repository as they were saved, in `models/experiment_a/` and `models/experiment_b/`. The other fitted models aren't. Before the Prediction Laboratory uses a model, the app checks it against `app/model_manifest.json`:

- scikit-learn must be version 1.9.1;
- the file's SHA-256 fingerprint must match before the file is loaded;
- the pipeline, including the custom `SpendPrecision` step, and the threshold (0.18 for A, 0.47 for B) must match;
- the model must reproduce its recorded outputs for 32 hypothetical reference inputs to within 1e-6, with the same class at 0.5 and at its threshold.

The reference inputs are made-up values, not customer records. None of them equals a row in either Kaggle file. Matching them only shows that the model behaves exactly like the original; it says nothing about how accurate the model is. If any check fails, the Laboratory turns that model off and says why at the top of the page.

To check the two fingerprints yourself in PowerShell:

```powershell
Get-FileHash models\experiment_a\random_forest_tuned.joblib -Algorithm SHA256
Get-FileHash models\experiment_b\random_forest_tuned.joblib -Algorithm SHA256
```

They should match the values recorded in `app/model_manifest.json`:

- A: `3fa4e324cb8e5d04bf06b4e65e0ed21c069c330e1a56c33825c66e78a9d077f5`
- B: `c71b34e10509803cc28be04782ceb00ee63abc4d7351cd316019d096e3cd2833`

Some files are deliberately kept out of the repository: the 25 internal cases I used in Phase 4, their per-case SHAP values and figures, the threshold-crossing case tables and figures, and the row-level sample tables. Where the internal cases exist, the app runs one extra check against them; in a clone, that check shows as not run.

### Tests

In a fresh clone, `pytest` skips the tests that need those internal files or the raw data, and gives the reason for each one. On my own computer I set `$env:CIP_REQUIRE_INTERNAL = "1"` before running the tests, so a missing file makes a test fail instead of being skipped.
