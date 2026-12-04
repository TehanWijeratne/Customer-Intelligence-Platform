# Customer Intelligence Platform – Customer Churn Prediction & Retention Analytics

I'm building this project to learn how a churn project works from start to finish: checking the data, exploring it, testing patterns statistically, building and comparing models, explaining their predictions, and showing the results in a dashboard.

**Current status: Phase 2 (exploratory and statistical analysis) is done.** I haven't trained or evaluated any models yet.

## Objectives

- Understand which customer characteristics are associated with churn in this dataset.
- Predict each customer's probability of churning.
- Compare several machine learning models fairly on the same validation setup.
- Explain individual predictions with SHAP.
- Group customers into risk bands to support retention planning.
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

Reports: [docs/01_data_quality_report.md](docs/01_data_quality_report.md) (data audit) and [docs/02_exploratory_data_analysis.md](docs/02_exploratory_data_analysis.md) (EDA and statistical tests, with effect sizes and confidence intervals).

The dataset belongs to its Kaggle author and is shared under the licence shown on its Kaggle page. This repository only contains code and summary tables, not the data itself.

## Planned methodology

1. **Data audit**: structure, quality, leakage checks, train/test comparison (done).
2. **Exploratory and statistical analysis**: churn rates by feature, chi-square and Mann–Whitney tests with effect sizes, confidence intervals and Holm correction, plus an investigation of the suspicious patterns (done).
3. **Preprocessing and feature engineering** inside scikit-learn pipelines, so nothing is fitted on validation or test data.
4. **Modelling**: a baseline first, then logistic regression, tree-based models and XGBoost, compared with stratified cross-validation and a fixed random seed. Run separately for Experiment A and Experiment B.
5. **Evaluation**: ROC-AUC, PR-AUC, precision, recall, F1 and calibration, each experiment on its own held-out data.
6. **Explainability**: SHAP values for global and individual explanations.
7. **Risk scoring and retention analysis**: risk bands and their profiles.
8. **Dashboard**: Streamlit app.

The full plan, with what each phase needs before it counts as done, is in [docs/ROADMAP.md](docs/ROADMAP.md).

## Technology

In use now: Python 3.12, pandas, NumPy, SciPy, statsmodels, Matplotlib, Seaborn and pytest. I'll add scikit-learn, XGBoost, SHAP, Plotly and Streamlit when a phase needs them. SQL Server is optional, and I'll only use it if the final design has a real need for a database.

## Project structure

```
customer-intelligence-platform/
├── data/
│   ├── raw/          # original Kaggle CSVs (not committed)
│   ├── interim/      # cleaned but not model-ready data
│   └── processed/    # model-ready data
├── docs/             # data quality report, EDA report, roadmap, decision log
├── notebooks/        # exploration notebooks
├── reports/
│   ├── audit/                 # Phase 1 tables
│   ├── statistical_analysis/  # Phase 2 test results and summary.json
│   └── eda/                   # Phase 2 figures and tables
├── scripts/          # run_audit.py, run_statistical_analysis.py, run_eda.py
├── src/churn/        # data.py, audit.py, statistical_analysis.py, eda.py
└── tests/            # pytest unit tests
```

I'll add folders for models and the dashboard in the phases that need them.

## How to run

First download the two CSV files into `data/raw/` (see [data/README.md](data/README.md)). Then, from the project folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\run_audit.py
.\.venv\Scripts\python.exe scripts\run_statistical_analysis.py
.\.venv\Scripts\python.exe scripts\run_eda.py
.\.venv\Scripts\python.exe -m pytest
```

All scripts only read `data/raw/`, and write to `reports/`. Running them again gives byte-identical outputs. The statistics script and the EDA script each take about 75 seconds.
