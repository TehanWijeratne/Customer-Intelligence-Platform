# Customer Intelligence Platform – Customer Churn Prediction & Retention Analytics

I'm building this project to learn how a churn project works from start to finish: checking the data, exploring it, testing patterns statistically, building and comparing models, explaining their predictions, and showing the results in a dashboard.

**Current status: Phase 1 (project setup and data audit) is done.** I haven't trained or evaluated any models yet.

## Objectives

- Understand which customer characteristics are associated with churn in this dataset.
- Predict each customer's probability of churning.
- Compare several machine learning models fairly on the same validation setup.
- Explain individual predictions with SHAP.
- Group customers into risk bands to support retention planning.
- Present the results in an interactive Streamlit dashboard.

## Data

I use the [Customer Churn Dataset](https://www.kaggle.com/datasets/muhammadshahidazeem/customer-churn-dataset) from Kaggle. It has a training file with 440,833 rows and a test file with 64,374 rows, and each has 12 columns including a binary `Churn` target. The raw files aren't stored in this repository. See [data/README.md](data/README.md) for how to download them.

The data is very clean: one empty row, no duplicates, no outliers. However, the audit found problems that shape the rest of the project:

- In the training file, five simple cut-offs fully decide the label. A rule built from them gets 96.9% accuracy on the training file, but only 53.3% on the test file.
- `CustomerID` and row order are linked to the label in both files, so the ID can't be used as a feature, and splits have to be shuffled.
- In the training file, decimals in `Total Spend` are linked to the label. The test file has no decimals.
- The test file has different distributions and different feature–churn relationships, so it isn't a holdout from the same population.

The full audit, with each claim marked as verified or assumed, is in [docs/01_data_quality_report.md](docs/01_data_quality_report.md).

The dataset belongs to its Kaggle author and is shared under the licence shown on its Kaggle page. This repository only contains code and summary tables, not the data itself.

## Planned methodology

1. **Data audit**: structure, quality, leakage checks, train/test comparison (done).
2. **Exploratory and statistical analysis**: churn rates by feature, with significance tests and effect sizes.
3. **Preprocessing and feature engineering** inside scikit-learn pipelines, so nothing is fitted on validation or test data.
4. **Modelling**: a baseline first, then logistic regression, tree-based models and XGBoost, compared with stratified cross-validation and a fixed random seed.
5. **Evaluation**: ROC-AUC, PR-AUC, precision, recall, F1, calibration, plus a separate check on the test file.
6. **Explainability**: SHAP values for global and individual explanations.
7. **Risk scoring and retention analysis**: risk bands and their profiles.
8. **Dashboard**: Streamlit app.

The full plan, with what each phase needs before it counts as done, is in [docs/ROADMAP.md](docs/ROADMAP.md).

## Technology

Python 3.12, pandas, NumPy and pytest are in use now. I'll add SciPy, statsmodels, scikit-learn, XGBoost, SHAP, Matplotlib, Seaborn, Plotly and Streamlit when a phase needs them. SQL Server is optional, and I'll only use it if the final design has a real need for a database.

## Project structure

```
customer-intelligence-platform/
├── data/
│   ├── raw/          # original Kaggle CSVs (not committed)
│   ├── interim/      # cleaned but not model-ready data
│   └── processed/    # model-ready data
├── docs/             # data quality report, roadmap, decision log
├── notebooks/        # exploration notebooks (from Phase 2)
├── reports/
│   └── audit/        # tables produced by the audit script
├── scripts/          # runnable entry points (run_audit.py)
├── src/churn/        # reusable project code (audit.py)
└── tests/            # pytest unit tests
```

I'll add folders for models and the dashboard in the phases that need them.

## How to run

First download the two CSV files into `data/raw/` (see [data/README.md](data/README.md)). Then, from the project folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\run_audit.py
.\.venv\Scripts\python.exe -m pytest
```

The audit script reads `data/raw/` and writes its tables to `reports/audit/`.
