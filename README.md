# Customer Intelligence Platform – Customer Churn Prediction & Explainability

I built an end-to-end churn project on a public Kaggle dataset: a data audit, statistical analysis, model development, SHAP explainability, and a seven-page Streamlit app that presents the results. The tuned models score almost perfectly, and most of the work went into finding out why. The labels follow simple rules, the two files contradict each other, and the near-perfect scores describe the dataset rather than a model that would predict real churn.

**Status:** Phases 1–4 and the Streamlit app (Phase 6) are complete. The A vs B comparison is Stage 5 of Phase 4, not the separate Phase 5. Phase 5 (risk scoring and retention) hasn't been started, and the app isn't deployed; it runs locally from a fresh clone, without downloading the data.

**Built with:** Python 3.12, pandas, SciPy, statsmodels, scikit-learn, XGBoost, SHAP, Streamlit, Plotly and pytest ([full list](#technology-stack)).

![Executive Overview page of the Streamlit app, showing the project summary and the key figures for Experiments A and B side by side](docs/images/01-executive-overview.png)

## Contents

- [Key findings](#key-findings)
- [Two separate experiments](#two-separate-experiments)
- [Try the app](#try-the-app)
- [The seven pages](#the-seven-pages)
- [Screenshots](#screenshots)
- [Methodology](#methodology)
- [Model results](#model-results)
- [Explainability and the A vs B comparison](#explainability-and-the-a-vs-b-comparison)
- [Limitations](#limitations)
- [Technology stack](#technology-stack)
- [Repository structure](#repository-structure)
- [Where to read more](#where-to-read-more)
- [Reproducing the research](#reproducing-the-research)
- [Tests](#tests)
- [Data source and licence](#data-source-and-licence)
- [Future work](#future-work)

## Key findings

- **The scores are near-perfect, and that's a warning sign.** The tuned random forest makes 8 wrong predictions in 88,167 holdout rows in Experiment A and 4 in 12,875 in Experiment B. Error rates this low are unusual for churn data, where behaviour is noisy and labels are rarely a near-exact function of the recorded features.
- **The validation checks found no evidence of train/holdout leakage.** Refitting the final model on shuffled labels drops its validation ROC-AUC to 0.50 in both experiments, no holdout row duplicates a training row, and cross-validation and holdout scores agree to within 0.003.
- **The training labels follow simple rules.** Nine yes/no rules reproduce 99.997% of the training labels. The same rules match only 50.3% of the testing file's labels, worse than labelling everyone "stayed" (52.6%).
- **The data shows signs of being generated.** `CustomerID` order is linked to churn, most likely because the rows are grouped by label (within each class the ID is unrelated to every feature), and decimals in `Total Spend` mark a batch of rows, not churn.
- **The two files behave like different populations.** Feature distributions shift, Tenure's link with churn reverses, and the SHAP importance rankings of the two final models correlate at only ρ = 0.19.
- **The explanations match the data, not real customer behaviour.** Within each experiment, effect sizes, permutation importance and SHAP put the features in almost the same order (ρ = 0.98–1.00), and the largest SHAP and partial-dependence steps fall on the same cut-offs the raw data shows. The models have learned each file's rules.

None of this makes the models fit for real-world churn prediction. What the project shows is a workflow that checks its own results.

## Two separate experiments

The Kaggle dataset comes as a training file and a testing file. Because they contradict each other, I treat them as two separate experiments (decision "Option C" in the [roadmap](docs/ROADMAP.md)):

| | Experiment A | Experiment B |
|---|---|---|
| Data | Training file, 440,832 rows | Testing file, 64,374 rows |
| Churn rate | 56.7% | 47.4% |
| Own split, CV, tuning and holdout | Yes | Yes |
| Decision threshold (max F1 on out-of-fold predictions) | 0.18 | 0.47 |

Each experiment has its own model, holdout and threshold. They are never pooled, and **B is not a validation of A**: I don't use the testing file as a check on the model from the training file. Where I put them side by side, I compare the direction of a pattern, not the raw numbers.

## Try the app

The app reads the saved outputs in `reports/` and the two final models in `models/`, so it needs neither the raw data nor the research scripts. It needs Python 3.12; the pinned scikit-learn 1.9.1 is required to load the saved models.

**Windows (PowerShell)**

```powershell
git clone https://github.com/TehanWijeratne/Customer-Intelligence-Platform.git
cd Customer-Intelligence-Platform
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

**macOS / Linux**

```bash
git clone https://github.com/TehanWijeratne/Customer-Intelligence-Platform.git
cd Customer-Intelligence-Platform
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app/streamlit_app.py
```

Streamlit prints a local address (usually `http://localhost:8501`) to open in a browser. The app works offline: it makes no network calls, doesn't send usage statistics, and doesn't save the values you type into the Prediction Laboratory; they last only for your current session.

It's an educational demonstration. It isn't a production system, and it isn't a tool for decisions about real customers.

## The seven pages

Every claim in the app carries a label for the kind of evidence behind it: **observed**, **statistical**, **model-derived**, or a **hypothesis** I haven't tested. Every number is read from a saved output file, named under the block that shows it.

| Page | What it shows |
|---|---|
| Executive Overview | What I set out to do, the main findings, and why the data looks generated |
| Data Intelligence | Data quality, each feature's link with churn and the statistical tests, for each file |
| Model Performance | How the models were compared and chosen, with holdout scores, thresholds and calibration |
| Model Explainability | SHAP importance, partial dependence and interactions, as patterns across many rows |
| Experiment A vs B | The two experiments side by side, each described by its own file |
| Prediction Laboratory | Values for a hypothetical customer, scored by each saved model after its checks pass |
| Methodology & Limitations | How the work was done and what the results can't support |

### Prediction Laboratory

You enter one set of values for a hypothetical customer, and each final model scores it separately, in its own tab, against its own threshold. The output is a model score, not a calibrated churn risk. There are no presets based on real customers and no per-customer SHAP explanations.

Before the Laboratory uses a model, the app checks it against [`app/model_manifest.json`](app/model_manifest.json):

- scikit-learn must be version 1.9.1;
- the file's SHA-256 fingerprint must match before the file is loaded;
- the pipeline, including the custom `SpendPrecision` step, and the threshold (0.18 for A, 0.47 for B) must match;
- the model must reproduce its recorded outputs for 32 made-up reference inputs to within 1e-6, with the same class at 0.5 and at its threshold.

None of the reference inputs equals a row in either Kaggle file. Matching them only shows that the model behaves exactly like the original; it says nothing about accuracy. If any check fails, the Laboratory turns that model off and says why.

## Screenshots

All screenshots are from the running app in a 1440 × 900 browser window, using the saved results and the Laboratory's example values (a made-up customer). The gallery images are cropped to the page content, without the sidebar.

<table>
  <tr>
    <td width="50%"><img src="docs/images/02-data-intelligence-age.png" alt="Data Intelligence, Features tab: rows and churn rate by Age band in Experiment A, with churn jumping to 100% above age 50"></td>
    <td width="50%"><img src="docs/images/03-model-performance-holdout.png" alt="Model Performance, Holdout tab: Experiment A holdout scores for the majority-class baseline, logistic regression and the tuned random forest"></td>
  </tr>
  <tr>
    <td><b>Data Intelligence.</b> Churn rate by Age band in Experiment A: the jump above 50 is one of the rule-like cut-offs.</td>
    <td><b>Model Performance.</b> Holdout scores in Experiment A, with the baselines for comparison.</td>
  </tr>
  <tr>
    <td><img src="docs/images/04-explainability-shap-importance.png" alt="Model Explainability, Global importance tab: mean absolute SHAP value with 95% intervals for the ten features of the Experiment A model"></td>
    <td><img src="docs/images/05-experiment-a-vs-b-shap.png" alt="Experiment A vs B, Explainability tab: mean absolute SHAP value per feature for each experiment's own model, side by side"></td>
  </tr>
  <tr>
    <td><b>Model Explainability.</b> Mean |SHAP| with bootstrap 95% intervals for the Experiment A model.</td>
    <td><b>Experiment A vs B.</b> Each model's own SHAP importance; the rankings differ (ρ = 0.19).</td>
  </tr>
  <tr>
    <td colspan="2"><img src="docs/images/06-prediction-laboratory.png" alt="Prediction Laboratory: the two models score the same hypothetical values separately; Model A outputs 1.000 (churn class at threshold 0.18) and Model B outputs 0.000 (no churn class at threshold 0.47)"></td>
  </tr>
  <tr>
    <td colspan="2"><b>Prediction Laboratory.</b> The same example values scored by each model on its own: Model A puts them in the churn class and Model B in the no-churn class. Neither output is a real-world risk.</td>
  </tr>
</table>

## Methodology

| Phase | What I did | Report |
|---|---|---|
| 1. Data audit | Structure, quality, missing values, duplicates, leakage checks, training vs testing file comparison | [docs/01_data_quality_report.md](docs/01_data_quality_report.md) |
| 2. EDA and statistics | Churn rates by feature; chi-square and Mann–Whitney tests with effect sizes, 95% confidence intervals and Holm correction; investigation of the rule-like labels, ID ordering and the `Total Spend` decimals | [docs/02_exploratory_data_analysis.md](docs/02_exploratory_data_analysis.md) |
| 3. Models | Preprocessing inside scikit-learn pipelines, so nothing is fitted on validation or holdout data. Dummy and logistic regression baselines, then a decision tree, random forest, HistGradientBoosting and XGBoost, compared with stratified 5-fold cross-validation and a fixed seed, then light tuning. PR-AUC, ROC-AUC, precision, recall, F1 and calibration, each on its own holdout | [docs/03_model_development.md](docs/03_model_development.md) |
| 4. Explainability | TreeSHAP (path-dependent and interventional), SHAP interaction values, partial dependence and ICE curves, and how far single features move predictions across the threshold. Stage 5 of Phase 4 compares Experiments A and B | [Stage 4](reports/explainability/stage4_methods_and_results.md), [Stage 5](reports/explainability/stage5_comparative_report.md) |
| 6. App | Streamlit app that reads the saved outputs and never writes or retrains | [docs/06_application_architecture.md](docs/06_application_architecture.md) |

The document numbers follow the phases. There is no `docs/04` or `docs/05`: the Phase 4 reports are kept with their outputs in `reports/explainability/`, and Phase 5 hasn't been started.

## Model results

Each experiment has its own 80/20 split, 5-fold cross-validation on the 80%, and a holdout scored once at the end. Holdout scores:

| | Experiment A (training file) | Experiment B (testing file) |
|---|---|---|
| Majority-class dummy, PR-AUC | 0.567 | 0.474 |
| Logistic regression, PR-AUC / F1 | 0.974 / 0.904 | 0.893 / 0.819 |
| Final model (tuned random forest), PR-AUC / F1 | 1.000 / 0.9999 | 1.000 / 0.9997 |
| Final model, wrong predictions | 8 of 88,167 | 4 of 12,875 |

These scores describe how well a tree model recovers the rules behind each file's labels, not how well churn can be predicted. Cross-validation can't separate the tree models, and tuning changed nothing. The linear baseline shows how differently the files are built: its holdout error rate is 10.7% in A and 17.3% in B.

The two files lead the models in different directions. Contract Length dominates logistic regression in A, Payment Delay is the most important feature in B, and Tenure's effect changes sign between the files. Truncating or rounding `Total Spend` made no difference, so I kept the original values.

## Explainability and the A vs B comparison

All Phase 4 results describe how the saved models behave. None of them says why customers churn.

- **Different top features.** The top three features by mean |SHAP| are Support Calls, Total Spend and Contract Length in A, and Payment Delay, Support Calls and Tenure in B.
- **Rankings agree within each file and differ across files.** Within each experiment, Phase 2 effect sizes (no model), Phase 3 permutation importance and Phase 4 SHAP give almost the same order (ρ = 0.98–1.00). Across the two experiments, the SHAP rankings correlate at ρ = 0.19. These cover only 10 features, so they are descriptive, not formal tests.
- **The models learned each file's cut-offs.** For every numeric feature with a real churn-rate step, the largest SHAP step and the largest partial-dependence step fall on the same pair of values as the largest step in the raw data: 6 of 6 features in A and 5 of 6 in B. The cut-offs differ between files, for example Payment Delay 20→21 in A and 15→16 in B.
- **The average curve hides most of the picture.** For every feature included, partial dependence hides that most rows don't move at the largest step while some move by almost the full probability range. In A, for example, 10.1% of rows go up, not down, when Total Spend goes from 500 to 501.
- **The two SHAP methods agree in B and disagree in A.** Path-dependent and interventional SHAP rank the features identically in B (ρ = 1.00) and disagree on four features in A. I suspect feature dependence (largest feature–feature |ρ| 0.20 in A, 0.06 in B), but I haven't tested this.
- **Threshold sensitivity runs in opposite directions.** In A, every predicted-stay row can be pushed over the 0.18 threshold by changing one feature, but 886 of 1,134 predicted-churn rows can't be pulled back by any single feature. B shows roughly the opposite. These are distances inside each model, not realistic customer changes or recommendations.

I studied 25 individual cases during Phase 4. They stay private: the repository and the app show only patterns across many rows.

## Limitations

- **Not validated for real-world use.** The labels behave like the output of rules, the dataset has no documentation, the two files contradict each other, and there's no independent real-world data to validate against.
- **Associations, not causes.** The statistical tests and explanations describe associations in these files. Changing a feature in the Prediction Laboratory shows what the model outputs, not what a customer would do.
- **Model scores aren't risks.** The probabilities aren't calibrated real-world churn risks, and the thresholds were chosen to maximise F1, not from business costs.
- **The rules are exploratory.** I found them by searching the training file. They help describe the data; they are not business rules.
- **A and B stay separate.** B is not a check on A, and their numbers aren't pooled.
- **Some files stay private.** The 25 internal cases, their per-case SHAP values and figures, the threshold-crossing case tables and figures, and the row-level sample tables are not in the repository. One app check and 37 tests need them, so in a clone they are reported as not run.

## Technology stack

Versions are pinned in [requirements.txt](requirements.txt) and tested with Python 3.12.

| Purpose | Libraries |
|---|---|
| Data handling | pandas 3.1.2, NumPy 2.5.5 |
| Statistics | SciPy 1.18.1, statsmodels 0.15.0 |
| Research charts | Matplotlib 3.11.2, Seaborn 0.13.2 |
| Modelling | scikit-learn 1.9.1, XGBoost 3.4.1, joblib 1.6.0 |
| Explainability | SHAP 0.54.1 |
| App | Streamlit 1.68.0, Plotly 7.2.0 |
| Testing | pytest 9.2.0 |

There's no database: the app reads flat files (CSV, JSON and PNG) from `reports/`.

## Repository structure

```
customer-intelligence-platform/
├── app/                  # Streamlit app: reads reports/ and models/, never writes
│   ├── streamlit_app.py  # entry point and navigation
│   ├── model_manifest.json  # fingerprints and checks for the two final models
│   ├── core/             # loading and checking saved outputs, model checks, prediction
│   ├── ui/               # theme, charts and page components
│   ├── views/            # one module per page
│   └── tools/            # reference inputs and the offline manifest writer
├── .streamlit/           # app theme and privacy settings (no secrets)
├── data/                 # data/README.md explains how to download the raw files
├── docs/                 # Phase 1-3 reports, app architecture, roadmap and decision log
├── models/               # the two final models (all other fitted models stay local)
├── reports/
│   ├── audit/                 # Phase 1 tables
│   ├── statistical_analysis/  # Phase 2 tests, rule searches and summary.json
│   ├── eda/                   # Phase 2 figures and tables
│   ├── models/                # Phase 3: experiment_a/, experiment_b/, comparison/
│   └── explainability/        # Phase 4: per-experiment outputs, comparison, Stage 4 and 5 reports
├── scripts/              # one script per research step (see below)
├── src/churn/            # research code: data, audit, statistics, EDA, preprocessing,
│                         # training, evaluation, comparison, explainability
└── tests/                # pytest tests; tests/app/ covers the app
```

`data/interim/`, `data/processed/` and `notebooks/` are empty placeholders. `data/raw/` isn't in the repository: the raw CSVs are kept out, and [data/README.md](data/README.md) says where to put them.

## Where to read more

| Topic | Document |
|---|---|
| Plan, decision log and phase status | [docs/ROADMAP.md](docs/ROADMAP.md) |
| Data audit | [docs/01_data_quality_report.md](docs/01_data_quality_report.md) |
| EDA and statistical tests | [docs/02_exploratory_data_analysis.md](docs/02_exploratory_data_analysis.md) |
| Model development and evaluation | [docs/03_model_development.md](docs/03_model_development.md) |
| SHAP interactions, PDP/ICE and threshold crossing | [reports/explainability/stage4_methods_and_results.md](reports/explainability/stage4_methods_and_results.md) |
| Experiment A vs B comparison and suitability | [reports/explainability/stage5_comparative_report.md](reports/explainability/stage5_comparative_report.md) |
| App design and decisions | [docs/06_application_architecture.md](docs/06_application_architecture.md) |
| Downloading the data | [data/README.md](data/README.md) |

## Reproducing the research

The app doesn't need this. To rerun the research, first download the two CSV files into `data/raw/` (see [data/README.md](data/README.md)). Then, after creating the environment as in [Try the app](#try-the-app), run from the project folder in PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts\run_audit.py
.\.venv\Scripts\python.exe scripts\run_statistical_analysis.py
.\.venv\Scripts\python.exe scripts\run_eda.py
.\.venv\Scripts\python.exe scripts\run_experiment_a.py
.\.venv\Scripts\python.exe scripts\run_experiment_b.py
.\.venv\Scripts\python.exe scripts\run_model_comparison.py
.\.venv\Scripts\python.exe scripts\run_explainability.py
.\.venv\Scripts\python.exe scripts\run_explainability_comparison.py
```

On macOS or Linux, use `.venv/bin/python` and forward slashes.

All scripts only read `data/raw/` and write to `reports/`, plus `models/` for the fitted pipelines. Running them again gives byte-identical reports. The statistics and EDA scripts take about 75 seconds each. Experiment A takes about an hour on a 4-core laptop, mostly the random forest tuning, and Experiment B about 8 minutes.

Rerunning the Experiment A or B script also overwrites the committed model file. The app only accepts a model whose fingerprint matches the original, so if the new file's bytes differ in any way, the Prediction Laboratory turns that model off. To check the two fingerprints yourself:

```powershell
Get-FileHash models\experiment_a\random_forest_tuned.joblib -Algorithm SHA256
Get-FileHash models\experiment_b\random_forest_tuned.joblib -Algorithm SHA256
```

On macOS or Linux: `shasum -a 256 models/experiment_*/random_forest_tuned.joblib`. They should match `app/model_manifest.json`:

- A: `3fa4e324cb8e5d04bf06b4e65e0ed21c069c330e1a56c33825c66e78a9d077f5`
- B: `c71b34e10509803cc28be04782ceb00ee63abc4d7351cd316019d096e3cd2833`

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

```bash
.venv/bin/python -m pytest
```

There are 567 test functions, which run as 1,078 tests once parametrised. They cover the research code (data loading, audit, statistics, EDA, preprocessing, training, evaluation, explainability) and the app: every page renders, numbers match their saved sources, model checks fail safely, no protected file is written, and none of the private cases is shown.

| Environment | Passed | Skipped | Failed |
|---|---|---|---|
| My development copy, with the internal files and raw data | 1,078 | 0 | 0 |
| A fresh clone | 1,039 | 39 | 0 |

In a fresh clone, 39 tests skip and give their reason: 37 need the private internal-case files and 2 need the raw Kaggle data, neither of which is in the repository. Skipped tests didn't fail; they couldn't run without those files. On my own copy I make a missing file fail the test instead of skipping it:

```powershell
$env:CIP_REQUIRE_INTERNAL = "1"
.\.venv\Scripts\python.exe -m pytest
```

```bash
CIP_REQUIRE_INTERNAL=1 .venv/bin/python -m pytest
```

## Data source and licence

I use the [Customer Churn Dataset](https://www.kaggle.com/datasets/muhammadshahidazeem/customer-churn-dataset) from Kaggle: a training file with 440,833 rows and a testing file with 64,374 rows, each with 12 columns including a binary `Churn` target. One fully empty row in the training file is removed in cleaning. The dataset belongs to its Kaggle author and is shared under the licence shown on its Kaggle page. This repository contains code, summary tables and figures, not the data itself.

There's no LICENSE file in this repository, and I haven't chosen a licence for the code.

## Future work

- **Phase 5, risk scoring and retention analysis:** not started. If it goes ahead, it would group customers into risk bands and profile them. The app doesn't do retention analysis.
- **Deployment:** not started. The app runs locally only.
- **A test on real data:** the workflow would only say something about churn if it were applied to a documented, real-world dataset.
