# Phase 6: Application architecture and implementation plan

**Customer Intelligence Platform – Customer Churn Prediction & Explainability**

This document plans the Streamlit application. When it was written it was a plan only:
no application code had been written, no model had been retrained or changed, and no
Phase 1–4 output had been modified. Decisions D1–D8 were approved on 5 December 2026
(section 13). Steps 6.1 to 6.8 have since been built (section 11); the changes made
during steps 6.2 to 6.8 are listed in sections 13.1 to 13.7. Section 13.8 records how
the two final models were added to the repository (Option E, decision D3) on
6 December 2026.

Everything in section 1 was checked against the repository on 5 December 2026. Where
something mentioned in earlier work doesn't exist, I say so.

Contents
1. What the repository contains today
2. What the application is for, and what it is not
3. Architecture
4. Directory structure
5. Navigation and page-by-page specification
6. Data and model integration
7. UI/UX design specification
8. Responsible presentation rules
9. Testing strategy
10. Deployment plan
11. Implementation roadmap
12. Technical risks
13. Decisions that need approval

---

## 1. What the repository contains today

### 1.1 Code

| Location | Contents | Notes for the app |
|---|---|---|
| `src/churn/` | 14 modules: `data`, `audit`, `statistical_analysis`, `eda`, `preprocessing`, `model_training`, `model_evaluation`, `experiment`, `model_comparison`, `explainability`, `explainability_effects`, `explainability_plots`, `explainability_comparison`, `__init__` | The research package. It is not installed; scripts and tests add `src/` to `sys.path` (`tests/conftest.py`). |
| `scripts/` | 9 run scripts (audit, statistics, EDA, experiments A and B, model comparison, explainability, comparison, SHAP benchmark) | Each one reads `data/raw/` or saved outputs and writes to `reports/` (and `models/`). |
| `tests/` | 14 test modules, 156 tests, all passing | Unit tests plus tests that read saved outputs. |
| `notebooks/` | Empty (`.gitkeep` only) | – |

Facts that matter for the app:

- **The saved models need the `churn` package to load.** The pickled pipeline contains
  `churn.preprocessing.SpendPrecision`. Unpickling fails unless `src/` is importable. I
  confirmed this by loading `models/experiment_a/random_forest_tuned.joblib`.
- **`churn.data.load_dataset` reads the raw CSVs**, and
  `churn.explainability.load_verified_experiment` rebuilds the holdout from them. Neither
  can run where the raw data is absent, such as on a public host.
- **`churn.explainability.make_explainer` and `explain`** already compute TreeSHAP on the
  probability scale with an additivity check (tolerance 1e-6). The app can reuse them
  for live explanations. Importing `churn.explainability` also pulls in `experiment`,
  `eda`, `statistical_analysis` and their libraries (seaborn, statsmodels). The import
  took about 1 second after scikit-learn was loaded.
- **Feature definitions live in `churn.data`** (`NUMERIC_FEATURES`,
  `CATEGORICAL_FEATURES`, `ID_COL`) and `churn.preprocessing.FEATURES`. The app should
  import these, not redefine them.
- **Colours already used in every saved figure** (`churn.eda`): Experiment A teal
  `#2A9D8F`, Experiment B purple `#8E5EA2`, stayed blue `#4C72B0`, churned orange
  `#DD8452`.

### 1.2 Models

| File | Size | Role |
|---|---|---|
| `models/experiment_a/random_forest_tuned.joblib` | 9.7 MB | Final model A (threshold 0.18) |
| `models/experiment_b/random_forest_tuned.joblib` | 7.7 MB | Final model B (threshold 0.47) |
| `models/experiment_*/logistic_regression.joblib` | 5.6 KB each | Baselines |
| `models/experiment_*/dummy_majority.joblib` | 4.6 KB each | Baselines |

- Both final models are `Pipeline(preprocess -> model)` with a `RandomForestClassifier`
  (200 trees, max_depth 20, max_features 0.5, min_samples_leaf 2, random_state 42).
- The final choice and thresholds come from `reports/models/experiment_*/selection.json`
  and `metrics.json`. They are summarised in `reports/models/comparison/comparison_summary.json`.
- **`models/` is git-ignored** (`.gitignore`: `models/*`, `*.joblib`). The models exist
  only on this computer. Rebuilding them takes about an hour for A (README).
  *Update, 6 December 2026:* a `.gitignore` exception now lets the two
  `random_forest_tuned.joblib` files into the repository (section 13.8). The baselines
  stay ignored.
- They were saved with scikit-learn 1.9.1. A pickle generally needs the same
  scikit-learn version to load safely.

Measured on this laptop, after the libraries were imported:

| Step | Time |
|---|---|
| Load one final model | about 0.1 s (8.8 s on the first, cold load, including imports) |
| Memory of model A in Python | about 77 MB |
| `predict_proba` for one row | about 0.06 s |
| Path-dependent SHAP for the 14 saved A cases | 0.5 s (about 0.03 s per row; Stage 1 benchmark: 0.033 s per row) |

I also re-scored the saved Stage 3 cases (`local_cases.csv`) with the loaded models. The
predicted probabilities match the saved ones exactly for all 14 A and 11 B cases. The
largest additivity error was 4e-15. These cases can serve as a check that the app's
models and explanations are exactly the research ones (section 9).

### 1.3 Saved outputs

| Folder | Files | In Git? | What it holds |
|---|---|---|---|
| `reports/audit/` | 20 | yes | Phase 1 profiles, churn rate by value (binned), numeric summaries, file comparison |
| `reports/statistical_analysis/` | 39 + `summary.json` | yes | Phase 2 tests, effect sizes with CIs, rules, ID and spend checks, shift |
| `reports/eda/` | 17 figures, 14 tables | yes | Phase 2 charts and tables |
| `reports/models/` | per experiment: 25 tables, 12 figures, `config`, `metrics`, `selection`, `leakage_checks`, `spend_decision`; plus `comparison/` | yes (except `run.log`, git-ignored) | Phase 3 CV, holdout, calibration, thresholds, importance |
| `reports/explainability/` | A: 27 tables, 45 figures, 5 JSON; B: 22 tables, 39 figures, 5 JSON; `comparison/`: 11 tables, 5 figures; benchmark; 2 Markdown reports | **no (untracked)** | Phase 4 SHAP, PDP/ICE, local cases, interactions, threshold crossing, A vs B comparison |

What the saved outputs do **not** include:

- **ROC and precision-recall curve points.** Only the figure `holdout_roc_pr.png` exists.
  Holdout predictions weren't saved. An interactive ROC/PR chart would need either the PNG
  or a new export step (decision D5).
- **Individual ICE lines.** `pdp_values.csv` holds the average curve and subgroup curves.
  The ICE lines exist only in the PNGs.
- **Row-level distributions.** `reports/audit/*_churn_rate_by_value.csv` has binned
  counts and churn rates, which are enough for distribution and churn-rate charts.

Row-level content in the outputs:

- `reports/explainability/experiment_*/tables/` has row-level samples of the dataset:
  - `shap_values_sample.csv` (2,000 rows);
  - `threshold_crossing_sample.csv`;
  - `interaction_values_sample.csv`;
  - the 25 Stage 3 cases in `local_cases.csv`.
- They contain feature values and labels but no `CustomerID`. The column is named
  `sample_row` (0–1999).
- No customer's record appears with its ID. `CustomerID` appears as a column name in
  the profile and schema tables, and in `audit/*_rows_with_missing.csv`, whose only row
  (A) is the empty row with no ID. ID *values* appear only as ranges and boundaries in
  a few Phase 1–3 summaries (ID bands, the lowest and highest ID in each split, where the
  longest label runs start and end). The app's registry leaves the `rows_with_missing`
  files out, and its ID-column guard drops any identifier column on load.

### 1.4 Documentation

- `README.md` – **out of date**: says "Phase 3 is done. Next is explainability".
- `docs/ROADMAP.md` – **out of date**: Phase 4 is marked "Next".
  - The ROADMAP numbers the phases as 4 Explainability, 5 Risk scoring and retention,
    6 Dashboard, 7 Final documentation.
  - The work you call Phases 4 and 5 (explainability, then the comparative research) was
    run as Phase 4, Stages 1–5. See decision D1.
- `docs/01_…`, `02_…`, `03_…` – reports for Phases 1–3.
- There is no `docs/04_…` file. The Phase 4 write-ups are
  `reports/explainability/stage4_methods_and_results.md` and
  `reports/explainability/stage5_comparative_report.md`.
- `data/README.md` – how to download the data. The raw data is not committed, because
  of its size and the Kaggle licence.

### 1.5 Dependencies

- `requirements.txt` pins pandas 3.1.2, NumPy 2.5.5, SciPy 1.18.1, statsmodels 0.15.0,
  Matplotlib 3.11.2, seaborn 0.13.2, scikit-learn 1.9.1, XGBoost 3.4.1, joblib 1.6.0,
  SHAP 0.54.1 and pytest 9.2.0, with Python 3.12.
- **Streamlit and Plotly are not installed.** The file says they will be added in the
  phase that first needs them.

### 1.6 Git state

There are three commits (Phases 1–3). Phase 4 (code, tests, outputs) and the
`requirements.txt` change are uncommitted, as you asked. A public deployment would need
them in the repository (section 10).

---

## 2. What the application is for, and what it is not

**For:** presenting the research as it stands. That means the data audit, the
statistical findings, the models and their evaluation, the explanations, and the A vs B
comparison, together with their limitations. It also lets a visitor try the saved models
on hypothetical inputs.

**Not for:**
- scoring real customers;
- recommending retention actions;
- creating new findings.

The app is a reader of saved outputs. It does no new analysis, except two things that the
Prediction Laboratory does for one hypothetical input at a time:
- predicting with a saved model;
- explaining that prediction with the same SHAP code as Phase 4.

**The subtitle.** The original subtitle said "Retention Analytics", but the project has
no retention analysis. The ROADMAP's Phase 5 (risk scoring and retention) hasn't been
started. The subtitle is now "Customer Churn Prediction & Explainability" (decision D2),
and the app doesn't present retention analysis as something it does.

---

## 3. Architecture

### 3.1 Layers

```
   Research pipeline (unchanged)                     Application (new, read-only)
 ┌───────────────────────────────┐      ┌──────────────────────────────────────────────┐
 │ data/raw/*.csv                │      │ app/streamlit_app.py   entry point, navigation│
 │   ↓ scripts/run_*.py          │      │      ↓                                        │
 │ src/churn/*  (research code)  │      │ app/views/*            one module per page    │
 │   ↓                           │      │      ↓ uses                                   │
 │ reports/**  (tables, JSON,    │ ───► │ app/ui/*               theme, components,     │
 │              figures, notes)  │ read │                        Plotly chart builders  │
 │ models/**   (joblib)          │ only │      ↓ uses                                   │
 └───────────────────────────────┘      │ app/core/*             no Streamlit imports:  │
               ▲                        │   artefacts, facts, models, inputs, predict   │
               │ imports (FEATURES,     │                                               │
               │ SpendPrecision, SHAP)  │                                               │
               └────────────────────────┴───────────────────────────────────────────────┘
```

Rules:

1. **One-way dependency.** `app/` may import from `src/churn/`. `src/churn/` never
   imports from `app/`. No research module is edited for the app.
2. **Read-only.** The app never writes to `reports/`, `models/` or `data/`. A test
   enforces this (section 9).
3. **No raw data at run time.** Every chart comes from saved outputs, so the app works
   where the Kaggle CSVs aren't present. This also avoids redistributing the raw files.
4. **`app/core` has no Streamlit import.** All logic (loading, checks, numbers,
   validation, prediction) can be unit-tested with plain pytest. `app/views` only arranges
   things on the page.

### 3.2 Why Streamlit-only, with no API or database

| Option | Verdict | Reason |
|---|---|---|
| Streamlit app reading files | **Chosen** | All results are small files (22 MB of reports, 17 MB of final models). Nothing is written by users. |
| Add a FastAPI service for predictions | Rejected | Two processes to host and test, for one prediction at a time that takes about 0.1 s in-process. |
| SQL Server or SQLite | Rejected | There is nothing to query or store. The ROADMAP already said a database would only be added for a clear need. |
| Docker | Not needed for Streamlit Community Cloud | Could be added later if a different host needs it. |

### 3.3 Reusing research code, not duplicating it

| Need | Reuse | New app code |
|---|---|---|
| Feature names, types, categories | `churn.data`, `churn.preprocessing.FEATURES`, `churn.eda.CATEGORY_ORDER` | – |
| Loading a pipeline | `churn.explainability.load_pipeline` (shape and fitted checks) | Hash check against a manifest before loading |
| Prediction | `pipe.predict_proba` via `churn.model_training.churn_proba` | Input validation |
| Live SHAP | `churn.explainability.make_explainer("path_dependent")`, `explain`, `group_onehot` | Formatting for display |
| Everything else | Saved tables, JSON and figures | Plotly figures drawn from the saved tables |

The app does not call `load_verified_experiment`, because that needs the raw data.
Instead it checks the models against the saved Stage 3 cases (section 6.3), which gives
the same guarantee without the data.

### 3.4 Plotly or saved images

| Content | Choice | Reason |
|---|---|---|
| Bars, lines and tables that have a saved table behind them (importance with CIs, metrics, calibration, threshold curve, churn rate by value, effect sizes, PDP average and subgroup curves, rank agreement, waterfalls of the saved cases, crossing summaries) | **Plotly**, drawn from the saved CSV | Hover values, consistent styling, light to draw |
| Beeswarm, ICE lines, interaction heatmaps and detail panels, dependence scatter plots, ROC/PR curves | **Saved PNG** from Phases 2–4 | The data behind them isn't saved, or redrawing them would repeat Phase 4 work. The PNGs are already checked. |
| Prediction Laboratory | **Plotly**, live | The input changes |

Every PNG is shown with a short caption and the path of its source file.

### 3.5 Loading and caching

| What | Streamlit cache | Loaded when |
|---|---|---|
| CSV and JSON tables | `st.cache_data` | First use on a page |
| PNG figures | not cached (the browser caches them) | On display |
| `facts` (headline numbers) | `st.cache_data` | First page |
| Models A and B | `st.cache_resource`, one entry per experiment | Only when the Prediction Laboratory is opened, and only for the selected model |
| SHAP explainers | `st.cache_resource`, one per model | With the model |
| One prediction plus SHAP | `st.cache_data` keyed by (experiment, input values) | On submit |

- Pages other than the Laboratory never load a model, so they open quickly.
- Peak memory with both models loaded should be roughly 150–200 MB. That is based on
  about 77 MB measured for A, plus libraries.

### 3.6 Error handling

| Situation | Behaviour |
|---|---|
| A saved table or figure is missing | That panel shows "This output isn't available" with the script that creates it; the rest of the page works |
| A table has unexpected columns | Same, with the missing columns named (schema check in `core/artefacts.py`) |
| A model file is missing, has the wrong hash, fails to load, or fails the saved-case check | The Laboratory shows why and turns off prediction for that model; other pages are unaffected |
| SHAP fails the additivity check | The prediction is shown, the explanation is replaced by an error note, and nothing is "rounded away" |
| Invalid input | It can't be entered through the widgets (bounded, typed). `core/inputs.validate` also rejects it with a clear message if it's called directly |
| Unexpected exception | Caught at page level, with a short message and the details in an expander. No stack trace by default |

---

## 4. Directory structure

New items are marked **(new)**; nothing existing moves.

```
customer-intelligence-platform/
├── app/                                  (new) application layer
│   ├── streamlit_app.py                  entry: page config, theme, st.navigation, sys.path for src/
│   ├── views/                            one module per page, render() only
│   │   ├── overview.py
│   │   ├── data_intelligence.py
│   │   ├── model_performance.py
│   │   ├── explainability.py
│   │   ├── comparison.py
│   │   ├── prediction_lab.py
│   │   └── methodology.py
│   ├── ui/                               Streamlit/Plotly presentation helpers
│   │   ├── theme.py                      palette, Plotly template, spacing constants
│   │   ├── components.py                 metric card, evidence badge, notice, figure frame, source line
│   │   └── charts.py                     Plotly builders that take saved tables
│   ├── core/                             no Streamlit imports (unit-testable)
│   │   ├── paths.py                      repo-relative paths; registry of every artefact the app reads
│   │   ├── artefacts.py                  load + schema-check tables/JSON; ID-column guard
│   │   ├── facts.py                      headline numbers, each read from a named saved output
│   │   ├── evidence.py                   O / S / M / H definitions (same as the Stage 5 report)
│   │   ├── models.py                     manifest + hash check, load, saved-case verification
│   │   ├── inputs.py                     feature schema, ranges per experiment, validation
│   │   └── predict.py                    predict + live SHAP via churn.explainability
│   └── content/                          short Markdown text blocks per page (my wording)
├── .streamlit/
│   └── config.toml                       (new) theme; no secrets
├── app/model_manifest.json               (new, 6.2) SHA-256, size, versions, pipeline, threshold per final model
├── app/tools/write_model_manifest.py     (new, 6.2) writes the manifest once, by hand; never overwrites silently
├── tests/
│   └── app/                              (new) app tests (section 9)
│       ├── test_core_artefacts.py
│       ├── test_core_facts.py
│       ├── test_core_inputs.py
│       ├── test_core_models.py
│       ├── test_core_predict.py
│       ├── test_privacy.py
│       └── test_pages_apptest.py
├── docs/06_application_architecture.md   (this file)
└── requirements.txt                      + streamlit, plotly (pinned)
```

Choices I made:

- **`app/` at the top level, not inside `src/churn/`.** This keeps the research
  package and the app separate (rule 1). It also lets Streamlit Community Cloud point at
  `app/streamlit_app.py`.
- **`views/` instead of Streamlit's `pages/` folder.** I use `st.navigation` with
  `st.Page` objects, so navigation groups and titles are set in code. A `pages/` folder
  would also be auto-discovered and could produce a duplicate menu.
- **`sys.path` insert in the entry file**, the same way `scripts/` and `tests/conftest.py`
  do it, instead of turning the project into an installable package. That would be a
  bigger change than the app needs.
- **`content/` Markdown** keeps the wording out of the code, so I can edit the text
  without touching layout. Numbers in the text come from `facts.py` placeholders, not
  typed by hand (section 8).

---

## 5. Navigation and page-by-page specification

### 5.1 Navigation

The seven sections fit seven pages, in three sidebar groups:

```
Customer Intelligence Platform
Customer Churn Prediction & Explainability
──────────────
OVERVIEW
  Executive Overview
RESEARCH
  Data Intelligence
  Model Performance
  Model Explainability
  Experiment A vs B
LABORATORY
  Prediction Laboratory
ABOUT
  Methodology & Limitations
──────────────
Synthetic Kaggle dataset · research demo
```

How experiments are shown:

- Data Intelligence, Model Performance and Model Explainability each show **one
  experiment at a time**. A two-option control at the top of the page picks A or B and
  stays in the A or B colour.
- The selection is kept in `st.session_state` and the URL (`?exp=a`), so a link opens the
  same view.
- Only "Experiment A vs B" shows both side by side. It never pools them.
- The sidebar footer shows one fixed line ("Synthetic Kaggle dataset · research demo").
  This keeps the main disclaimer present without repeating banners.

Each page follows the same order:

1. Title and one-sentence purpose.
2. Key numbers (metric cards).
3. Main charts, in tabs where a page has several topics.
4. "How to read this" expanders for concepts.
5. Limitations for that page.
6. Sources (the file paths used).

### 5.2 Executive Overview

| Block | Content | Source |
|---|---|---|
| Header | Project purpose in two sentences; "what this app is and isn't" line | `content/overview.md` |
| Dataset cards (A and B) | Rows after cleaning, churn rate with CI, 10 features, `CustomerID` excluded | `statistical_analysis/summary.json`, `models/experiment_*/config.json` |
| Model cards (A and B) | Final model, threshold, holdout errors (8 of 88,167; 4 of 12,875), with the note that near-perfect scores describe the data | `models/comparison/tables/headline_cv_and_holdout.csv`, `metrics.json` |
| Key findings (5–6 items) | Each item has an evidence badge and a link to its page. Examples: labels follow simple rules (nine rules match 99.997% of A, 50.3% of B); the two files disagree (Tenure reverses); each model follows its own file's cut-offs; importance rankings differ across files (ρ 0.19, 10 features, descriptive) | `summary.json`, `comparison/comparison_summary.json`, Stage 5 report wording |
| Limitations strip | Four short items: synthetic-looking data, no documentation, no real-world validation, not for decisions. Each links to Methodology | Stage 5 report sections 12 and 14 |

Acceptance criteria:
- Every number on the page comes from `facts.py`.
- No sentence implies causation or real-world suitability.

### 5.3 Data Intelligence (one experiment at a time)

| Tab | Content | Source | Form |
|---|---|---|---|
| Profile | Rows, columns, missing (one empty row in A), duplicates, ranges, types | `audit/*_column_profile.csv`, `*_numeric_summary.csv`, `*_categorical_values.csv` | Table and cards |
| Distributions | Binned counts and churn rate per value for each feature, with a feature picker | `audit/*_churn_rate_by_value.csv`; `eda/tables/*_churn_rate_*.csv` | Plotly bar plus rate line |
| Relationships | Effect size with 95% CI for each feature (rank-biserial r or Cramér's V), Holm-corrected p, magnitude | `statistical_analysis/*_feature_vs_churn_tests.csv` | Plotly dot-and-interval |
| Data quality findings | `CustomerID`/row-order artefact, Total Spend decimals batch, label rules, largest churn-rate steps | `summary.json`, `*_largest_churn_rate_steps.csv`, `rules_evaluated_in_*.csv`, EDA PNGs | Cards plus PNG |
| Correlation | Spearman heatmap, VIF | `eda/tables/*_spearman_correlation.csv`, `*_vif.csv` | Plotly heatmap |

Notes:
- The "Distribution and relationship differences" between files belong on the A vs B
  page, not here, so this page never mixes the files.
- **[O]** and **[S]** badges are used on this page.

### 5.4 Model Performance (one experiment at a time)

| Tab | Content | Source | Form |
|---|---|---|---|
| Comparison | CV (mean ± SD) and holdout for dummy, logistic regression, tuned RF; the one-SE selection rule and why RF was chosen | `tables/cv_summary.csv`, `holdout_metrics.csv`, `selection.json` | Table plus Plotly dot plot |
| Metrics | PR-AUC, ROC-AUC, F1, precision, recall, Brier at 0.5 and at the tuned threshold | `metrics.json`, `holdout_metrics.csv` | Cards plus table |
| Confusion matrices | At 0.5 and at the tuned threshold, for LR and RF | `holdout_metrics.csv` (tn/fp/fn/tp rows, including `random_forest_tuned@0.18`) | Plotly annotated heatmap |
| ROC and PR | Saved figure (decision D5) | `figures/holdout_roc_pr.png` | PNG |
| Calibration | Reliability diagram (OOF and holdout), ECE, bin counts shown, because most bins are nearly empty | `calibration_*.csv`, `metrics.json` | Plotly |
| Threshold | F1/precision/recall vs threshold (OOF), chosen threshold marked, with the note that it maximises F1 and ignores costs | `threshold_curve_oof.csv`, `metrics.json` | Plotly |
| Checks | Leakage checks: shuffled-label ROC-AUC ≈ 0.50, no duplicate rows, ID excluded; CV vs holdout gap | `leakage_checks.json`, `cv_vs_holdout.csv`, `config.json` | Cards |

The page opens with a fixed note: near-perfect scores show how well the generator's rules
are recovered, not how well churn would be predicted.

### 5.5 Model Explainability (one experiment at a time)

| Tab | Content | Source | Form |
|---|---|---|---|
| Global importance | Mean \|SHAP\| with bootstrap CIs and rank stability; SHAP vs permutation | `shap_global_importance.csv`, `shap_vs_permutation.csv` | Plotly bar with error bars |
| Beeswarm | SHAP beeswarm | `figures/shap_beeswarm.png` | PNG |
| Feature effects | Feature picker: mean SHAP by value (Plotly), PDP average and subgroup curves (Plotly), ICE and dependence (PNG), steps vs Phase 2 cut-offs | `shap_by_value.csv`, `pdp_values.csv`, `pdp_ice_summary.csv`, `shap_steps.csv`, PNGs | Mixed |
| Individual cases | Picker of the saved Stage 3 cases (FN, FP, confident correct, near threshold); waterfall drawn from saved contributions | `local_cases.csv`, `local_contributions.csv` | Plotly waterfall |
| Interactions | Top pairs with CIs, interaction share by feature, heatmap | `interaction_pairs.csv`, `interaction_by_feature.csv`, PNGs | Plotly bar plus PNG |
| Robustness | Path-dependent vs interventional agreement | `shap_method_agreement.csv` | Table plus PNG |
| Threshold sensitivity | Share of rows that one feature can move across the threshold, with the own-threshold caveat | `threshold_crossing_summary.csv`, PNGs | Plotly |

- Every tab carries the **[M]** badge and the line "describes the model, not customers".
- The individual cases are real holdout rows with no identifier. They are labelled as
  "case FN-1" and so on, never as a customer.

### 5.6 Experiment A vs B

| Tab | Content | Source |
|---|---|---|
| Datasets | Shift (KS D / Cramér's V), effect sizes A vs B with CIs, reversals, churn-rate steps | `comparison/tables/dataset_a_vs_b.csv`, `relationship_comparison_train_vs_test.csv` |
| Performance | Side-by-side model results, with the note that each is on its own holdout | `performance_a_vs_b.csv` |
| Importance | A vs B importance; rank agreement within and across files | `importance_a_vs_b.csv`, `rank_agreement.csv`, figures |
| Model behaviour | Steps, PDP heterogeneity, SHAP method agreement, interactions | `steps_a_vs_b.csv`, `pdp_ice_a_vs_b.csv`, `shap_method_agreement_a_vs_b.csv`, `interaction_by_feature_a_vs_b.csv` |
| Threshold sensitivity | Crossing patterns | `threshold_overview_a_vs_b.csv`, `threshold_crossing_by_feature_a_vs_b.csv` |
| Synthetic-data concerns | The Stage 5 concerns table | Stage 5 report section 11 (as content) |

Fixed wording on this page, taken from the approved Stage 5 report:
- B is not a validation of A.
- The differences are strongly associated with each file's own feature–churn
  relationships. That doesn't prove the files' characteristics are the only explanation.
- Rank correlations cover 10 features and are descriptive.
- Crossing counts describe each model at its own threshold, holdout and class mix, and
  are not comparable measures of robustness.

### 5.7 Prediction Laboratory

Layout:

```
[ Model A (training file) | Model B (testing file) ]     ← tabs, separate input state each
┌ Inputs ───────────────────────┐ ┌ Output ──────────────────────────────────────┐
│ Age            [  slider 18–65 ]│ │ Model output: 0.73  (experimental)           │
│ Tenure         [  slider 1–60  ]│ │ At this model's threshold (0.18): "churn"    │
│ ...                             │ │ Explanation: waterfall (base → output)       │
│ Gender         ( Female | Male )│ │ One-feature sweep: pick a feature, see the   │
│ ...                             │ │ output across its range, threshold marked    │
│ [ Start from: median values ▾ ] │ │ Notes: what this is and isn't                │
│ [ Run model ]                   │ └──────────────────────────────────────────────┘
└─────────────────────────────────┘
```

Behaviour:

- **Inputs.** The ten features only:
  - Numeric inputs are bounded by the observed range in that model's file (from
    `audit/*_numeric_summary.csv`). Both files currently have the same ranges, for
    example Age 18–65 and Total Spend 100–1000.
  - Integer features take whole numbers. Total Spend allows 2 decimals.
  - Categorical inputs use the observed levels in the `CATEGORY_ORDER` order.
  - There is no CustomerID field.
- **Starting points.** "Median values of this file" (from the numeric summary and the
  most common category), or one of the saved Stage 3 cases from that experiment (for
  example FN-1). Both are labelled as what they are. The case presets are real holdout
  rows with no ID, already published in the Phase 4 tables.
- **Output.**
  - The predicted probability, labelled "model output", not "risk score".
  - The decision at that model's own threshold, plus at 0.5 for reference.
  - The base value.
  - The SHAP waterfall, from live path-dependent TreeSHAP with the additivity check
    shown.
  - The largest pushes up and down.
- **One-feature sweep.** For one chosen feature, it re-scores the same input across that
  feature's range (at most 60 values) and plots the output with the threshold marked.
  This is the same idea as an ICE line for one hypothetical row. It shows the step-like
  behaviour honestly.
- **A and B stay separate.** Each tab has its own inputs and results. By default there
  is no "score on both" button (decision D6).
- **Notice.** A short fixed notice above the output:

  > Experimental demonstration. This is what a model trained on a synthetic-looking
  > Kaggle file outputs for values you entered. It is not a validated churn-risk
  > assessment and must not be used for decisions about real customers.

- **Near-certain outputs.** When the output is below 0.02 or above 0.98, a short note
  explains that the forest's outputs cluster near 0 and 1 (Phase 3, section 9.2), so the
  number is not a confidence level.
- **Nothing is stored.** Inputs and outputs live only in the browser session. Nothing is
  logged or written to disk.

### 5.8 Methodology & Limitations

| Section | Content | Source |
|---|---|---|
| Research workflow | Phases 1–4 (and the A/B comparison) as a short timeline, each with its "done when" check | ROADMAP, docs 01–03, Stage 4/5 reports |
| Option C | Why A and B are separate; why no cross-file scoring | ROADMAP decision log |
| Model development | Pipelines, CV, one-SE selection, tuning, threshold by F1, holdout scored once | `docs/03_model_development.md`, `selection.json` |
| Validation | Leakage checks; reproducibility (byte-identical reruns); test suite | Phase 3 report, `leakage_checks.json` |
| Evidence labels | O / S / M / H definitions | Stage 5 report, section 1 |
| Limitations and suitability | Stage 5 sections 12 and 14, condensed; "what would be needed for real use" | Stage 5 report |
| Reports | Links to the full Markdown reports on GitHub | – |

---

## 6. Data and model integration

### 6.1 Artefact registry

`core/paths.py` lists every file the app reads, with:
- an ID (for example `perf.holdout_metrics`);
- its path, with `{exp}` filled in as `experiment_a` or `experiment_b`;
- its type (CSV, JSON or PNG);
- the columns it must have.

This gives:
- one place to see what the app depends on;
- a test that every registered file exists and has its columns;
- a test that no registered table has an identifier column.

### 6.2 `facts.py`: every number traceable

Headline numbers are read from saved outputs. They are never typed into text or code.
For example:

```python
facts.holdout_errors("a")   # 8, from models/comparison/tables/headline_cv_and_holdout.csv (fp + fn)
facts.threshold("b")        # 0.47, from reports/models/experiment_b/metrics.json
facts.rank_rho_across("phase4_shap")  # 0.188, from comparison/tables/rank_agreement.csv
```

- Text in `content/*.md` uses placeholders such as `{holdout_errors_a}`. Rendering fails
  loudly if a placeholder has no fact.
- Each fact carries its source path, which the page can show on hover.
- A test compares each fact with an independent read of its file. This works the same
  way as the Stage 5 verifier.

### 6.3 Models

**`models/manifest.json` (new; written once by a small script, `scripts/write_model_manifest.py`).**
This reads the model files and writes only the manifest. For each final model it records:
- file name, size and SHA-256;
- model class and tuned parameters;
- the threshold, read from `metrics.json`;
- the scikit-learn, NumPy and joblib versions it was saved with;
- the IDs of the saved Stage 3 cases used for checking.

**Loading (`core/models.py`):**
1. Check that the file exists and its SHA-256 matches the manifest. This happens before
   unpickling, so the app never unpickles a file it doesn't expect.
2. Check that the installed scikit-learn version equals the manifest version. If not,
   show a warning and turn off prediction.
3. Load the file with `churn.explainability.load_pipeline` (pipeline shape, tree model,
   fitted).
4. Check that the model's inputs equal `FEATURES` and contain no `CustomerID`.
5. **Saved-case check.** Re-score the experiment's saved Stage 3 cases (`local_cases.csv`).
   - Probabilities must match `predicted_probability` to 1e-6.
   - Live SHAP must match `local_contributions.csv` to 1e-6.
   - This takes about 0.5 s and runs once per session start, because the model is cached.
6. Only then is the model offered in the Laboratory.

**Why this check instead of `load_verified_experiment`.** The Phase 4 check rebuilds the
holdout from the raw data, so it can't run online. Matching 25 saved cases, with both
probabilities and SHAP values, would fail on any changed model, preprocessing or library
behaviour that affects these rows. I measured exact matches for all 25 today.

*Update, 6 December 2026 (section 13.8).* The manifest is `app/model_manifest.json`
(version 2), written by `app/tools/write_model_manifest.py`. The checks that decide
whether a model can be used no longer need the 25 internal cases. They re-score 32
hypothetical reference inputs per model, recorded in the manifest at full precision.
The internal cases became an optional eleventh check that runs only where that file
exists.

### 6.4 Inputs

`core/inputs.py` builds a schema per experiment from the saved summaries:

| Feature | Type | Bounds | Step |
|---|---|---|---|
| Age, Tenure, Usage Frequency, Support Calls, Payment Delay, Last Interaction | int | min/max from `audit/{file}_numeric_summary.csv` | 1 |
| Total Spend | float | min/max from the same file | 0.01 |
| Gender, Subscription Type, Contract Length | category | levels from `{file}_categorical_values.csv` (blank excluded) | – |

- `validate(values, exp)` returns a one-row DataFrame in `FEATURES` order, or raises
  `InputError` listing every problem: missing, extra, NaN, wrong type, out of range,
  unknown level.
- It rejects extra keys, so a `CustomerID` can't be passed in.

### 6.5 Text and figures from the reports

- Long write-ups stay in `docs/` and `reports/explainability/*.md`. The app links to them
  on GitHub rather than copying them.
- The app's short texts are summaries in my wording. They use the approved wording for
  the sensitive points (section 8).

---

## 7. UI/UX design specification

### 7.1 Direction

The aim is a calm analytics product rather than a demo:
- a white working area;
- one accent colour for the interface;
- experiment colours used only for A and B;
- dense but readable tables;
- no decoration.

### 7.2 Colour

| Role | Colour | Use |
|---|---|---|
| Background | `#FFFFFF` | Main area |
| Secondary background | `#F5F7FA` | Sidebar, cards |
| Border | `#E3E8EF` | Card outlines, dividers |
| Text | `#1F2933` | Body |
| Muted text | `#616E7C` | Captions, sources |
| Interface accent | `#1F4E79` (deep blue) | Links, active navigation, buttons |
| Experiment A | `#2A9D8F` (teal) | Everything about A (matches all saved figures) |
| Experiment B | `#8E5EA2` (purple) | Everything about B (matches all saved figures) |
| Stayed / churned | `#4C72B0` / `#DD8452` | Class colours (matches saved figures) |
| Notice | `#FFF8E6` background, `#8A6100` text | The demonstration notice only |
| Error | `#B42318` | Errors only |

- The A, B and class colours are fixed by the saved PNGs. Changing them would make the
  Plotly charts and the images disagree.
- The theme is light only. The embedded PNGs have white backgrounds and would look
  broken on a dark theme. `.streamlit/config.toml` sets `base = "light"`.

### 7.3 Typography and numbers

- Streamlit's default sans-serif, unless the pinned Streamlit version supports a custom
  font cleanly; I'll check at implementation.
- Sizes: page title 28 px, section 20 px, body 16 px, captions 13 px.
- Numbers use tabular figures where CSS allows. Decimals are fixed per measure:
  - probabilities to 3 decimals;
  - rates as percentages to 1 decimal;
  - effect sizes to 3 decimals;
  - counts with thousands separators.

### 7.4 Components (`ui/components.py`)

- **Metric card.** Label, value, optional sub-line ("of 88,167 holdout rows") and an
  experiment tag. There are no up/down arrows, because nothing here is a change over time.
- **Evidence badge.** A small outlined tag, `O` Observed, `S` Statistical, `M`
  Model-derived or `H` Hypothesis. A tooltip gives the definition. It is neutral grey, so
  it doesn't compete with the A/B colours.
- **Notice.** One style for the demonstration notice and the page-level caveats.
- **Figure frame.** Title, chart, a one-line "how to read" note and a source line in
  muted text.
- **Source line.** "Source: `reports/…/file.csv`" under every chart and table.

### 7.5 Charts (`ui/theme.py`)

- One Plotly template: white background, light grid on the value axis only, 13 px axis
  text, legend at the top, consistent margins.
- Hover shows exact values and CIs.
- No 3D, no animation, no gradients.
- A and B always appear in the same order (A first) and colours.

### 7.6 Layout and responsiveness

- Wide layout with a maximum content width (about 1,200 px) for readability.
- Cards use `st.columns`, which stack on narrow screens.
- Tables are `st.dataframe` with column formatting and the index hidden.
- PNGs are shown at container width.
- Limit of about 4 metric cards per row.

### 7.7 Explanations without clutter

- Concepts get short expanders ("What is PR-AUC?", "What does a SHAP value mean
  here?", "Why does the threshold differ between A and B?").
- They are closed by default, written in plain words, at most about 80 words each.
- Disclaimers:
  - one sidebar line on every page;
  - one notice in the Laboratory;
  - page-specific caveats placed next to the chart they qualify;
  - no pop-ups and no repeated banners.

### 7.8 Accessibility

- Text contrast of at least 4.5:1. I checked the ratios:
  - body text 14.8:1;
  - muted text 5.2:1 on white and 4.9:1 on the sidebar grey;
  - accent 8.7:1;
  - notice 5.2:1;
  - error 6.6:1.
- The A teal is only 3.3:1 on white. It is fine for bars and lines, but too light for
  text. Text labels for A use a darker teal, `#1F7A70` (5.2:1). The B purple is 4.9:1 and
  can be used for text as it is.
- Never rely on colour alone. A and B are always labelled in text, and badges carry
  letters.
- Every chart has a title and axis labels. PNGs have alt text.

---

## 8. Responsible presentation rules

These rules are checked in review and, where possible, by tests:

1. **A and B are never pooled.**
   - Per-experiment pages show one experiment.
   - The comparison page shows them side by side and says each result is on its own
     holdout.
   - No chart combines their rows.
2. **B is never called a validation of A**, and no A model is scored on B data, or the
   other way round. The Laboratory doesn't do this either: a hypothetical input isn't B
   data.
3. **No suitability claims.**
   - No "risk score", "at-risk customers", "retention priority" or "recommended action"
     wording.
   - A test scans the app's text files for a list of banned phrases.
4. **Evidence labels** appear on every finding (O/S/M/H, as in the Stage 5 report).
5. **No invented insights.** Every finding shown is one already written in docs 01–03 or
   the Stage 4/5 reports, and every number comes from `facts.py`. The app adds no
   business interpretation.
6. **No identifiers.**
   - `CustomerID` is never loaded into a displayed table.
   - The artefact loader drops any column named like an ID before returning a table, and
     a test fails if a registered table has one.
   - Saved cases are labelled by case code only.
7. **The research results are preserved.**
   - The app reads outputs and never recomputes or overwrites them.
   - The sensitive phrasings are taken from the approved Stage 5 wording (strong
     association, not proof; 10-feature descriptive ρ; own-threshold crossing).
8. **Laboratory outputs are demonstrations.** The fixed notice, the "model output" label
   and the separate A/B tabs make this clear (section 5.7).

---

## 9. Testing strategy

All existing 156 tests stay as they are and keep passing. App tests go in `tests/app/`.

| Level | What | Examples |
|---|---|---|
| Unit (`core/`) | Pure functions, no Streamlit | `artefacts`: missing file gives a clear error, schema mismatch is caught, ID columns are dropped. `inputs`: bounds, types, unknown level, NaN, extra key `CustomerID` rejected. `facts`: each value equals an independent read of its file. `evidence`: labels match the report definitions |
| Model consistency | The app's models are the research models | Manifest hash matches the file. scikit-learn version matches. The 25 saved cases reproduce to 1e-6 (probability and SHAP). Thresholds equal `metrics.json`. Model inputs equal `FEATURES` |
| Preprocessing consistency | The app sends data the pipeline expects | `validate()` output has the `FEATURES` column order and dtypes. A row built from a saved case predicts the same as the saved value |
| Input validation | Every bad input fails clearly | Parametrised over each feature and each kind of error |
| Integration | Pages run end to end on the real saved outputs | `streamlit.testing.v1.AppTest`: each page renders with no exception, for both A and B. The Laboratory submits an input and shows a probability and waterfall. A missing artefact in a temporary copy shows the "not available" panel |
| Privacy and wording | Rules from section 8 | No ID columns in any displayed table. Banned phrases absent from `app/content` and `app/views`. The Laboratory notice is present |
| Read-only | The app changes nothing | MD5 of `reports/`, `models/` and `data/raw/` before and after an AppTest run of every page is identical |
| Performance | Smoke budgets, not benchmarks | Cold render of each non-Laboratory page under about 3 s locally. One Laboratory prediction plus SHAP under about 1 s after the model is cached |
| Manual | What tests can't judge | Browser check of every page at desktop and narrow width, chart readability and text review against section 8 |

- Tests that need the model files or the Phase 4 outputs are skipped with a reason when
  those files are absent, like the existing `test_tables_from_saved_outputs`. They always
  run locally.
- In a CI setup without models, only those tests would be skipped.

---

## 10. Deployment plan (nothing is deployed in this phase)

### 10.1 Host options

| Option | Fit | Notes |
|---|---|---|
| **Streamlit Community Cloud** | **Recommended** | Free, deploys straight from a public GitHub repo, made for Streamlit, Python version chosen at deploy time. Free apps may go to sleep when unused, and resources are limited; I'll check the current limits before deploying |
| Hugging Face Spaces | Good alternative | Also free and can run Streamlit; useful if Community Cloud limits become a problem |
| Render, Railway, a VM | Not needed | Cost and setup without a benefit here |

### 10.2 What has to be in the public repository

| Item | Today | Needed for deployment |
|---|---|---|
| Phase 4 code, tests and `reports/explainability/` | Uncommitted | Committed (your call, after approval) |
| Final models (17.5 MB in total) | Prepared on 6 December 2026, not yet committed: a `.gitignore` exception for the two `random_forest_tuned.joblib` files, `*.joblib binary` in `.gitattributes`, and `app/model_manifest.json` (decision D3, section 13.8) | Committed. Both files are well under GitHub's 100 MB per-file limit |
| Raw Kaggle CSVs | Not committed | **Not needed**; the app never reads them |
| Row-level sample tables | Untracked | **Not published** (decision D4). The app uses aggregate tables, saved figures and the 25 saved demonstration cases only, and refuses `*_sample.csv` files |
| `requirements.txt` | No Streamlit/Plotly | Add pinned `streamlit` and `plotly` |
| `.streamlit/config.toml` | – | Theme only; no secrets exist or are needed |

### 10.3 Steps (Phase 6.10, after approval)

1. Confirm the Kaggle licence and decide D3/D4.
2. Commit, then push to GitHub after your approval.
3. In Community Cloud, create the app:
   - entry point `app/streamlit_app.py`;
   - Python 3.12;
   - requirements from the repository.
4. Open the deployed app and run the manual checklist. Confirm that checks 1 to 10
   pass on the host, which shows the pickle loads and behaves as it does here. The
   internal-case check will show as not run there, because that file isn't published.
5. Add the app link and a screenshot to the README.

**Rollback.** Community Cloud redeploys from the branch. Reverting the commit restores
the previous version.

---

## 11. Implementation roadmap

Each step ends with tests passing, a short note of what changed, and a stop for your
review, as in earlier phases.

| Step | Work | Depends on | Acceptance criteria |
|---|---|---|---|
| **6.0 Decisions** | Your answers to section 13; ROADMAP numbering fixed | – | Decisions recorded in the ROADMAP decision log |
| **6.1 Foundation** | Install and pin `streamlit` and `plotly`. Add `.streamlit/config.toml`, `app/streamlit_app.py` with navigation and seven placeholder pages, `ui/theme.py`, `ui/components.py`, `core/paths.py`, `core/artefacts.py`, `core/evidence.py` | 6.0 | App starts locally with no errors. Every registered artefact loads and passes its schema check. ID-column guard tested. Read-only test passes. Existing 156 tests pass |
| **6.2 Facts and models** | `core/facts.py`; `scripts/write_model_manifest.py` and `models/manifest.json`; `core/models.py`; `core/inputs.py`; `core/predict.py` | 6.1 | Every fact equals its source. Hash, version and saved-case checks pass for A and B (25 cases, 1e-6). Input validation tests pass. Prediction plus SHAP under about 1 s |
| **6.3 Overview and Methodology** | Both pages and their content | 6.2 | All numbers from facts. Wording review against section 8. AppTest renders both |
| **6.4 Data Intelligence** | Five tabs | 6.1 | Both experiments render. Charts match their tables (spot-checked). No pooled view |
| **6.5 Model Performance** | Seven tabs (built as six plus a compare view; section 13.4) | 6.2 | Confusion-matrix counts equal `holdout_metrics.csv`. Thresholds equal `metrics.json`. ROC/PR per D5 |
| **6.6 Model Explainability** | Seven tabs (built as six plus a compare view, without waterfalls; section 13.5) | 6.2 | Waterfalls rebuilt from `local_contributions.csv` add up to the saved probability. [M] labels present |
| **6.7 Experiment A vs B** | Six tabs (built to the step 6.7 brief's sections A–F; section 13.6) | 6.4–6.6 | Approved Stage 5 wording used. Caveats on ρ and crossing present (test) |
| **6.8 Prediction Laboratory** | One form, the same values sent to each model on its own, two separate result cards (built to the step 6.8 brief; no waterfall, sweep or presets; section 13.7) | 6.2 | Each card equals a direct prediction through `core/predict.py`. Notice always visible. Invalid values reach `validate` and are explained, never predicted. A failed model is turned off and never replaced. Nothing written (tests) |
| **6.9 Quality pass** | Full AppTest suite, privacy and wording tests, performance budget, browser review at two widths, README "how to run the app" section | 6.3–6.8 | All tests pass. Manual checklist done. No console errors |
| **6.10 Deployment** | Section 10.3 | 6.9 and your approval to commit and push | Deployed app passes the saved-case check and the manual checklist |

Steps 6.4 and 6.5 can be done in either order once 6.1 and 6.2 are done.

---

## 12. Technical risks

| Risk | Effect | Mitigation |
|---|---|---|
| scikit-learn on the host differs from 1.9.1 | Pickles may not load, or may give different outputs | Pin exact versions. The manifest records them. Version check and saved-case check before use; prediction is turned off on any mismatch |
| Model files aren't in the repository | Laboratory can't work online | Decision D3, carried out on 6 December 2026 (section 13.8): the two final models are in the repository and checked before loading. If a file is missing or fails a check, the Laboratory says so at the top and every other page still works |
| Unpickling an untrusted file | Code execution | Only files in the repository, with SHA-256 checked before loading. No user uploads |
| `src/` not importable on the host | Pickle load fails (`churn.preprocessing.SpendPrecision`) | Entry file adds `src/` to `sys.path`; a test imports the app entry from a clean working directory |
| Importing `churn.explainability` pulls in seaborn and statsmodels | Slower first load, bigger install | All are already in `requirements.txt`. Measured about 1 s import after scikit-learn. If it becomes a problem, use a thin wrapper that calls `shap.TreeExplainer` with the same settings, tested to give identical values |
| Memory or cold start on the free tier | Slow first visit, possible restarts | Models load lazily, only in the Laboratory, and once per process. Tables are small. Budgets tested locally |
| Saved outputs change after a research rerun | App shows stale or broken values | Schema checks; facts read at run time; reruns are byte-identical today. Any rerun goes through the same verifier |
| Text drifting into causal or suitability claims | Misleading portfolio | Banned-phrase test; evidence labels; wording copied from the approved reports; review step in 6.3, 6.7 and 6.9 |
| Licence of the Kaggle data | Redistributing row-level samples may not be allowed | Decision D4. The app works with aggregate tables and PNGs alone; row-level tables are optional |
| Out-of-range or odd combinations in the Laboratory | Outputs on feature combinations that never occur in the file | Bounded inputs. The sweep shows step behaviour. The notice says outputs on unusual combinations mean nothing about customers |
| Streamlit API changes | Code breaks on upgrade | Pin the version. AppTest suite catches regressions |
| Scope creep into retention or risk scoring | Out of approved scope | Not in this plan; decision D2 |

---

## 13. Decisions that need approval

**Approved on 5 December 2026** (with conditions):

| # | Decision |
|---|---|
| D1 | Keep the ROADMAP numbering. The A vs B comparison stays Phase 4, Stage 5. Phase 5 stays not started |
| D2 | Subtitle "Customer Churn Prediction & Explainability". Retention analytics isn't presented as implemented |
| D3 | The two final model files may go in the repository, with verified fingerprints, scikit-learn pinned exactly, no untrusted model files loaded, and no raw data or intermediate models |
| D4 | Aggregate outputs, saved figures and the approved demonstration cases only. No row-level records or large sampled feature tables in the public repository. No assumption that the licence allows redistribution |
| D5 | Saved ROC/PR PNGs. No rerun of the research pipeline and no raw-data dependency for them |
| D6 | A and B in separate tabs only, never presented as competing answers |
| D7 | Pinned Streamlit and Plotly in `requirements.txt`, checked against the current environment |
| D8 | No commit, push, deployment or change to GitHub without explicit approval |

### 13.1 Changes made during step 6.2 (5 December 2026)

Instructions for step 6.2 changed or tightened a few points of this plan:

| Plan said | Built in 6.2 | Why |
|---|---|---|
| `models/manifest.json`, written by `scripts/write_model_manifest.py` | `app/model_manifest.json`, written by `app/tools/write_model_manifest.py` | Keeps the app separate from the research pipeline, and nothing new is written into `models/`. The writer refuses to overwrite a manifest that differs unless run with `--replace --reason "..."` after approval, and keeps the old fingerprints in `history` |
| Load with `churn.explainability.load_pipeline` | Hash the file's bytes, then unpickle those same bytes with `joblib.load`; the pipeline shape is compared field by field with the manifest | The bytes that are unpickled are exactly the bytes whose SHA-256 was checked |
| Saved-case check on probabilities and SHAP values | Probabilities and classes (at 0.5 and at the threshold) only; tolerance 1e-6, read from the manifest | Step 6.2 covers prediction only. The live SHAP check belongs with the waterfall in step 6.8. The saved probabilities have 6 decimals, so the largest difference found (4.8e-7) is rounding |
| The 25 Stage 3 cases as demonstration cases: Laboratory presets (5.7) and the "Individual cases" tab (5.5) | Internal reference values only: registered with no page, never displayed | Step 6.2 instruction. Sections 5.5 and 5.7 need a decision before steps 6.6 and 6.8 |
| Input bounds from the file summaries | As planned, plus three labelled layers (structure, format, model range) and no business rules | No documentation of units or definitions exists, so ranges are treated as limits of the data, not rules about customers |

### 13.2 Changes made during step 6.3 (5 December 2026)

| Plan said | Built in 6.3 | Why |
|---|---|---|
| Page wording in `app/content/*.md`, with `facts.py` placeholders | Wording kept in the two view modules, next to the code that fills in each number from `facts.py` | Every sentence with a number is built from facts in the same place, so a test can check that number against its file. No number is typed into the text |
| Overview: header, dataset and model cards, 5–6 findings, a limitations strip | As planned, plus the project's objectives and scope, a short "signs that the data was generated" list, a real-world suitability statement and links to every page. One chart: each experiment's holdout error rate for the majority-class baseline, logistic regression and the final model | Requested in the step 6.3 brief. The chart shows why near-perfect scores describe the data; each experiment is drawn on its own chart, on its own holdout |
| Methodology: workflow, Option C, model development, validation, labels, limitations, report links | Six tabs (Workflow, Data, Models, Explainability, Reproducibility, Limitations) covering the 14 topics in the step 6.3 brief, plus a list of untested hypotheses, each labelled H | Requested in the step 6.3 brief |
| Links to the full reports on GitHub | The report paths are listed with one link to the repository | The Phase 4 reports and this document aren't committed yet, so direct links would fail until they are |
| "Phases 1–5" (step 6.3 brief) | Phases 1–4, with the A vs B comparison as Phase 4 Stage 5; Phase 5 is shown as not started | Decision D1: Phase 5 (risk scoring and retention) hasn't been started |

New code: `app/ui/fmt.py` (number formats), `app/ui/nav.py` (links between pages),
`app/ui/charts.py` (the error-rate chart), and 13 new facts in `core/facts.py` for the
Methodology settings (split, folds, tuning, selection, leakage checks, SHAP settings and
the model-check settings read from the manifest).

### 13.3 Changes made during step 6.4 (5 December 2026)

| Plan said | Built in 6.4 | Why |
|---|---|---|
| One experiment at a time; differences between the files only on the A vs B page | A selector at the top: Experiment A, Experiment B, or "Compare A and B". Each experiment has five tabs (Overview, Data quality, Features, Statistics, Integrity). Only the compare view shows both files, under a notice that B is not a validation of A. The choice is kept in the URL (`?exp=a`, `b` or `compare`) | The step 6.4 brief asked for the data differences between the files on this page. The A vs B page (6.7) will compare the models and explanations |
| Tabs: Profile, Distributions, Relationships, Data quality findings, Correlation | Overview (size, churn rate with CI, feature dictionary), Data quality (missing values, duplicates, types, ranges and IQR check, categories, cleaning decisions), Features (feature picker, rows and churn rate per value or band, churn rate at every value with the largest step marked, churned vs stayed medians and ranges, saved violin plot), Statistics (effect sizes with CIs, Holm p-values, significance vs size, Spearman heatmap, VIF), Integrity (row order, Total Spend decimals, exploratory rules, signs of generated data) | Sections A–E of the step 6.4 brief |
| Data quality findings with the EDA PNGs | The ID-order and Total Spend decimals patterns are drawn in Plotly from the saved tables. The two saved PNGs (`customerid_order_patterns.png`, `train_total_spend_decimals_by_id_block.png`) are not shown | Both PNGs print CustomerID values (axis ticks and the block boundary). The tables give the same patterns with the ID bands numbered 1–10 and the two blocks named |
| Label rules in each experiment | The nine rules are shown in Experiment A only, labelled exploratory. Their behaviour in the testing file appears only in the compare view | The rules were found by searching the training file. Showing them inside B's view would mix the experiments |
| [O] and [S] badges | O, S and H. Every possible explanation (row order, decimals batch, synthetic data, different labelling) is a separate H claim, after the observations it explains | The brief asked for observations to be kept apart from hypotheses |

New code: `app/core/data_intel.py` (no Streamlit; reads and reshapes the saved Phase
1–2 tables, cross-checks totals against the row counts and the statistics summary, and
drops CustomerID values such as the band edges and the block boundary), new chart
builders in `app/ui/charts.py`, and eight registry entries for the tables and one PNG
this page needs (`eda.summary_by_churn`, `eda.iqr_outliers`, `eda.fig.numeric_violins`,
`stats.id_band_rates`, `stats.rules_described`, `stats.spend_decimals_by_churn`,
`stats.spend_decimals_within_block`, `stats.churn_rate_by_value_both`). The last table
holds both files side by side; `data_intel.rate_by_value` returns only the selected
experiment's column. Tests: `tests/app/test_app_data_intelligence.py`.

### 13.4 Changes made during step 6.5 (5 December 2026)

| Plan said | Built in 6.5 | Why |
|---|---|---|
| One experiment at a time; seven tabs (Comparison, Metrics, Confusion matrices, ROC and PR, Calibration, Threshold, Checks) | The same selector as Data Intelligence (Experiment A, Experiment B, "Compare A and B", kept in `?exp=`). Each experiment has six tabs: Overview, Model comparison, Holdout (cards, metric table, confusion matrices, saved ROC/PR figure), Threshold, Calibration, Generalisation (CV against holdout, training against validation, leakage checks, why near-perfect scores need care). The compare view shows each experiment's final model on its own holdout, side-by-side bars, and the checks table, under the notice that B is not a validation of A and the two are never pooled | Sections A–F of the step 6.5 brief. Metrics and confusion matrices sit together in one Holdout tab because they describe the same scoring |
| Comparison: dummy, logistic regression, tuned RF | Cross-validation for all nine models (the six baselines and three tuned), as a dot plot with fold-SD whiskers and training means, with a metric picker, and a table. Holdout scores for the dummy, logistic regression and the final model at 0.5 and at the tuned threshold | Only these three models were scored on the holdout; CV covers all candidates |
| Why RF was chosen | The one-SE rule from `selection.json`, the models within one SE, and a data-driven note that the tuned RF was not the best on every metric (it lists the models that beat it and the size of the largest difference), plus what a Brier tie-break would have picked | The brief asked to explain the choice "without implying that it was the best model on every metric" |
| ROC and PR per D5 | The saved PNG only. No curve points are rebuilt or approximated | D5 and the brief |
| Calibration | Reliability diagram for the final model and logistic regression, holdout or out-of-fold, with Brier, ECE and the share of predictions between 0.1 and 0.9. The text says the RF's low ECE comes from predictions near 0 or 1 and that its middle bins rest on very few rows | The brief: do not call a model well calibrated because its probabilities are near 0 or 1 |
| Threshold note | The notice says the threshold maximises out-of-fold F1 and is not based on costs. The chart marks the chosen threshold and 0.5; a toggle zooms the score axis, with a caption saying the zoom exaggerates differences. A table shows the errors at 0.5 and at the tuned threshold, out-of-fold and on the holdout; in B the tuned threshold made one more holdout error, and the page says so | The brief, section D |

New code: `app/core/performance.py` (no Streamlit). It reads the saved Phase 3 tables
and cross-checks them before anything is shown: every confusion matrix adds up to its
rows and reproduces the saved accuracy, precision, recall and specificity; the holdout
table agrees with `metrics.json`; the saved threshold follows the max-F1 rule (ties to
the value closest to 0.5); each ECE is recomputed from its bins; CV values agree across
`cv_summary.csv`, `cv_vs_holdout.csv` and the comparison tables; the side-by-side
headline table agrees with each experiment's own holdout. A block whose files disagree
shows a warning instead. New chart builders in `app/ui/charts.py`. Five registry
changes in `app/core/paths.py`: new entries `models.calibration_holdout_lr`,
`models.calibration_oof_lr`, `models.oof_metrics` and `models.train_val_gaps`, and the
Model Performance page added to `models.headline` and `models.comparison_summary`.
`fmt.MODEL_NAMES` gained "tuned logistic regression". Tests:
`tests/app/test_app_model_performance.py`.

### 13.5 Changes made during step 6.6 (5 December 2026)

| Plan said | Built in 6.6 | Why |
|---|---|---|
| Seven tabs, one experiment at a time | The same selector (Experiment A, Experiment B, "Compare A and B", kept in `?exp=`). Each experiment has six tabs: Global importance, Feature effects, Interactions, PDP and ICE, Individual explanations, Method and limitations. The compare view shows mean \|SHAP\| side by side, the rank correlations within and across the files, step matches and interaction counts per experiment, and which side of the threshold resists a one-feature change, under the notice that B is not a validation of A | Sections 1–7 of the step 6.6 brief |
| "Individual cases" tab with waterfalls rebuilt from `local_contributions.csv` | No waterfall and no case is shown. The tab explains how a waterfall is read (base value plus contributions equals the prediction, with the saved additivity error), gives the number of Stage 3 cases of each kind, describes what the errors had in common in aggregate wording, and shows the threshold-crossing summary for groups of 20 or more rows. Experiment A also shows how the forest splits Total Spend at 500.005, with holdout counts on each side | The brief asks to use the saved waterfalls but also not to show the 25 internal cases or any customer-level combination of features. Each saved waterfall prints one case's full set of ten values, so I kept to the stricter rule (decision in section 13, row on the Stage 3 cases) |
| Every chart from saved outputs | Plotly charts are drawn from the saved tables; the dependence plots, beeswarm, interaction heatmap, ICE figures and heterogeneity summary are the saved PNGs. Every chart has a "What this shows / What it doesn't establish" note | The brief, testing section and the note on helping visitors understand what the models learned |
| — | Groups of fewer than 20 rows are not shown anywhere on the page: three Age values and one Tenure value in A's SHAP-by-value series, two Tenure values in B's, one post-hoc Age × Support Calls band (13 rows), and B's one-row false-negative group in the threshold check. The per-cell Age × Support Calls table (cells down to one row) was removed from the registry; the saved figure is shown instead | Privacy: a mean over one or two rows is a row-level value |

New code: `app/core/explain.py` (no Streamlit). It reads the saved Phase 4 tables and
cross-checks them before anything is shown: the importance ranking agrees across four
files; category level means add back to each category's signed mean; each SHAP step
equals the mean SHAP on its two sides; every interaction label follows from its CI and
the pre-set criteria, with counts agreeing in three places; each PDP jump equals the
saved PDP values and the "hides variation" flag follows from the saved spread; the
threshold-crossing group sizes agree across three files; the two SHAP methods' rank
correlation is recomputed from their ranks; additivity errors are within tolerance. A
block whose files disagree shows a warning instead. New chart builders in
`app/ui/charts.py`. Registry changes in `app/core/paths.py`: 32 new explainability
entries (tables, JSON summaries, and the saved dependence and PDP/ICE figures), the
comparison table `compare.interactions`, and the Model Explainability page added to six
comparison entries. Tests: `tests/app/test_app_explainability.py`.

### 13.6 Changes made during step 6.7 (5 December 2026)

| Plan said | Built in 6.7 | Why |
|---|---|---|
| Six tabs: Datasets, Performance, Importance, Model behaviour, Threshold sensitivity, Synthetic-data concerns | Six tabs that follow the step 6.7 brief: Executive comparison, Data and statistics, Model behaviour, Explainability, Dataset integrity, Overall interpretation. No experiment selector: every chart and table shows A and B side by side, each named and in its own colour | The brief asks for a synthesis page that a visitor can understand without opening every chart, not a repeat of the three compare views |
| — | The Executive comparison tab gives the main differences in one table (12 rows, each with its evidence label), two summary cards and the error-rate chart | Section A of the brief |
| — | Rate-by-value, error-rate and share charts use fixed axes (0–100% for rates and shares, 0 to the largest value for error rates, the full −1 to 1 or 0 to 1 range for effect sizes, ranks 1–10). Near-zero bars are drawn as near zero and labelled with their value. Scores near 1 use the Model Performance rule, so only a saved value of exactly 1 prints as 1.0000 | "Do not make differences look larger or smaller through misleading axis choices" |
| — | The approved Stage 5 wording is used for the three fixed caveats: B is not a validation of A; the rank correlations cover 10 features and are descriptive; the crossing counts are measured at each model's own threshold, holdout and class mix and aren't comparable measures. The crossing caveat avoids the word "robustness" because the banned-wording test catches "robust" | Section 5.6 wording and the step 6.3 wording rules |
| — | The Overall interpretation tab follows sections 10–12 of the Stage 5 report. Each claim carries O, S, M or H, the working explanation (different labelling processes) is marked H, and every number in it is read from the saved files | "Avoid presenting hypotheses as established conclusions" |
| — | No CustomerID value or ID range is shown: the row-order and decimals blocks give effect sizes, runs and shares only. The decimals block sizes and the batch boundary are left out because they would reveal an ID. No saved PNG is shown on this page, so the ID-printing figures and the threshold-crossing figure with B's one-row group can't appear. Groups under 20 rows are dropped | Privacy rules in the brief |

New code: `app/core/comparison.py` (no Streamlit). It reads the Stage 5 comparison tables
and checks every number that also appears in another saved output: performance against
the Phase 3 headline and holdout tables; the dataset table against the Phase 2 shift and
relationship tables; each file's largest rate step against the per-value rates; the
across-file and within-file rank correlations recomputed from the saved ranks; ranks,
method agreement, steps, PDP, interactions and threshold crossing against each
experiment's own Phase 4 files; the top three features against `comparison_summary.json`;
the Total Spend rounding check against the dataset table. A block whose files disagree
shows a warning instead. New chart builders in `app/ui/charts.py` (step 6.7 section).
Registry change in `app/core/paths.py`: the Experiment A vs B page is added to the 29
entries it reads (no new entries). Tests: `tests/app/test_app_comparison.py`.

### 13.7 Changes made during step 6.8 (5 December 2026)

| Plan said | Built in 6.8 | Why |
|---|---|---|
| D6 (a): separate tabs, one model per tab, with its own inputs | One form. The same values go to Model A and Model B, but each model is checked, loaded and run on its own (two separate calls to `predict.predict`, each with its own experiment key) and each result is shown in its own card. There is no combined score, average, consensus or "which model is right" | The step 6.8 brief asks for both predictions from the same input. The cards say the models learned from different files with different thresholds, and that neither result is more correct |
| Live SHAP waterfall for the entered values | Not built. The page says that no explanation is calculated for new values and links to Model Explainability and Experiment A vs B | The brief rules out SHAP unless the architecture supports safe on-demand explanations; step 6.2 built no live SHAP check, and the 25 saved cases stay internal |
| One-feature sweep | Not built | Not in the brief, and a sweep would suggest what one input does to the output |
| Presets from the 25 saved cases | Not built. The starting values are the middle of each allowed range (whole numbers for whole-number fields, 550.00 for Total Spend, the middle category), labelled as examples and not a real customer. A test checks they match no saved case | The brief: no presets from records or saved holdout examples. The 25 cases stay internal |
| "Invalid input impossible through the UI" | The seven numeric inputs are text boxes that show exactly what was typed. The page reads the text without rounding: a plain number goes to `inputs.validate` unchanged, which applies the usual rules (whole numbers, at most two decimal places for Total Spend, the allowed range); text that isn't a plain number (commas, letters, currency signs, exponents), or that has more digits than a float holds exactly, is refused before either model runs. Any problem blocks both models and is named in an error that repeats the typed value | Streamlit's number box changes what was typed without saying so: with a two-decimal format it showed 500.005 as "500.00"; a whole-number box turned 41.5 into 41 and predicted with it; with a minimum and maximum it kept the last valid number while showing the rejected one. The text boxes have no +/− buttons, and phones show the general keyboard rather than a number pad |
| — | The allowed ranges are those both models accept (the same in both files today) | One form for both models |
| — | Each card shows three labelled figures in reading order: the churn probability (model output) to three decimals (more decimals only when three would land on the threshold or show a false 0 or 1), the threshold (A 0.18, B 0.47, marked "not a probability"), and the predicted class with "output at or above / below the threshold". Then a one-line explanation, and a 0 to 1 bar with the threshold marked. "Where the thresholds come from" (out-of-fold F1, not costs) is shown at all times | Section 4 of the brief; the threshold is kept apart from the probability so the class reads as a threshold result |
| — | The ten model checks run once per process and are shown in an expander. If a model fails, its card says it is turned off and that no other model is used in its place; the other model still works | Section 6 of the brief |
| — | Values and results live only in the visitor's session. The page writes no file, log or cache entry for inputs | Statelessness |
| — | The "Values used for these predictions" table (shown only after at least one model has produced a result) has Streamlit's standard table toolbar, which includes "Download as CSV". The CSV holds only that table: the ten values the visitor entered, no predictions, probabilities or model details. It is built in the visitor's own browser from the table already on the page and saved through the browser's save dialog (or, where that isn't available, a browser download of an in-memory file named like `2026-12-05T14-30_export.csv`). Nothing is sent to the server, and the server writes nothing. If the visitor saves it, the file is on their own device and outside the app's control. Checked in the Streamlit 1.68 front-end code (`exportToCsv` in `static/js/DataFrame.*.js`); the button was not clicked during testing, so no file was downloaded | Accurate statement of the one way visitor-entered values can leave the page. The toolbar is left as it is: it only returns the visitor's own entries to the visitor |

Opening a page by its direct address (for example `/laboratory`) logs two 404s in the
browser console: Streamlit first checks `/laboratory/_stcore/health`, then the root
address, which succeeds. This comes from Streamlit, not the app.

New code: `app/views/prediction_lab.py` (replaces the placeholder); chart builder
`lab_probability` in `app/ui/charts.py`. No change to `core/models.py`, `core/predict.py`
or `core/inputs.py`. Tests: `tests/app/test_app_lab.py`.

### 13.8 Option E: the two final models in the repository (6 December 2026)

A fresh-clone audit found that the Laboratory couldn't work outside this computer, for
two reasons. The models were git-ignored, and one model check re-scored the 25 internal
Stage 3 cases, which are deliberately kept out of the repository. These changes fix
both. The model files and their fingerprints are unchanged
(A `3fa4e324…`, B `c71b34e1…`).

| Before | Now | Why |
|---|---|---|
| `models/` fully git-ignored | A `.gitignore` exception for `models/experiment_a/random_forest_tuned.joblib` and `models/experiment_b/random_forest_tuned.joblib` (9.7 MB and 7.7 MB). The baseline models stay ignored. `*.joblib binary` in `.gitattributes` | Decision D3. Git must store the files byte for byte, because their SHA-256 is checked before loading |
| Ten checks; the last two re-scored the 25 internal cases | Eleven checks. Checks 1–8 are unchanged. 9: the manifest holds this model's hypothetical reference inputs, each passing the app's own input rules. 10: each is re-scored and must match its recorded full-precision probability within 1e-6, with the same class at 0.5 and at the threshold. 11 (optional): where the internal cases file exists, its SHA-256 and every re-score must match, and a failure turns the model off; where it doesn't exist, the check is shown as "not run", never as passed | A fresh clone can verify the models without any private file |
| — | 32 hypothetical reference inputs per model, made by `app/tools/reference_inputs.py` (see below) | Made-up values, not customer records. They are an integrity and reproducibility fixture: they show a copy of the model behaves exactly like the original. They are not evidence of accuracy, generalisation or real-world reliability, and the app doesn't describe them that way |
| Manifest version 1, with the 25 case labels | Manifest version 2. The internal cases are recorded by file, SHA-256 and count only. The replacement went through the writer's `--replace --reason` path, and `history` records that the fingerprints are unchanged | No case labels in the public repository |
| Missing model: "created by `scripts/run_experiment_*.py`" | "Part of the repository… a retrained model would have a different SHA-256 and would not be accepted" | Retraining can't restore a fingerprinted file |
| Model failures shown only in a collapsed expander | A banner at the top of the Laboratory names each model that is off and why. If both are off, the submit button is disabled and the checks panel opens. "Why the two results can differ" appears only when both models gave a result | The page no longer looks usable when it isn't |
| Tests needing private files failed in a clone | Markers `needs_internal_cases` and `needs_raw_data`. Without the files, these tests are skipped with the reason; with `CIP_REQUIRE_INTERNAL=1` they fail instead, so nothing is skipped on this computer. Privacy tests were split so only the part that reads the private file is marked. New tests cover the reference inputs, the publishable file list and a copy of only the publishable files | Clean results from a clone, with nothing skipped silently |

**How the reference inputs are chosen** (seed 2026, deterministic):
1. Draw 100,000 made-up inputs for one experiment, uniformly inside that experiment's
   input rules, and score them with its model. For choosing only, probabilities are
   rounded to 9 decimals. Inputs within 1e-6 of 0.5 or of the threshold are never
   chosen, so no recorded class depends on rounding.
2. Near the threshold: the 2 inputs with the highest probability below it and the 2 with
   the lowest probability above it.
3. Bands (p = rounded probability, t = threshold, mutually exclusive): exactly 0;
   0 < p < 0.05; 0.05 ≤ p < t; t ≤ p < 0.95; 0.95 ≤ p < 1; exactly 1. The first 4
   remaining inputs from each band, in pool order.
4. Fixed rows: every input at its minimum, and every input at its maximum.
5. A Total Spend pair: the first pool input whose probability changes by more than 0.001
   between Total Spend 500.00 and 500.01, recorded as two rows.

Every chosen input passes `inputs.validate` for its experiment. None equals a row of
either raw Kaggle file on all ten features; the writer refuses otherwise, and a separate
test checks this against the raw files. A and B each get their own inputs, inside their
own file's rules.

| | A (threshold 0.18) | B (threshold 0.47) |
|---|---|---|
| Near the threshold | 4 (0.095, 0.119 below; 0.208, 0.251 above) | 4 (0.463, 0.467 below; 0.471, 0.480 above) |
| From the bands | 24 | 24 |
| Fixed rows (minimum, maximum, Total Spend pair) | 4 | 4 |
| **Total** | **32** | **32** |
| By band: exactly 0 / below 0.05 / 0.05 to t / t to 0.95 / 0.95 to 1 / exactly 1 | 4 / 4 / 6 / 6 / 5 / 7 | 4 / 6 / 6 / 7 / 5 / 4 |
| Total Spend 500.00 → 500.01 | 0.993 → 1.000 | 0.026 → 0.021 |

The per-band counts include the near-threshold and fixed rows, which fall into a band too.

Changed: `.gitignore`, `.gitattributes`, `app/core/models.py`, `app/core/facts.py`,
`app/model_manifest.json`, `app/tools/write_model_manifest.py`,
`app/tools/reference_inputs.py` (new), `app/views/prediction_lab.py`,
`app/views/methodology.py`, tests in `tests/app/`, `README.md`, `docs/ROADMAP.md`.
Added: the two model files.

The options as I first set them out:

| # | Decision | Options | My recommendation |
|---|---|---|---|
| D1 | Phase numbering | (a) Keep the ROADMAP numbering (Phase 4 = explainability including the A/B comparison; 5 = risk scoring; 6 = dashboard) and mark Phase 5 as not started/deferred; (b) renumber so the comparison is Phase 5 | **(a)**: fewer edits, and it matches the reports already written. I've marked Phase 4 done and Phase 6 "planning done" in the ROADMAP, and left Phase 5 open |
| D2 | Subtitle "Retention Analytics" | (a) Keep it, with a note that retention analysis is outside the current scope; (b) change to something like "Customer Churn Prediction & Explainability" | **(b)**, because it describes what exists. If you prefer (a), the Overview says it plainly |
| D3 | Ship the two final models | (a) Commit them (17.5 MB) with a `.gitignore` exception and a manifest; (b) GitHub Release asset downloaded at start with a hash check; (c) no Laboratory online | **(a)**: simplest, and the hash and saved-case checks cover integrity |
| D4 | Row-level sample tables in the public repo | (a) Commit them after checking the Kaggle licence; (b) keep them local, and the app uses aggregate tables, PNGs and the 25 saved cases only | **Check the licence first** (ROADMAP question 3). If it's unclear, (b) |
| D5 | ROC/PR curves | (a) Show the saved PNG; (b) add a new read-only export script that rebuilds the holdout and saves curve points to a new folder (needs the raw data locally, no retraining) | **(a)** for now; (b) only if you want them interactive |
| D6 | Same input on both models in the Laboratory | (a) Separate tabs only; (b) an optional "copy these inputs to the other model" button, still shown separately | **(a)**. Putting outputs next to each other invites "which model is right", which the research can't answer |
| D7 | New dependencies | Add `streamlit` and `plotly`, pinned to the versions installed at step 6.1, in the single `requirements.txt` | Approve. One environment keeps the pickles' library versions identical |
| D8 | Commit and push | Phase 4 and later app work are uncommitted | I'll ask again before any commit; deployment (6.10) needs it |
