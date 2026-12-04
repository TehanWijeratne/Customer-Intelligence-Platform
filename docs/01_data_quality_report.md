# Phase 1 – Initial Data Quality Report

Date: 4 December 2026
Data: Kaggle, "Customer Churn Dataset" (muhammadshahidazeem), downloaded as `Customer Churn Dataset.zip`
Code: `src/churn/audit.py`, run with `scripts/run_audit.py`
Outputs: `reports/audit/` (all numbers below come from these files)

Every finding in this report is marked as one of these:

- **Verified**: I checked it directly in the data with the audit script.
- **Assumption**: I believe it, but I can't confirm it from the files alone.

---

## 1. Dataset overview

The zip contains two CSV files and nothing else. There is no documentation file.

| File | Rows | Columns | Missing values | Duplicate rows |
|---|---|---|---|---|
| `customer_churn_dataset-training-master.csv` | 440,833 | 12 | 1 fully empty row | 0 |
| `customer_churn_dataset-testing-master.csv` | 64,374 | 12 | 0 | 0 |

**Verified:** both files have the same 12 columns in the same order.

**Verified:** the training file has exactly one row where every value is empty. It is at pandas index 199,295, which is line 199,297 of the CSV. That empty row is the only reason pandas reads every training column (including `CustomerID` and `Churn`) as a float instead of an integer. Once the row is removed, all numeric columns hold whole numbers, except `Total Spend` (see section 5).

**Verified:** there are no duplicate rows in either file. This holds even when `CustomerID` is ignored, and no test row exactly matches a training row.

## 2. Data dictionary

The Kaggle files don't include column descriptions. The types, ranges and values below are verified. The meanings and units are my reading of the column names, so they are **assumptions**.

| Column | Type | Values (both files) | Likely meaning (assumption) |
|---|---|---|---|
| `CustomerID` | integer | train 2–449,999; test 1–64,374 | Row identifier, not a customer attribute |
| `Age` | integer | 18–65 | Customer age in years |
| `Gender` | text | Male, Female | Customer gender |
| `Tenure` | integer | 1–60 | Time as a customer, probably months |
| `Usage Frequency` | integer | 1–30 | How often the service is used, probably per month |
| `Support Calls` | integer | 0–10 | Number of support calls in some period |
| `Payment Delay` | integer | 0–30 | Days the payment was late |
| `Subscription Type` | text | Basic, Standard, Premium | Plan level |
| `Contract Length` | text | Monthly, Quarterly, Annual | Billing / contract period |
| `Total Spend` | number | 100–1000 | Total amount spent; the currency is unknown |
| `Last Interaction` | integer | 1–30 | Days since the last interaction |
| `Churn` | integer | 0, 1 | **Target.** 1 = churned, 0 = stayed |

The dataset doesn't say what time period these measures cover. It also doesn't say when churn was recorded relative to the other columns, which matters for leakage (see section 5).

## 3. Data quality assessment

**Missing values – verified.** Apart from the one empty training row, there are no missing values in either file.

**Data types – verified.** Train and test only disagree on types because of the empty row (float vs integer). Once that row is dropped, they match.

**Categories – verified.** Both files use the same category labels. I checked for labels that differ only by case or extra spaces and found none.

| Column | Training counts | Test counts |
|---|---|---|
| Gender | Male 250,252 · Female 190,580 | Female 34,353 · Male 30,021 |
| Subscription Type | Standard 149,128 · Premium 148,678 · Basic 143,026 | Standard 21,502 · Basic 21,451 · Premium 21,421 |
| Contract Length | Annual 177,198 · Quarterly 176,530 · Monthly 87,104 | Monthly 22,130 · Annual 21,410 · Quarterly 20,834 |

**Outliers – verified.** No numeric column has negative values, and none has values outside the 1.5 × IQR range. Every column stays inside a tidy, round-numbered range (for example 18–65 and 1–30), and the ranges are identical in both files. I see no outliers that need treating.

**Identifiers – verified.** `CustomerID` is unique within each file. The two files share 62,995 ID numbers, but these IDs don't refer to the same customers. For shared IDs, `Age` agrees only 2.1% of the time and `Tenure` only 1.6%. The ID is just a row number within each file. The training IDs also have 9,166 gaps between 2 and 449,999, which suggests rows were removed from an earlier version of the file.

## 4. Churn target distribution

| File | Churn = 1 | Churn = 0 |
|---|---|---|
| Training | 249,999 (56.71%) | 190,833 (43.29%) |
| Test | 30,493 (47.37%) | 33,881 (52.63%) |

**Verified:** neither file is badly imbalanced, so I don't think resampling methods like SMOTE are needed. The churn rate is still about 9 percentage points different between the two files. I'll still use stratified splits so every fold keeps the same class balance.

A churn rate above 50% is unusual for a real subscription business, where monthly churn is usually far lower. **Assumption:** this is one of several signs that the data is synthetic (see section 5).

## 5. Potential data quality concerns

This is the most important section. The two files don't behave like a random train/test split of one dataset.

### 5.1 In the training file, simple rules fully decide the label

**Verified.** In the training file, no non-churner meets any of these conditions:

- `Age` over 50
- `Support Calls` over 5
- `Payment Delay` over 20
- `Contract Length` = Monthly
- `Total Spend` under 500

These conditions flag 236,320 training rows, and **all of them** are churners. The remaining 204,512 rows churn at 6.7%. Predicting "churn" whenever any condition is true gets **96.9% accuracy on the training file**.

The same rule gets **53.3% accuracy on the test file**. In the test file, 50.4% of the flagged rows churn and 7.9% of the unflagged rows churn. For example, Monthly contracts churn at 100% in training but at 51.6% in test.

What this means: the training labels look like they were produced by hard cut-offs. A model trained on this file will probably learn those cut-offs and score close to 100% in cross-validation. That score wouldn't tell me how well it predicts churn in general.

### 5.2 Row order and `CustomerID` carry the label

**Verified.** When I group the training rows into ten bands by `CustomerID`:

- The first five bands are 97–100% churn.
- The sixth band is 75% churn.
- The last four bands are 0% churn.

The test file shows the same kind of pattern. The first seven ID bands are about 25–27% churn, and the last three are 93%, 100% and 100%.

What this means: the files are sorted in a way that relates to the label. I must drop `CustomerID` from the features. I must also shuffle before any split, because an unshuffled split would put mostly churners on one side.

### 5.3 Decimals in `Total Spend` relate to the label (training file only)

**Verified.** In the training file, 97.1% of non-churners have a non-integer `Total Spend` (such as 602.55), against 21.5% of churners. In the test file every value is a whole number.

What this means: a model could learn "has decimals = stays", which tells me nothing about real customers and doesn't exist in the test file. This looks like a side effect of how the data was generated, not real information. I plan to round `Total Spend` to whole numbers in both files before modelling, and I'll check how much the training results change when I do.

### 5.4 The test file comes from a different distribution

**Verified.** I compared each numeric column across the two files with the Kolmogorov–Smirnov statistic (0 = same distribution, 1 = no overlap):

| Column | Train median | Test median | KS statistic |
|---|---|---|---|
| Support Calls | 3 | 6 | 0.293 |
| Payment Delay | 12 | 19 | 0.239 |
| Total Spend | 661 | 534 | 0.202 |
| Age | 39 | 42 | 0.147 |
| Last Interaction | 14 | 15 | 0.068 |
| Usage Frequency | 16 | 15 | 0.042 |
| Tenure | 32 | 33 | 0.026 |

The link between features and churn also changes between files, not just the feature values:

- **Tenure:** in training, short-tenure customers churn more (55–63% vs about 54%). In test, short-tenure customers churn *less* (28–34% vs about 56%).
- **Last Interaction:** in training, churn jumps from about 49% to about 66% at day 16. In test it stays flat at about 47%.
- **Gender:** female customers churn more in both files (66.7% vs 49.1% in training; 55.1% vs 38.6% in test).

**Conclusion (verified finding, cautious interpretation).** The test file does contain the target, so it can be used for evaluation. But it isn't a holdout drawn from the same population as the training file. It follows different rules. A model's score on it will show how well the model copes with a shifted population, not how well it performs on data like the training set.

### 5.5 Possible leakage from the columns themselves

**Assumption / unknown.** The dataset doesn't say whether columns like `Last Interaction`, `Payment Delay` and `Support Calls` were measured before churn happened, or after it (for example, days since last interaction because the customer had already left). I can't check this from the files. I'll treat it as a limitation and not describe any of these columns as a cause of churn.

## 6. Recommended preprocessing strategy

These steps are my plan, not something I've done yet. Every step that learns from the data (encoding, scaling) will sit inside a scikit-learn `Pipeline`, so it is fitted on training folds only.

1. Drop the one fully empty training row, then cast the numeric columns and `Churn` to integers.
2. Drop `CustomerID` from the features. Keep it only to identify rows in outputs.
3. Shuffle with a fixed random seed before any split, because of the row-order pattern in 5.2.
4. Round `Total Spend` to whole numbers in both files (5.3). I'll compare results with and without this step so the effect is documented.
5. One-hot encode `Gender` and `Subscription Type`. Encode `Contract Length` as either one-hot or ordered (Monthly < Quarterly < Annual), and compare both.
6. Scale numeric features for models that need it (logistic regression). Tree models don't need scaling.
7. Don't remove outliers, since none were found.
8. Don't resample classes. Use stratified K-fold cross-validation and report ROC-AUC, PR-AUC, recall, precision and F1, not just accuracy.
9. Keep the two files separate. I won't merge them, because they follow different labelling patterns, and merging would hide that difference.

**Open decision:** how the two files should be used for training and evaluation. See "Outstanding questions" in `docs/ROADMAP.md`.

## 7. Potential analytical opportunities

- Compare churn rates by contract length, support calls, payment delay and spend in each file, with confidence intervals and chi-square or Mann–Whitney tests where they fit.
- Measure how much a model trained on one file loses when it is scored on the other. This shows how fragile a churn model is when the customer base changes.
- Compare simple, explainable models (logistic regression, a shallow decision tree) with gradient boosting, and check whether the extra complexity helps at all once the rule-like structure is accounted for.
- Use SHAP later to see whether the model has simply learned the cut-offs from 5.1.
- Group customers into risk bands from predicted probabilities, and describe each band's profile for retention planning.

## 8. Limitations and assumptions

- **The data is probably synthetic (assumption, based on verified signs).** These signs include exact cut-offs that fully decide the label, near-uniform feature distributions inside round ranges, step changes at round values, and label-sorted row order. Any "pattern" I find describes this dataset, not real customer behaviour.
- **No documentation.** The units, time periods and collection dates are unknown. Column meanings in section 2 are assumptions.
- **Unknown timing of measurements** (5.5), so I can't rule out leakage from the feature columns.
- **No business context.** There is no cost of losing a customer or cost of a retention offer. Any retention analysis will need clearly labelled example values.
- **Associations only.** Nothing in this dataset can show that a feature *causes* churn.
- I haven't checked the Kaggle dataset page for extra notes on how the files were made. That is still to do.
