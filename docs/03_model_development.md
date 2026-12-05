# Phase 3: Model Development and Evaluation

This report covers how I built, compared, tuned and evaluated churn models for the two experiments set up in Phase 2:

- **Experiment A** uses only the training CSV (440,832 rows after dropping the one empty row).
- **Experiment B** uses only the testing CSV (64,374 rows).

They are two separate studies. Each file gets its own training portion, cross-validation and holdout. **The testing CSV is not used as a test set for Experiment A**, and no model from one experiment is scored on the other experiment's rows. Phase 2 showed the two files follow different relationships between the features and churn, so a cross-file score would measure the difference between the files, not how well a model generalises.

Every number in this report comes from a file in `reports/models/`. The code is in `src/churn/` and the scripts are in `scripts/`.

## 1. Summary

- **Both files are close to deterministic.** In each experiment, every tree-based model separates churners from non-churners almost perfectly: holdout PR-AUC 1.000, with 8 wrong out of 88,167 holdout rows in A and 4 wrong out of 12,875 in B. Experiment A's result was expected from the Phase 2 rules. Experiment B's was not: the training-file rules don't hold in the testing file, but the testing file has near-exact structure of its own.
- **These scores describe the data, not a useful churn model.** Real churn data almost never separates this cleanly. Scores near 1.0 here tell me the labels were very likely generated from simple threshold rules on the features. They don't tell me a model would work on real customers.
- **Logistic regression is the informative baseline.** It can only draw one straight boundary, so it can't reproduce the rule combinations. It reaches holdout PR-AUC 0.974 in A and 0.893 in B. The gap between it and the tree models measures how much of each file's labelling depends on thresholds and combinations rather than on smooth trends.
- **The leakage checks found nothing.**
  - `CustomerID` is never a feature.
  - No feature row appears in both the training portion and the holdout.
  - Refitting the final model on shuffled labels drops validation ROC-AUC to 0.497 (A) and 0.499 (B).
- **CV and holdout scores agree to within 0.003** for every model compared. There's no sign of overfitting that matters: the largest training-minus-validation F1 gap is 0.0017.
- **The two files lead the models in different directions.**
  - Contract Length dominates A's logistic regression (52% of its permutation importance) and barely matters in B.
  - Payment Delay is the strongest feature in B.
  - Tenure's coefficient changes sign.
  - Last Interaction drops to zero in B.
  - Gender is the only relationship that's the same in both files, matching Phase 2.
- **Total Spend precision made no difference.** Truncating or rounding changed validation PR-AUC by at most 0.00004 (always 0 or a small loss), so I kept the original values.
- **Tuning didn't improve anything.** In A, 13 of 15 HistGradientBoosting candidates and 5 of 15 random forest candidates scored PR-AUC 1.000000 in CV. In B, the best candidates were within 0.00001 of each other. So the search had almost nothing to separate them on.

## 2. How the experiments are set up

### 2.1 Order of work

Each experiment runs the same steps (`src/churn/experiment.py`). Each step only uses what the earlier steps were allowed to see:

1. **Split.** A shuffled, stratified split puts 80% of rows in the training portion and 20% in the holdout (seed 42). The holdout is set aside until step 7.
2. **Total Spend sensitivity.** I compared original, truncated and rounded values using 5-fold CV on the training portion only.
3. **Baseline comparison.** All six models with default settings, on the same five folds.
4. **Tuning.** A randomized search for logistic regression and the two strongest tree models, on the same folds.
5. **Selection.** The final model is chosen by a rule fixed in advance, and the choice is written to `selection.json` *before* the holdout is used.
6. **Threshold and calibration** from out-of-fold predictions on the training portion.
7. **Holdout.** Scored once, for the final model and the two baselines.
8. **Feature importance:** logistic regression coefficients, built-in tree importance, and permutation importance on the holdout.

| | Experiment A | Experiment B |
|---|---|---|
| Source file | training CSV | testing CSV |
| Training portion | 352,665 rows (56.71% churn) | 51,499 rows (47.37% churn) |
| Holdout | 88,167 rows (56.71% churn) | 12,875 rows (47.37% churn) |
| CV | stratified 5-fold, shuffled, seed 42 | same |

### 2.2 Why the splits are shuffled and stratified

Phase 2 found both files are sorted by label. An unshuffled split would put mostly churners on one side and non-churners on the other. Shuffling removes that. Stratifying keeps the churn rate the same in every part: the training portion and holdout differ by 0.000002 in A and 0.00003 in B.

### 2.3 Why the holdout is used only once

Cross-validation on the training portion makes every choice: Total Spend mode, model, hyperparameters and threshold. If I also used the holdout to choose between models, its score would no longer be an unbiased estimate, because I'd have picked whichever model happened to do well on it. Writing `selection.json` before the holdout step makes the order checkable.

The holdout reports only the final model and the two baselines. I didn't score every candidate on it, so it couldn't tempt me into choosing again.

## 3. Preprocessing

### 3.1 The pipeline

Every model is one scikit-learn `Pipeline` (`src/churn/preprocessing.py`):

```
SpendPrecision (original / truncate / round)
└─ ColumnTransformer
   ├─ 7 numeric columns → median imputer → StandardScaler (logistic regression only)
   └─ 3 categorical columns → most-frequent imputer → OneHotEncoder(handle_unknown="ignore")
```

This gives 15 model inputs: 7 numeric plus 2 + 3 + 3 one-hot columns.

**Why a pipeline prevents leakage.** Cross-validation receives the whole pipeline, so in every fold the imputers, scaler and encoder are fitted on that fold's training rows only. A test checks this directly: the scaler's fitted mean equals the training fold's mean, not the full data's (`test_scaler_is_fitted_inside_each_fold_only`). If I scaled the whole dataset first and then ran CV, each validation fold would already have shaped the scaling, which is a small but real leak.

**Why scale only for logistic regression.** Logistic regression's penalty treats every coefficient alike, so features need comparable scales, and scaling also makes the coefficients comparable (log-odds per standard deviation). Trees split on thresholds, which scaling doesn't change, so it would add nothing for them.

**Unseen categories.** `handle_unknown="ignore"` turns a category the encoder never saw into all zeros instead of raising an error. The data has no missing values, but the imputers keep the pipeline from breaking if a later file does. Both cases are tested.

### 3.2 CustomerID is excluded

Phase 2 showed `CustomerID` relates to churn only because the rows are grouped by label (rank-biserial r = −0.98 in the training file). Within each churn class it's unrelated to every feature. Using it would let a model learn the file's row order, not anything about customers.

It's excluded twice: `split_features_target` never puts it in X, and the `ColumnTransformer` drops any column it wasn't given (`remainder="drop"`). `config.json` and `leakage_checks.json` record the feature list for each run.

### 3.3 Total Spend: original, truncate or round

Phase 2 found that in the training file, rows from ID 204,107 onwards have decimals in `Total Spend` and earlier rows don't. That batch is mostly non-churners. Once the batch is held constant, decimals are unrelated to churn (Cramér's V = 0.001). The testing file has no decimals.

I didn't want to round or truncate just because it looked tidier, so I tested all three options in CV on the training portion with four models (logistic regression, decision tree, HistGradientBoosting, XGBoost). Before running it I fixed this rule: *keep "original" unless another mode raises mean validation PR-AUC by more than one fold-SD for at least 3 of the 4 models*.

**What each mode changes** (Experiment A training portion; `tables/spend_changes.csv`):

| Mode | Rows changed | Largest change | Rows moved across 500 |
|---|---|---|---|
| original | 0 | 0 | 0 |
| truncate | 191,402 | 0.99 | 0 |
| round | 191,402 | 0.50 | 19 |

Truncation can never move a value across 500, because `x < 500` is the same as `floor(x) < 500`. Rounding can, and it moved 19 rows in this portion (26 in the whole file, as Phase 2 found).

**Effect on performance** (mean validation PR-AUC over 5 folds; `tables/spend_cv.csv`):

| Model | original | truncate | round |
|---|---|---|---|
| Logistic regression | 0.97448 | 0.97444 | 0.97448 |
| Decision tree | 0.99991 | 0.99987 | 0.99987 |
| HistGradientBoosting | 1.00000 | 1.00000 | 1.00000 |
| XGBoost | 1.00000 | 1.00000 | 1.00000 |

No mode beat "original" for any model, so **both experiments keep the original values**. In B the three modes are identical, because there are no decimals to change.

**Why it makes no difference.** The decimals mark a batch of rows, and that batch has a very different churn rate. In A's training portion, rows with decimals churn at 22.6% and rows without at 97.3% (`tables/spend_decimal_probe.csv`). This table is a description, not a model input. But "has decimals" isn't something a threshold on the spend value can pick up: 412.37 and 412.00 sit next to each other on the number line. So the models can't use the batch marker, and removing the decimals takes nothing away from them. The relationship between Total Spend and churn is essentially unchanged by truncating or rounding (`tables/spend_relationship.csv`).

## 4. Models

I used the same six models in both experiments, with fixed random seeds. All models used sensible default settings before any tuning.

| Model | What it does | Why it's here | Main settings (baseline) |
|---|---|---|---|
| Dummy (majority class) | Predicts the most common class for everyone | The floor. Any model that can't beat it has learned nothing | `strategy="most_frequent"` |
| Logistic regression | Weighted sum of the features passed through a sigmoid; one straight boundary | Simple, interpretable baseline whose coefficients can be read directly | `C=1.0` (L2 penalty), `max_iter=2000`, scaled inputs |
| Decision tree | Splits the data with yes/no questions on single features | Can represent threshold rules exactly; shows what one unpruned tree does | defaults (unlimited depth) |
| Random forest | Averages many deep trees, each grown on a bootstrap sample with random feature subsets | Reduces a single tree's variance | 100 trees, `max_features="sqrt"` |
| HistGradientBoosting | Builds shallow trees one after another, each fitting the previous ones' errors, on binned features | Fast, strong default for tabular data | scikit-learn defaults (100 iterations, learning rate 0.1) |
| XGBoost | Regularised gradient boosting | Common industry baseline for tabular data | 300 trees, depth 6, learning rate 0.1, `hist` method |

**Why two baselines.** The dummy tells me whether a model has learned anything at all. In A the majority class is "churned", so the dummy predicts everyone churns: accuracy 0.567, recall 1.0, F1 0.724. That's a high-looking F1 for a model that has learned nothing, which shows why one metric is never enough. Logistic regression tells me how far a simple, additive model gets. If a complex model barely beats it, the extra complexity isn't worth it. If it beats it by a lot, as it does here, the labels depend on interactions or thresholds that a single linear boundary can't represent.

## 5. Metrics and how to read them

| Metric | What it measures | How to read it here |
|---|---|---|
| Accuracy | Share of all predictions that are right | Misleading on its own: the A dummy scores 0.567 and the B dummy 0.526 |
| Precision | Of customers flagged as churners, how many really churned | Cost of false alarms |
| Recall | Of real churners, how many were flagged | Cost of missed churners |
| F1 | Harmonic mean of precision and recall | One number for the churn class |
| Balanced accuracy | Mean of recall on churners and recall on non-churners | Every dummy scores 0.5 |
| ROC-AUC | Chance that a random churner gets a higher score than a random non-churner | Threshold-free ranking quality; 0.5 = random |
| PR-AUC (average precision) | Area under the precision-recall curve | Threshold-free; random = the churn rate. **My primary metric** because it focuses on the churn class |
| Brier score | Mean squared error of the predicted probabilities | Lower is better; checks the probabilities, not just the ranking |
| ECE | Weighted mean gap between predicted probability and observed churn rate, in 10 bins | Calibration; 0 = perfectly calibrated |

**Why accuracy alone isn't enough.** A model that predicts the majority class for everyone can score high accuracy while finding no churners (in B: accuracy 0.526, recall 0). Accuracy also hides which kind of error is being made: missing a churner and wrongly flagging a loyal customer have different costs. A unit test, `test_accuracy_can_look_good_while_recall_is_zero`, shows a case with 90% accuracy and zero recall.

## 6. Baseline comparison (cross-validation, training portion)

Mean over 5 validation folds (`tables/cv_summary.csv`):

**Experiment A**

| Model | Train PR-AUC | Val PR-AUC | Val ROC-AUC | Val F1 | Val accuracy | Val Brier |
|---|---|---|---|---|---|---|
| Dummy | 0.567 | 0.567 | 0.500 | 0.724 | 0.567 | 0.433 |
| Logistic regression | 0.974 | 0.974 | 0.960 | 0.906 | 0.896 | 0.075 |
| Decision tree | 1.000 | 0.9999 | 0.9999 | 0.9999 | 0.9999 | 0.0001 |
| Random forest | 1.000 | 1.000 | 1.000 | 0.9992 | 0.9991 | 0.0014 |
| HistGradientBoosting | 1.000 | 1.000 | 1.000 | 0.9999 | 0.9999 | 0.0001 |
| XGBoost | 1.000 | 1.000 | 1.000 | 0.9999 | 0.9999 | 0.0001 |

**Experiment B**

| Model | Train PR-AUC | Val PR-AUC | Val ROC-AUC | Val F1 | Val accuracy | Val Brier |
|---|---|---|---|---|---|---|
| Dummy | 0.474 | 0.474 | 0.500 | 0.000 | 0.526 | 0.474 |
| Logistic regression | 0.895 | 0.895 | 0.904 | 0.818 | 0.826 | 0.124 |
| Decision tree | 1.000 | 0.997 | 0.998 | 0.998 | 0.998 | 0.0016 |
| Random forest | 1.000 | 1.000 | 1.000 | 0.998 | 0.998 | 0.0063 |
| HistGradientBoosting | 1.000 | 1.000 | 1.000 | 0.9997 | 0.9997 | 0.0002 |
| XGBoost | 1.000 | 1.000 | 1.000 | 0.9998 | 0.9998 | 0.0001 |

How I read these:

- Every model beats the dummy by a wide margin in both experiments.
- In A, every tree model is near-perfect, as the Phase 2 rules predicted: the labels follow cut-offs such as Age > 50 or a Monthly contract, and those are exactly what trees split on. Logistic regression can't represent the combined rules (for example women whose last interaction was more than 15 days ago) with one linear boundary, so it stops at about 90% accuracy.
- In B, the same split between linear and tree models appears, with logistic regression lower (0.826 accuracy). The training-file rules match only 50.3% of the testing labels (Phase 2), so the trees aren't reusing A's rules. They're finding B's own thresholds, which my Phase 2 rule search, run on the training file only, didn't look for.
- Even the unpruned decision tree, which memorises its training rows (training F1 = 1.000), loses only 0.0001 F1 on validation in A and 0.002 in B. A tree can memorise and still generalise when the labels really do follow simple thresholds.

## 7. Hyperparameter tuning

After the baseline comparison I tuned logistic regression (always, as the interpretable baseline) and the two tree models with the highest validation PR-AUC. That was HistGradientBoosting and random forest in both experiments. I used `RandomizedSearchCV` with the same five folds, scoring PR-AUC: 10 candidates for logistic regression and 15 for each tree model. The holdout was never involved.

Search spaces (`config.json → search_spaces`):

| Model | Parameter | Range |
|---|---|---|
| Logistic regression | `C` | log-uniform in [0.001, 100] |
| Decision tree* | `max_depth` | 3, 5, 8, 12, 16, 24, None |
| | `min_samples_leaf` | integer in [1, 199] |
| | `criterion` | gini, entropy |
| Random forest | `n_estimators` | 100, 200 |
| | `max_depth` | None, 10, 20 |
| | `min_samples_leaf` | integer in [1, 49] |
| | `max_features` | sqrt, 0.5 |
| HistGradientBoosting | `learning_rate` | log-uniform in [0.02, 0.3] |
| | `max_leaf_nodes` | integer in [8, 63] |
| | `min_samples_leaf` | integer in [20, 199] |
| | `l2_regularization` | log-uniform in [0.0001, 10] |
| | `max_iter` | 100, 200, 300 |
| XGBoost* | `n_estimators` | integer in [100, 499] |
| | `learning_rate` | log-uniform in [0.02, 0.3] |
| | `max_depth` | integer in [2, 7] |
| | `subsample`, `colsample_bytree` | uniform in [0.6, 1.0] |
| | `min_child_weight` | log-uniform in [1, 20] |
| | `reg_lambda` | log-uniform in [0.1, 10] |

\* Defined but not used in these runs, because neither model was in the top two.

**Cost.** Experiment B took about 8 minutes in total. Experiment A took about 62 minutes on a 4-core laptop, and about 30 of those minutes were the random forest search. I kept 15 candidates because the scores had already hit the ceiling. More candidates couldn't have shown any improvement.

**Result: tuning changed nothing measurable.** Mean validation PR-AUC before and after tuning:

| | A: before | A: after | B: before | B: after |
|---|---|---|---|---|
| Logistic regression | 0.97448 | 0.97448 | 0.89529 | 0.89529 |
| HistGradientBoosting | 1.00000 | 1.00000 | 1.00000 | 1.00000 |
| Random forest | 1.00000 | 1.00000 | 0.99999 | 1.00000 |

For logistic regression, `C` makes no difference with hundreds of thousands of rows and 15 inputs: the penalty is tiny next to the data. For the tree models the candidates are tied or nearly tied (`tables/tuning_*.csv`). In A, 13 of the 15 HistGradientBoosting candidates and 5 of the 15 random forest candidates score PR-AUC 1.000000 to six decimals. In B none reaches exactly 1, but 12 HistGradientBoosting and 5 random forest candidates are within 0.00001 of the best. Differences that small are below the fold-to-fold variation, so the search has nothing real to rank them by. The tuned random forest did improve F1 and the Brier score slightly in both experiments. Its larger leaves give less extreme probabilities. These are small differences and I don't read much into them.

The CV score of a tuned model is slightly optimistic, because the same folds were used to pick its settings. With 15 candidates and scores at the ceiling, that bias is negligible here, but in a harder problem it would matter.

## 8. Choosing the final model

Rule (fixed before the run; `selection.json`): take the model with the best mean validation PR-AUC. Every candidate within one standard error of it (fold SD / √5) counts as equally good. The simplest of those is chosen, in the order dummy < logistic regression < decision tree < random forest < HistGradientBoosting < XGBoost, with an untuned model counted as simpler than its tuned version.

| | Experiment A | Experiment B |
|---|---|---|
| Best mean PR-AUC | HistGradientBoosting (tuned), 1.000000 | random forest (tuned), 0.999997 |
| Within one SE | HGB, HGB tuned, RF tuned | HGB, HGB tuned, RF tuned |
| **Chosen** | **random forest (tuned)** | **random forest (tuned)** |

Tuned parameters (the same in both experiments): 200 trees, `max_depth=20`, `max_features=0.5`, `min_samples_leaf=2`.

**A weakness in this rule that I should be open about.** With scores tied at or near 1.000, the "within one SE" set held three models, and the choice came down entirely to my complexity order. I put random forest before HistGradientBoosting, so a tuned random forest won over an untuned HistGradientBoosting. That order is a judgement call. HistGradientBoosting had the better CV Brier score in both experiments (A: 0.00006 vs 0.00015; B: 0.00021 vs 0.0014), so a rule with a calibration tie-break would have chosen it. I'm keeping the rule as written, because changing it after seeing the holdout would be choosing on the holdout. In a later phase I'd add "lowest Brier score" as the tie-break before running anything.

## 9. Threshold and calibration

### 9.1 Threshold

The default cut-off is 0.5. I also chose a cut-off that maximises F1 on the **out-of-fold** predictions of the training portion: each training row is scored by a model that didn't see it (`tables/threshold_curve_oof.csv`). The holdout played no part. Ties go to the threshold closest to 0.5.

| | Chosen threshold | Holdout at 0.5 (FP / FN) | Holdout at chosen threshold (FP / FN) |
|---|---|---|---|
| A | 0.18 | 3 / 5 | 3 / 1 |
| B | 0.47 | 2 / 2 | 3 / 2 |

With near-perfect separation the threshold barely matters: the curves are flat across most of the 0.05–0.95 range (`figures/threshold_curve_oof.png`). For logistic regression it would matter a lot, but threshold choice belongs to a model that's actually used. A real cut-off depends on the cost of a missed churner against the cost of an unneeded retention offer, and this project has no cost data yet. That's planned for Phase 5 (risk scoring).

### 9.2 Calibration

| | ECE, out-of-fold | ECE, holdout |
|---|---|---|
| A: logistic regression | 0.016 | 0.014 |
| A: random forest (tuned) | 0.001 | 0.001 |
| B: logistic regression | 0.012 | 0.014 |
| B: random forest (tuned) | 0.007 | 0.007 |

Logistic regression is well calibrated in both experiments: its points follow the diagonal (`figures/calibration_*.png`). The random forest's middle bins look badly off, but almost no rows fall in them: nearly every prediction is close to 0 or 1. Its ECE, which weights each bin by its rows, is therefore very low. The calibration charts size each marker by its bin's row count so this is visible.

## 10. Holdout results

Each experiment's own holdout, scored once (`tables/holdout_metrics.csv`):

| | Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Bal. acc. | Accuracy | Brier | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | Dummy | 0.567 | 0.500 | 0.567 | 1.000 | 0.724 | 0.500 | 0.567 | 0.433 | 38,167 | 0 |
| A | Logistic regression | 0.974 | 0.959 | 0.923 | 0.886 | 0.904 | 0.895 | 0.893 | 0.076 | 3,675 | 5,726 |
| A | Random forest (tuned) @0.50 | 1.000 | 1.000 | 0.9999 | 0.9999 | 0.9999 | 0.9999 | 0.9999 | 0.0001 | 3 | 5 |
| A | Random forest (tuned) @0.18 | 1.000 | 1.000 | 0.9999 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0001 | 3 | 1 |
| B | Dummy | 0.474 | 0.500 | 0.000 | 0.000 | 0.000 | 0.500 | 0.526 | 0.474 | 0 | 6,099 |
| B | Logistic regression | 0.893 | 0.903 | 0.814 | 0.823 | 0.819 | 0.827 | 0.827 | 0.125 | 1,150 | 1,077 |
| B | Random forest (tuned) @0.50 | 1.000 | 1.000 | 0.9997 | 0.9997 | 0.9997 | 0.9997 | 0.9997 | 0.0011 | 2 | 2 |
| B | Random forest (tuned) @0.47 | 1.000 | 1.000 | 0.9995 | 0.9997 | 0.9996 | 0.9996 | 0.9996 | 0.0011 | 3 | 2 |

Classification reports per class are in `tables/holdout_classification_report*.csv`. Confusion matrices are in `figures/holdout_confusion_matrices.png`.

### 10.1 CV against holdout

Holdout minus mean CV validation score (`tables/cv_vs_holdout.csv`):

| | Model | PR-AUC | ROC-AUC | F1 | Bal. acc. |
|---|---|---|---|---|---|
| A | Logistic regression | −0.0005 | −0.0007 | −0.0022 | −0.0025 |
| A | Random forest (tuned) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| B | Logistic regression | −0.0021 | −0.0015 | +0.0001 | +0.0007 |
| B | Random forest (tuned) | 0.0000 | 0.0000 | +0.0003 | +0.0003 |

Every difference is 0.0025 or smaller, so the CV estimates were a good guide to performance on unseen rows from the same file. The largest is logistic regression in A, where holdout F1 and balanced accuracy are about 0.002 below CV. That's roughly three fold-SDs, so it's probably a little more than chance, but it's about 200 rows out of 88,167 and doesn't change any conclusion. For the random forest the two agree to four decimals.

## 11. Overfitting and leakage checks

**Overfitting.**
- The largest training-minus-validation F1 gap across all models and both experiments is 0.0017 (random forest, B). The table is in `comparison/tables/cv_train_validation_gaps.csv` and the chart in `comparison/figures/cv_train_validation_gaps.png`.
- The unpruned decision tree and the default random forest fit their training folds perfectly but lose almost nothing on validation.
- So the models do memorise, but what they memorise holds up on new rows from the same file.

**Leakage** (`leakage_checks.json` in each experiment folder):

| Check | A | B |
|---|---|---|
| `CustomerID` not among the features | yes | yes |
| Training portion and holdout share no IDs or row indices | yes | yes |
| Holdout rows whose 10 feature values exactly match a training-portion row | 0 | 0 |
| Final model refitted on **shuffled labels**: validation ROC-AUC | 0.497 | 0.499 |
| Same, validation PR-AUC (random = churn rate) | 0.565 (rate 0.567) | 0.473 (rate 0.474) |

The shuffled-label check is the most direct one. If any information about the label were reaching the model by another route, such as row order, the ID or a preprocessing step fitted on all rows, the model would still score well when the labels are shuffled. It falls to chance in both experiments, while still fitting its own training folds (training ROC-AUC 0.9998 and 1.000). So the near-perfect scores come from the feature-label relationship itself, not from leakage.

## 12. Experiment A against Experiment B

This section compares two studies. It doesn't score either model on the other file (`reports/models/comparison/`).

### 12.1 Performance

| | A | B |
|---|---|---|
| Churn rate | 56.7% | 47.4% |
| Logistic regression, holdout PR-AUC | 0.974 | 0.893 |
| Logistic regression, holdout F1 | 0.904 | 0.819 |
| Final model, holdout PR-AUC | 1.000 | 1.000 |
| Final model, holdout errors at 0.5 | 8 of 88,167 | 4 of 12,875 |

Both files are close to fully separable by tree models. B is clearly harder for a linear model (PR-AUC 0.893 against 0.974), so B's labelling depends more on thresholds and interactions and less on smooth, one-direction trends.

### 12.2 What the models rely on

Logistic regression coefficients, standardised. Categorical levels are centred within each feature, because only the differences between levels are meaningful (`comparison/tables/lr_coefficients_a_vs_b.csv`):

| Feature | A | B | Change |
|---|---|---|---|
| Contract Length: Monthly | +6.80 | +0.28 | much weaker in B |
| Support Calls | +2.30 | +1.04 | weaker in B |
| Total Spend | −1.46 | −0.26 | weaker in B |
| Payment Delay | +0.92 | +1.89 | stronger in B |
| **Tenure** | −0.14 | +0.60 | **sign flips** |
| **Last Interaction** | +0.52 | −0.005 | **about 0 in B** |
| Usage Frequency | −0.13 | −0.52 | stronger in B |
| Age | +0.44 | +0.27 | similar |
| **Gender: Female** | +0.57 | +0.57 | **same** |
| Subscription Type | within ±0.08 | within ±0.06 | about 0 in both |

Permutation importance, as each feature's share of the total drop in holdout PR-AUC when that column is shuffled (`comparison/tables/permutation_importance_*.csv`):

| Feature | A: LR | B: LR | A: final RF | B: final RF |
|---|---|---|---|---|
| Contract Length | **52%** | 1% | 14% | 3% |
| Support Calls | 29% | 19% | **22%** | 20% |
| Total Spend | 11% | 2% | 18% | 4% |
| Payment Delay | 4% | **59%** | 13% | **41%** |
| Gender | 2% | 6% | 9% | 10% |
| Last Interaction | 1% | 0% | 9% | 0% |
| Age | 1% | 1% | 14% | 2% |
| Tenure | 0% | 10% | 0% | 15% |
| Usage Frequency | 0% | 3% | 0% | 6% |
| Subscription Type | 0% | 0% | 0% | 0% |

The importance rankings agree only weakly between the files: Spearman ρ = 0.31 for logistic regression and 0.27 for the final models. Only Support Calls is in the top three in both. This matches Phase 2 section 4D:

- Contract Length, Total Spend and Age, which carry several of the training-file rules, matter far less in B.
- Payment Delay, B's strongest single association in Phase 2 (r = 0.64), is B's most important feature.
- Tenure reverses direction and becomes important in B.
- Last Interaction has no effect in B at all.
- Gender is the one stable relationship.

**What this means.** A model from A would rely mainly on Contract Length, Support Calls and Total Spend, and would carry a Tenure effect in the wrong direction for B. So I would not expect a model trained on one file to work on the other. This is the main reason for Option C. I've deliberately not measured it with a cross-file score, which would mix model quality with the difference between the two files.

## 13. Feature importance: what it does and doesn't show

I used three kinds of importance:

1. **Logistic regression coefficients.** The change in log-odds of churn for a one-SD increase in a numeric feature, or for one category level relative to the feature's average. They describe the fitted linear model, and they're only reliable as far as the linear model fits: in A it misses the rule interactions.
2. **Built-in tree importance** (`tables/importance_builtin_*.csv`, mean decrease in impurity on the training portion). It's fast, but it favours features with many distinct values and it's measured on training data. In A it ranks Total Spend second (0.23), partly because Total Spend has the most distinct values.
3. **Permutation importance on the holdout.** The drop in PR-AUC when one original column is shuffled, with categorical columns shuffled as a unit. It's measured on rows the model didn't train on, so it's the most trustworthy of the three. I used a fixed 20,000-row sample of A's holdout (B's holdout is 12,875 rows, so all of it) and 5 repeats.

The holdout had already been scored when I computed permutation importance, and no decision depended on it.

**Correlation, predictive importance and causation are three different things.**
- **Correlation:** Phase 2 measured how each feature is associated with churn on its own.
- **Predictive importance:** how much a fitted model's scores depend on a feature, given the other features. A feature can be correlated with churn but unimportant to the model if another feature carries the same information.
- **Causation:** whether changing the feature would change whether a customer churns. Nothing in this project can show that. The data is observational and, from everything found so far, very likely generated from rules.

So "Payment Delay is the most important feature in B" means the model's predictions depend most on that column in that file. It does **not** mean that reducing payment delays would reduce churn.

## 14. Limitations

1. **The labels are almost certainly synthetic.** Near-perfect separation in both files, with simple threshold structure, isn't what real churn data looks like. Every score here shows how well the models recover each file's labelling rules, not how well they'd predict real customers.
2. **High scores leave nothing to choose between.** With PR-AUC at 1.000 for several models, CV can't rank them, tuning can't improve them, and the final choice came down to a tie-break order (section 8).
3. **One split and one seed per experiment.** The holdout scores come from one 80/20 split. The CV fold SDs suggest the variation is small, but I didn't repeat the whole experiment with other seeds.
4. **Tuning was light.** It used 15 candidates per tree model. That's enough here because the scores are at the ceiling, but it wouldn't be in a harder problem.
5. **Threshold choice ignores costs.** F1 weights false alarms and missed churners equally, which a real retention budget wouldn't.
6. **Permutation importance can understate correlated features**, though Phase 2 found very little correlation (VIF ≤ 1.13). It also used a 20,000-row sample in A.
7. **Logistic regression has no interaction terms.** That's on purpose, to keep it a simple baseline, but it means its coefficients in A describe a model that misses part of the structure.
8. **No cross-file transfer score.** I chose not to compute one (section 12). The shift evidence comes from comparing what each model relies on.

## 15. Recommendations and next steps

1. **Don't use these models for real retention decisions.** They reproduce the labelling rules of a synthetic dataset.
2. **Keep the two experiments separate in later phases.** The shift results in section 12 support Option C.
3. **For the explainability phase (Phase 4)**, the most useful question is whether the tree models in A have simply learned the Phase 2 cut-offs. For example, does the model's churn probability jump at Age = 50, Support Calls = 5 and Total Spend = 500? Partial dependence would show this more directly than SHAP values.
4. **Use the Brier score as a tie-break** in any future selection rule, and fix it before running.
5. **For risk scoring**, logistic regression in Experiment B is the more realistic case to practise on, because its probabilities are calibrated and spread across the range rather than all close to 0 or 1.

## 16. Reproducibility and files

From the project root, after the raw files are in `data/raw/`:

```powershell
.\.venv\Scripts\python.exe scripts\run_experiment_a.py      # ~60 min on 4 cores
.\.venv\Scripts\python.exe scripts\run_experiment_b.py      # ~8 min
.\.venv\Scripts\python.exe scripts\run_model_comparison.py  # seconds; needs both
.\.venv\Scripts\python.exe -m pytest
```

- Every random step uses seed 42: splits, CV folds, models, searches and permutation importance.
- Predicted probabilities are rounded to 12 decimals before any threshold is applied, and permutation importance scores the model with one thread. Without these, the random forest's multi-threaded prediction adds its trees up in a varying order, and the resulting 1e-16 differences were enough to move rows that sit exactly on a cut-off such as 0.47 (section 17).
- Saved tables and JSON round to 6 decimals and don't include timings. Two runs give identical CSV, JSON and PNG files (see the validation notes in section 17).
- `config.json` records every setting, the default model parameters, the search spaces, package versions and a fingerprint of the holdout IDs.
- Timings and progress go to `run.log`, which isn't tracked by Git. The fitted pipelines are saved to `models/experiment_*/` as joblib files and aren't tracked either.

| Path | Contents |
|---|---|
| `src/churn/preprocessing.py` | `SpendPrecision`, the preprocessing pipeline, splits, CV folds |
| `src/churn/model_training.py` | Model definitions, search spaces, CV, out-of-fold predictions, tuning, saving |
| `src/churn/model_evaluation.py` | Metrics, calibration, threshold curve, importance, charts |
| `src/churn/experiment.py` | The full experiment in order, the selection rule and the leakage checks |
| `src/churn/model_comparison.py` | A vs B tables and charts from saved outputs |
| `reports/models/experiment_a/`, `experiment_b/` | `config.json`, `metrics.json`, `selection.json`, `spend_decision.json`, `leakage_checks.json`, `tables/`, `figures/` |
| `reports/models/comparison/` | `comparison_summary.json`, `tables/`, `figures/` |
| `tests/test_preprocessing.py`, `test_model_training.py`, `test_model_evaluation.py`, `test_experiment.py`, `test_model_comparison.py` | 45 tests for Phase 3 (95 in total) |

## 17. Validation notes

I ran these checks on the final code before handing the phase over for review.

**Tests.** `pytest` runs 95 tests, all passing: 45 for Phase 3 and 50 from Phases 1 and 2. The Phase 3 tests cover:
- the preprocessing (CustomerID excluded, unseen categories, the scaler fitted inside each fold);
- the metrics (including a case with 90% accuracy and zero recall);
- the threshold and calibration code;
- the selection rule;
- the comparison tables;
- a small end-to-end experiment on synthetic data.

**The raw files are unchanged.** MD5 checksums before and after all runs:

| File | MD5 |
|---|---|
| `customer_churn_dataset-training-master.csv` | `a8d02f389b1e2a894b1decc4dfb658be` |
| `customer_churn_dataset-testing-master.csv` | `55289b95d9b4310f554778c725097c5b` |

**Leakage.** See section 11. CustomerID is never a feature. No holdout row's 10 feature values exactly match a training-portion row. The holdout is scored only after `selection.json` is written. The shuffled-label refit falls to chance in both experiments.

**Reproducibility.** I ran the full pipeline several times from an empty `reports/models/` folder:

1. **Runs 1 and 2** (both experiments): 64 of the 66 CSV and JSON files were identical. The two that differed were B's permutation importance for the random forest and the comparison table built from it.
2. **Run 3** (B only): the out-of-fold threshold curve differed from run 2.

Both came from the same cause. The random forest predicts with several threads, and each thread adds up its share of the trees, so the order of the additions changes from run to run. The probabilities then differ by about 1e-16. That's normally invisible, but averaging 200 trees puts many rows on a probability that's exactly a grid value such as 0.47, and 1e-16 decides which side of the cut-off they fall on.

I fixed it in the code, not in the outputs:
- predicted probabilities are rounded to 12 decimals before any threshold is applied (`model_training.churn_proba`);
- permutation importance scores the model with one thread.

Both changes have a test.

3. **Run 4** (both experiments and the comparison, on the fixed code) produced the results in this report.
4. **Run 5** (B again) matched run 4 on all 101 output files, byte for byte. That includes the PNG charts and the saved joblib models.

The fix changed only two kinds of table: the out-of-fold threshold curves and the random forest's out-of-fold calibration bins. In each, one or two rows that sat exactly on a cut-off now fall on a fixed side, for example one row moving between calibration bins 3 and 4 in A. No reported number changed:
- the chosen thresholds (0.18 and 0.47);
- the holdout results;
- the ECE values;
- `metrics.json` and `selection.json`.

Run times on a 4-core laptop: Experiment A 62 minutes, Experiment B about 8 minutes, comparison a few seconds.

**Report numbers.** I checked every number in this report against the run 4 files. That check corrected four permutation-importance shares by one percentage point and the description of the tuning ties in section 7.

**Charts.** I reviewed all 29 charts. Fixes made along the way:
- the CV legend no longer covers the bars;
- the dummy line is labelled in the precision-recall panel;
- calibration markers are sized by row count;
- threshold charts say when the y-axis is zoomed;
- vertical grid lines no longer cut through the holdout bar chart.
