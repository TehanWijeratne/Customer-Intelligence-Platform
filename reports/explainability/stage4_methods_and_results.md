# Phase 4, Stage 4: interaction values, PDP/ICE and threshold crossing

This note covers what I did in Stage 4, what came out, and what it does not show.
Every number here comes from a file under `reports/explainability/experiment_a/` or
`experiment_b/`, and I name the file next to each group of results. Experiment A (training
file) and Experiment B (testing file) are separate studies, with separate models,
holdouts and thresholds, and I never compare their numbers as if they were one study.

All of Stage 4 describes how the saved Phase 3 models behave. None of it says why
customers churn, and none of it describes what would happen if a customer changed
something in real life.

Code: `src/churn/explainability_effects.py` (calculations), `src/churn/explainability_plots.py`
(charts), `scripts/run_explainability.py --stage stage4`.

## 1. What I used

- The saved Phase 3 models (tuned random forest in both experiments), loaded and checked
  against the Phase 3 records the same way as in Stages 1-3. Nothing was retrained or tuned.
- The same 2,000 stratified holdout rows per experiment as Stage 2 (seed 42).
- The Phase 3 thresholds: A 0.18, B 0.47. A row is predicted churn when its probability
  is at least the threshold.
- No CustomerID or holdout row position appears in any Stage 4 table or chart. Cases are
  named FN-1, FP-2 and so on, as in Stage 3.

## 2. SHAP interaction values

### Method

- Path-dependent TreeSHAP interaction values for the churn class, on the probability
  scale. For each row this gives a 15 x 15 matrix over the one-hot model columns.
- I grouped the one-hot columns back to the 10 original features by adding up their
  blocks. The terms between two one-hot columns of the same feature (for example
  Contract Length_Monthly x Contract Length_Annual) cannot be a "pair of features", so I
  folded them into that feature's main effect and report their size separately
  (`mean_abs_within_feature_onehot_terms` in `interaction_by_feature.csv`).
- For a pair of features a and b, the pair total interaction for a row is
  2 x the interaction value (the value is split equally between the a,b and b,a cells).
  Mean |pair total| over the 2,000 rows is the pair's strength.
- Criteria I set before looking: a pair is "clear" when the lower end of its bootstrap
  95% CI (1,000 resamples) is at least 0.01, "weak" when it is at least 0.002, and
  "negligible" below that.

### Checks (`interaction_summary.json`)

| check | A | B |
|---|---|---|
| each row of the matrix sums to that row's SHAP value | within 1e-14 | within 1e-14 |
| base value + all terms = predicted probability | within 1e-13 | within 1e-14 |
| matrix is symmetric | within 1e-15 | within 1e-15 |
| grouped row sums vs the Stage 2 SHAP values saved in `shap_values_sample.csv` | max gap 5.0e-07 | max gap 5.0e-07 |

The 5.0e-07 gap is the rounding of the saved Stage 2 file (6 decimals), not a
difference in method.

### Experiment A results (`interaction_pairs.csv`, `interaction_by_feature.csv`)

20 of the 45 pairs are clear, 13 weak and 12 negligible. The five strongest:

| pair | mean abs pair total | 95% CI | rank range |
|---|---|---|---|
| Age x Support Calls | 0.0915 | 0.0873-0.0959 | 1 |
| Support Calls x Total Spend | 0.0730 | 0.0697-0.0764 | 2-3 |
| Last Interaction x Gender | 0.0694 | 0.0670-0.0718 | 2-3 |
| Support Calls x Contract Length | 0.0513 | 0.0477-0.0550 | 4-5 |
| Support Calls x Payment Delay | 0.0458 | 0.0424-0.0495 | 4-5 |

### The four Phase 2 pair rules in A (`interaction_suspected_pairs.csv`, `interaction_rule_cells.csv`)

For each rule I asked two questions, set before looking: is the pair's model interaction
clear, weak or negligible across all 2,000 rows, and inside the rule's own cell is the
mean pair interaction above zero (bootstrap CI lower bound > 0, meaning the pair adds
toward churn beyond the two features' separate effects)?

| Phase 2 rule | rank of 45 | strength | rows in rule cell | mean pair interaction in cell (95% CI) | reading |
|---|---|---|---|---|---|
| Support Calls >= 2 and Age < 10 x Support Calls | 1 | clear | 684 | -0.028 (-0.042 to -0.015) | model interaction, but not toward churn in the rule cell |
| Gender = Female and Last Interaction > 15 | 3 | clear | 293 | +0.118 (0.110 to 0.127) | clear model interaction, toward churn in the rule cell |
| Usage Frequency < 10 and Tenure 12-24 | 14 | clear | 83 | +0.139 (0.122 to 0.160) | clear model interaction, toward churn in the rule cell |
| Subscription Type = Basic and Tenure <= 5 | 24 | weak | 27 | +0.132 (0.107 to 0.163) | weak model interaction, toward churn in the rule cell |

The one-hot version of the last rule (only the Subscription Type_Basic column x Tenure)
gives a rule-cell mean of +0.1045, close to the grouped value; it is in
`interaction_rule_cells.csv` for comparison only.

**Age x Support Calls, post-hoc breakdown.** The negative mean in the first rule's cell
surprised me, given it is the strongest pair. After seeing it, I split the cell by
Support Calls band (`interaction_age_support_calls_posthoc.csv`; this split was not
planned in advance):

| Support Calls | Age < 10 x Support Calls | rows | mean pair interaction (95% CI) |
|---|---|---|---|
| 2-5 | yes | 161 | +0.150 (0.128 to 0.174) |
| 2-5 | no | 683 | -0.081 (-0.088 to -0.075) |
| 6+ | yes | 523 | -0.083 (-0.096 to -0.071) |
| 6+ | no | 13 | -0.255 (-0.330 to -0.197) |
| 0-1 | no | 620 | -0.036 (-0.042 to -0.031) |

(No row with 0-1 calls can meet Age < 10 x Support Calls, because every age is at
least 18.)

So the rule's cell mixes two groups. For rows with 2-5 calls the pair adds toward churn,
as the rule suggests. Rows with 6+ calls make up 523 of the 684 rows in the cell, and
for them the pair term is negative. This fits what Stage 3 showed: with 6+ calls the
Support Calls main effect alone already brings the prediction close to 1, and the
interaction term pulls back the part that would go past the ceiling. The 6+/no cell has
only 13 rows, below the 20-row minimum I use elsewhere, so I don't read anything into
its value.

**Sign pattern (`interaction_sign_pattern.csv`).** I also added a label, after seeing
the first results, for whether the pair term mostly works with or against the shared
direction of the two main effects. Last Interaction x Gender, Tenure x Usage Frequency
and Tenure x Subscription Type come out as "opposes the shared push (floor/ceiling-like)";
the top Support Calls pairs are "mixed". This label is descriptive and was not part of
the pre-set criteria.

**Link to Stage 2.** The four features where the two SHAP methods disagreed in Stage 2
(Tenure, Usage Frequency, Gender, Subscription Type) have interaction shares of
0.58-0.69, at the high end in A (`interaction_by_feature.csv`). A large interaction
share is one place where the two methods are expected to split credit differently, so
this is consistent with the Stage 2 disagreement. It does not prove that it caused it.

### Experiment B results

22 pairs are clear, 8 weak and 15 negligible. The five strongest:

| pair | mean abs pair total | 95% CI | rank range |
|---|---|---|---|
| Support Calls x Payment Delay | 0.0930 | 0.0898-0.0961 | 1 |
| Payment Delay x Gender | 0.0881 | 0.0858-0.0902 | 2 |
| Tenure x Payment Delay | 0.0812 | 0.0781-0.0845 | 3 |
| Tenure x Support Calls | 0.0752 | 0.0724-0.0779 | 4 |
| Age x Usage Frequency | 0.0531 | 0.0507-0.0555 | 5-6 |

All six top pairs come out "mixed" in the sign-pattern label. I did not test the
training-file pair rules in B; Option C keeps them out of B.

### Genuine model interaction vs descriptive coincidence

In Stage 3 a rule could look real because both features had high SHAP values in the
same rows. That alone can happen without any interaction: two features can each push
toward churn separately and simply be high together. The interaction value separates
these two: it only measures the part of the prediction that depends on the two
features together. So I treat a rule as matching the model only when the pair is at
least weak AND the rule-cell interaction is above zero. Last Interaction x Gender,
Tenure x Usage Frequency and (weakly) Tenure x Subscription Type meet this. Age x
Support Calls meets it only in the 2-5 calls part of the cell (post-hoc).

## 3. PDP and ICE

### Method

- Feature choice, set before looking (`pdp_features.csv`): Stage 2 mean |SHAP| at least
  0.01, or the feature is in a Phase 2 pair rule (A only). A uses all 10 features; B uses
  8 (Last Interaction and Subscription Type are below 0.01 in B and B has no pair rules).
- ICE: for each of the 2,000 rows, I set the feature to each grid value while every
  other feature keeps the row's own value, and record the predicted probability. The grid
  is every integer in the training range, or the real categories only (no artificial
  one-hot combinations). The PDP is the mean of the ICE curves.
- Charts draw 200 of the 2,000 ICE curves; every number uses all 2,000.
- Right-hand panel: the PDP inside groups of a partner feature. A uses the Phase 2 rule
  partner where there is one; otherwise the strongest SHAP interaction partner, split at
  its largest Stage 3 SHAP step.
- Where the PDP hides variation: at the PDP's largest one-step change I measure each
  row's own change. I flag the PDP as hiding variation when the SD of the rows' changes
  is bigger than the PDP change itself (set before looking).
- Check: every row's ICE value at its own feature value equals its normal prediction
  (max gap 0 in both experiments, `pdp_summary.json`).
- These are predicted probabilities, not SHAP values, and the y axis says so.

### Results (`pdp_ice_summary.csv`)

All included features in both experiments are flagged: in every case the average curve
hides that most rows do not move at the PDP's largest step while some move by almost the
full probability range.

| exp | feature | PDP largest step | PDP change | rows moving < 0.01 | rows moving with the PDP | rows moving against it |
|---|---|---|---|---|---|---|
| A | Age | 50 -> 51 | +0.470 | 50.5% | 49.5% | 0% |
| A | Payment Delay | 20 -> 21 | +0.444 | 54.3% | 45.7% | 0% |
| A | Contract Length | Annual -> Monthly | +0.448 | 54.35% | 45.65% | 0% |
| A | Total Spend | 500 -> 501 | -0.420 | 43.7% | 46.2% | 10.1% |
| A | Support Calls | 4 -> 5 | +0.181 | 70.7% | 28.8% | 0.5% |
| B | Payment Delay | 15 -> 16 | +0.404 | 43.65% | 52.35% | 4.0% |
| B | Support Calls | 4 -> 5 | +0.286 | 59.5% | 37.1% | 3.4% |
| B | Tenure | 23 -> 24 | +0.276 | 65.2% | 32.9% | 1.9% |
| B | Gender | Male -> Female | +0.165 | 76.0% | 22.0% | 2.0% |
| B | Age | 50 -> 51 | +0.061 | 86.45% | 12.3% | 1.25% |

The other features are in the same file. Two examples of what the PDP alone would hide:

- A, Age (`pdp_values.csv`): at age 45 the PDP is 0.547, but that is an average of
  groups at 0.277 (0-1 calls), 0.281 (2 calls), 0.351 (3 calls), 0.562 (4 calls) and
  1.000 (5 calls, and 6+ calls). Each group with 2-5 calls drops at the age where
  Age < 10 x Support Calls stops holding (20, 30, 40 and 50), and every group is near 1
  from age 51.
- A, Total Spend: 10.1% of rows go up, not down, at 500 -> 501, which the average
  -0.420 does not show.

## 4. Threshold crossing

### Method

- One feature at a time, all others fixed at the row's own values. For numeric features I
  try every integer in the training range; for Total Spend I try the value just below and
  just above every split point the forest uses, at the data's own resolution (A 0.01,
  giving 11,594 candidates; B 1, giving 901), so no crossing between grid points is missed.
  Categories use the real levels only.
- For each row and feature I record whether any value crosses the threshold, and the
  smallest change that does (ties: the increase is reported).
- Rows: the 14 (A) and 11 (B) Stage 3 cases, rebuilt and checked against
  `local_cases.csv`, plus all 2,000 sample rows. The Stage 3 case labels (FN, FP and so on)
  were set at the 0.5 cut-off; the charts now also show each case's prediction at the
  Phase 3 threshold.
- Check: each row's own value reproduces its own prediction (max gap 0, `crossing_summary.json`).

### Results

A (`threshold_crossing_summary.csv`, `threshold_crossing_no_single_feature.csv`):

- All 866 non-churners predicted stay can be moved across 0.18 by at least one feature
  alone; Age, Support Calls, Payment Delay, Total Spend and Contract Length each can do it
  for 100% of them.
- 886 of the 1,134 churners predicted churn cannot be moved below 0.18 by any single
  feature. The two confident churner cases (CC-1, CC-2) are among them.
- The three false positives (FP-1 to FP-3) all sit at Total Spend 500.00 and cross with
  +0.01 (to 500.01), matching the Stage 3 finding about the split at 500.005.
- FN-2 (p=0.024, the only Stage 3 false negative still below 0.18) crosses with Age +1,
  Support Calls +1, Payment Delay +6, Total Spend -118.14, Usage Frequency -3 or a change
  to Monthly.

B:

- 255 of the 1,053 non-churners predicted stay and 7 of the 946 churners predicted churn
  cannot be moved across 0.47 by any single feature.
- Every one of the 11 Stage 3 cases can be crossed by at least one feature.
- Only 1 row of the 2,000 is a false negative at 0.47.

These are distances inside the model. A change of +0.01 in Total Spend or "to Monthly" is
the smallest move that flips the model's output, not a realistic customer change and not
a recommendation.

## 5. Reproducibility and outputs kept

- Stage 4 was run twice from scratch after the last code change; all Stage 4 tables,
  JSON files and figures were byte-identical between the runs (md5).
- All 81 Stage 1-3 output files were byte-identical before and after both runs.
- Test suite: 151 tests pass, including 18 for Stage 4 (a fake project end to end, the
  interaction identities, chunking, the crossing grid on both sides of every split, and
  the post-hoc Age x Support Calls split).

## 6. Assumptions and limitations

- **Model behaviour only.** Interaction values, PDP/ICE and threshold crossing all
  describe the fitted forest. They say nothing about causes, and Experiment A's patterns
  come from a training file whose Phase 2 rules may reflect how the data was made.
- **Path-dependent interaction values.** They follow the trees' own split paths, so for
  correlated features they can share credit differently than the interventional SHAP
  values Stage 2 compared them with. I only computed the path-dependent version (it
  matches the Stage 2 values saved in `shap_values_sample.csv`); I did not try
  interventional interaction values, so for the Stage 2 disagreement features the
  interaction split could look different under that method.
- **One-hot features.** Grouping one-hot columns back to a feature is a sum, and the
  within-feature terms are folded into the main effect. They are small here (at most
  0.004 in A, 0.0017 in B), but a pair involving Subscription Type or Contract Length is
  still a sum over several columns, not one number the model learned.
- **Off-data combinations.** ICE and threshold crossing set one feature to values that may
  never occur together with the row's other values (for example Age 18 with 60 months of
  Tenure). The model's output there is not tested against any real row.
- **Integer grids.** PDP/ICE lines join integer grid points; the model's jump can sit
  anywhere between two of them. Threshold crossing uses the exact split points for Total
  Spend only; the other numeric features are integers in the data, so every reachable
  value is covered.
- **Single-feature changes only.** A row that cannot be crossed by one feature may still
  be crossed by changing two. I did not search over combinations.
- **Post-hoc parts.** The Age x Support Calls split and the sign-pattern label were added
  after I saw the results. I report them as descriptions, not as tests.
- **Sample.** Everything uses the 2,000-row Stage 2 sample per experiment, not the full
  holdout; the bootstrap CIs show the sampling spread of the means, not of the model.
- **B false negatives.** Only one sample row is a false negative at 0.47, so the B
  summary for that group describes one row.
