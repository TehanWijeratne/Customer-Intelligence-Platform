# Phase 4, Stage 5: Experiment A and Experiment B compared

This report puts the two experiments side by side, using what Phases 1–4 already found.
Experiment A uses only the training CSV and Experiment B only the testing CSV. They are
two separate studies, each with its own split, cross-validation, holdout, model,
threshold and explanations.

- I never pooled the two files.
- I never scored a model from one experiment on the other's rows.
- I don't treat B as a validation of A. Phase 2 showed the two files were labelled
  differently, so B can't tell me whether A's model generalises (Phase 2 report, section 4D;
  Phase 3 report, section 12).

**What is new in this stage.** I retrained nothing, loaded no model, re-read no raw data,
and recomputed no Phase 1–4 result. `src/churn/explainability_comparison.py` reads the
saved outputs and lays them out side by side in `reports/explainability/comparison/`.
The only new numbers are Spearman rank correlations between importance rankings that are
already saved, and simple counts and sums of saved values (for example FP + FN).

## How to read the claims

I mark each claim with one of four labels:

| Label | Meaning |
|---|---|
| **[O] Observed** | A count, rate or setting read directly from a saved output. No inference. |
| **[S] Statistical** | An estimate with an uncertainty measure (CI, bootstrap, test) from Phases 2–4. |
| **[M] Model-derived** | A statement about how a fitted model behaves (SHAP, PDP/ICE, permutation, threshold crossing). It describes the model, not customers. |
| **[H] Hypothesis** | My interpretation. It fits the evidence but I have not tested it independently. |

Section 13 lists the main claims with their label and source file.

---

## 1. Summary

1. **[O]** Both experiments use the same model class and tuned settings, the same
   preprocessing and the same SHAP settings (`shap_summary.json`, `model_checks`).
   Their explanations still disagree on what matters:
   - the top three SHAP features are Support Calls, Total Spend and Contract Length in A,
     and Payment Delay, Support Calls and Tenure in B;
   - across the two experiments, the mean |SHAP| rankings correlate at only ρ = 0.19.
     This covers only 10 features, so it is a description, not formal statistical evidence.
2. **[S]/[M]** Within each experiment, three separate routes put the features in almost
   the same order (ρ = 0.98–1.00):
   - Phase 2 effect sizes, which use no model;
   - Phase 3 permutation importance;
   - Phase 4 mean |SHAP|.

   Each model's importance follows its own file's feature–churn relationships, and those
   relationships differ between the files (Phase 2: Tenure reverses, Last Interaction
   disappears, Contract Length falls from V = 0.43 to 0.06). So the difference between
   the experiments is strongly associated with each file's own feature–churn relationships.
   Because the method was held constant, the method settings are an unlikely explanation.
   But this doesn't prove that the files' characteristics are the only explanation
   (section 10). These ρ values also cover only 10 features and are descriptive.
3. **[M]** For every numeric feature with a real churn-rate step in its file, the largest
   SHAP step (Stage 3) and the largest PDP step (Stage 4) fall on the same pair of values
   as the largest churn-rate step that Phase 2 measured in the raw data. That is 6 of 6
   features in A and 5 of 6 in B; the sixth B feature, Last Interaction, has no real step
   in that file. Each model has picked up its own file's cut-offs, and the two files'
   cut-offs differ (for example Payment Delay 20→21 in A and 15→16 in B).
4. **[O]** Both final models are near-perfect on their own holdout:
   - A: 8 errors in 88,167 rows;
   - B: 4 errors in 12,875 rows.

   The linear baseline shows how differently the two files are built: its holdout error
   rate is 10.7% in A and 17.3% in B.
5. **[M]** Threshold sensitivity shows a different pattern in each model. Each result is
   measured under that experiment's own decision threshold, on its own holdout sample and
   with its own class mix, so the raw counts are not comparable measures of robustness.
   I compare only the direction of the pattern.
   - **A (threshold 0.18):** every predicted-stay row can be pushed over the threshold by
     changing one feature, but 886 of 1,134 predicted-churn rows can't be pulled back by
     any single feature.
   - **B (threshold 0.47):** the pattern runs roughly the other way. 255 of 1,053
     predicted-stay rows can't be crossed by one feature, against 7 of 946 predicted-churn rows.
6. **[S]/[M]** The two SHAP methods (path-dependent and interventional) agree in B
   (rank ρ = 1.00, no flagged feature). In A they disagree on four features.
   - Stage 4 linked this to A's interaction shares. B weakens that link: B's interaction
     shares are just as high (0.43–0.74, against 0.40–0.69 in A), yet both methods agree there.
   - **[H]** A better candidate is feature dependence. The largest feature–feature |ρ| is
     0.20 in A against 0.06 in B. I haven't tested this.
7. **Suitability.** Neither model, and neither dataset, is fit for real-world churn
   prediction (section 12). The labels behave like the output of rules, and the
   dataset has no documentation. The two files from the same source contradict each
   other, and there is no independent real-world data to validate against. What this
   project does show is a workflow that checks its own explanations; it says little about
   customer churn.

---

## 2. What is compared, and where it comes from

| Topic | Phase | Source files |
|---|---|---|
| Data, shift, feature–churn relationships | 1–2 | `docs/01_data_quality_report.md`, `docs/02_exploratory_data_analysis.md`, `reports/statistical_analysis/*.csv`, `summary.json`, `reports/eda/tables/*_spearman_correlation.csv` |
| Model performance, permutation importance | 3 | `docs/03_model_development.md`, `reports/models/comparison/` |
| Global SHAP, method agreement | 4.2 | `reports/explainability/experiment_*/shap_summary.json`, `tables/shap_global_importance.csv`, `tables/shap_method_agreement.csv` |
| Dependence, local cases | 4.3 | `local_summary.json`, `tables/shap_steps.csv`, `tables/local_cases.csv` |
| Interactions, PDP/ICE, threshold crossing | 4.4 | `interaction_summary.json`, `pdp_summary.json`, `crossing_summary.json`, related tables; `reports/explainability/stage4_methods_and_results.md` |
| This comparison | 4.5 | `reports/explainability/comparison/tables/*.csv`, `figures/*.png`, `comparison_summary.json` |

---

## 3. The two datasets

From Phases 1–2 (`dataset_a_vs_b.csv`, which copies `distribution_shift_train_vs_test.csv`,
`relationship_comparison_train_vs_test.csv` and the `*_largest_churn_rate_steps.csv` files).

| | A (training CSV) | B (testing CSV) |
|---|---|---|
| Rows after cleaning **[O]** | 440,832 | 64,374 |
| Churn rate **[S]** | 56.71% (56.56–56.86) | 47.37% (46.98–47.75) |
| Nine training-file rules match the label **[O]** | 99.997% | 50.3% (below the 52.6% from labelling everyone "stayed") |
| Largest feature–feature \|ρ\| **[O]** | 0.20 (Support Calls x Total Spend) | 0.06 (Payment Delay x Gender) |

**Feature distributions [S].** Support Calls (KS D 0.29; median 3 vs 6), Payment Delay
(0.24; 12 vs 19) and Total Spend (0.20; 661 vs 534) shift by a medium amount. Age shifts by a
small amount (0.15), and Contract Length a little (V 0.12; Monthly 19.8% vs 34.4%).
The other features barely shift.

**Feature–churn relationships [S]** (rank-biserial r or Cramér's V, 95% CI):

| Feature | A | B | Change |
|---|---|---|---|
| Support Calls | r = 0.646 (0.643–0.648) | 0.344 (0.336–0.353) | about half |
| Payment Delay | 0.336 (0.333–0.339) | 0.640 (0.633–0.646) | about double |
| Total Spend | −0.464 (−0.468 to −0.461) | −0.091 (−0.100 to −0.082) | much weaker |
| Contract Length | V = 0.434 (0.432–0.435) | 0.064 (0.055–0.074) | much weaker |
| Tenure | −0.060 (−0.064 to −0.057) | +0.223 (0.214–0.231) | **reversed** (both CIs exclude 0) |
| Last Interaction | 0.173 (0.170–0.176) | −0.003 (−0.012 to 0.006) | **gone** in B |
| Gender | V = 0.175 (0.173–0.178) | 0.165 (0.156–0.171) | about the same |

So the files differ in **what customers look like** (covariate shift) and in **how features
relate to churn** (concept shift). B's customers have more of the traits that mean "always
churns" in A (more calls, later payment, lower spend, more Monthly contracts). Yet B's churn
rate is lower. That alone shows the two files don't share one labelling logic (Phase 2,
section 4D).

Figures: `reports/eda/figures/effect_sizes_train_vs_test.png`,
`churn_rate_by_value_train_vs_test.png`, `distribution_comparison_train_vs_test.png`.

---

## 4. Model performance

Each experiment's own holdout, scored once (`performance_a_vs_b.csv`, copied from
`reports/models/comparison/tables/headline_cv_and_holdout.csv`):

| | A: logistic regression | A: random forest @ 0.5 | B: logistic regression | B: random forest @ 0.5 |
|---|---|---|---|---|
| Holdout rows | 88,167 | 88,167 | 12,875 | 12,875 |
| PR-AUC | 0.974 | 1.000 | 0.893 | 1.000 |
| ROC-AUC | 0.959 | 1.000 | 0.903 | 1.000 |
| F1 | 0.904 | 0.9999 | 0.819 | 0.9997 |
| Brier | 0.076 | 0.0001 | 0.125 | 0.0011 |
| FP / FN | 3,675 / 5,726 | 3 / 5 | 1,150 / 1,077 | 2 / 2 |
| Error rate | 10.7% | 0.009% | 17.3% | 0.031% |

At the Phase 3 thresholds the random forest makes 4 errors in A (at 0.18) and 5 in B (at 0.47).

**What this shows.**
- **[O]** Both files are almost perfectly separable by a tree model. The shuffled-label
  check dropped validation ROC-AUC to 0.497 (A) and 0.499 (B), so the near-perfect scores
  don't come from leakage (Phase 3, section 11).
- **[O]** The linear model does worse in B than in A (PR-AUC 0.893 vs 0.974). So B's labels
  follow straight-line trends less closely than A's, even though the forest separates both.
- **[H]** In A this was expected: nine yes/no rules reproduce the label. In B it was not:
  Phase 2 found no single-feature cut-off that fully decides the label, and no all-churn
  pair cell with at least 50 rows. Yet the forest still makes only 4 errors in 12,875 rows.
  My reading is that B's labels are also close to a deterministic function of the features,
  just through combinations of three or more features, or through smaller pure cells than
  Phase 2 searched for. Phase 2 did not search three-way combinations, so this is untested.
- These scores don't mean the models are good churn predictors. They mean each file's
  labels are close to a function of its own features (section 11).

Figure: `reports/models/comparison/figures/holdout_scores_a_vs_b.png`.

---

## 5. Global feature importance

![Importance A vs B](comparison/figures/importance_a_vs_b.png)

| Rank | A: mean \|SHAP\| (95% CI) | B: mean \|SHAP\| (95% CI) |
|---|---|---|
| 1 | Support Calls 0.179 (0.175–0.184) | Payment Delay 0.276 (0.270–0.281) |
| 2 | Total Spend 0.122 (0.118–0.125) | Support Calls 0.143 (0.139–0.148) |
| 3 | Contract Length 0.080 (0.076–0.084) | Tenure 0.099 (0.095–0.102) |
| 4 | Age 0.075 (0.070–0.080) | Gender 0.079 (0.076–0.082) |
| 5 | Payment Delay 0.069 (0.065–0.073) | Usage Frequency 0.069 (0.066–0.073) |
| 6 | Last Interaction 0.043 (0.042–0.045) | Total Spend 0.042 (0.040–0.045) |
| 7 | Gender 0.042 (0.040–0.044) | Age 0.035 (0.033–0.037) |
| 8 | Tenure 0.015 (0.013–0.016) | Contract Length 0.031 (0.029–0.033) |
| 9 | Usage Frequency 0.010 (0.009–0.011) | Subscription Type 0.002 (0.002–0.003) |
| 10 | Subscription Type 0.004 (0.003–0.005) | Last Interaction 0.0004 (0.0003–0.0004) |

(`importance_a_vs_b.csv`, copied from each experiment's `shap_global_importance.csv`. The
bootstrap rank ranges are in the same file. In B every rank is fixed; in A, Contract Length,
Age and Payment Delay overlap at ranks 3–5.)

**Rank agreement** (`rank_agreement.csv`; Spearman ρ over the 10 features):

| Comparison | ρ |
|---|---|
| within A: Phase 2 \|effect\| vs Phase 4 mean \|SHAP\| | 0.976 |
| within A: Phase 3 permutation vs Phase 4 mean \|SHAP\| | 0.988 |
| within A: Phase 2 \|effect\| vs Phase 3 permutation | 0.988 |
| within B: Phase 2 \|effect\| vs Phase 4 mean \|SHAP\| | 1.000 |
| within B: Phase 3 permutation vs Phase 4 mean \|SHAP\| | 0.988 |
| within B: Phase 2 \|effect\| vs Phase 3 permutation | 0.988 |
| across files: Phase 2 \|effect\|, A vs B | 0.333 |
| across files: Phase 3 permutation, A vs B | 0.273 |
| across files: Phase 4 mean \|SHAP\|, A vs B | 0.188 |

![Rank consistency](comparison/figures/rank_consistency_within_each_experiment.png)

**[O]** Inside each experiment, the three routes put the features in almost the same order.
Across experiments, every route gives a different order (ρ 0.188–0.333).

The three routes measure different things:
- the Phase 2 effect size is a plain association in the raw data, with no model;
- permutation importance measures how much the holdout score drops when a column is shuffled;
- SHAP measures each feature's contribution to the prediction.

All three agree within each file, and the model, tuning and SHAP settings are the same
in both. So SHAP, the model and the tuning are unlikely explanations for the gap between
A and B. The gap is strongly associated with the files' different feature–churn
relationships, but this doesn't prove that those relationships are the only explanation.

Two caveats:
- every ρ here, within and across files, covers only 10 features. It is a description,
  not formal statistical evidence (no p-values or CIs);
- the Phase 2 column ranks rank-biserial |r| and Cramér's V together, and those are on
  different scales.

---

## 6. Path-dependent vs interventional SHAP

![Method agreement](comparison/figures/shap_method_agreement_a_vs_b.png)

| | A | B |
|---|---|---|
| Rank correlation between the two methods **[S]** (500 rows) | 0.976 | 1.000 |
| Kendall τ | 0.911 | 1.000 |
| Same top three | no | yes |
| Rows with the same top feature | 81.4% | 96.0% |
| Features flagged (pre-set Stage 2 criteria) | Gender, Tenure, Usage Frequency, Subscription Type | none |

(`shap_method_agreement_a_vs_b.csv`, `comparison_summary.json`)

**[O]** Every flagged feature is in A, and none is in the top three for A.

**What Stage 4 said, and what B adds.** Stage 4 noted that A's four flagged features had
interaction shares of 0.58–0.69, near the top of A's range, and called that "consistent
with" the disagreement. B weakens that link:
- **[M]** B's interaction shares are 0.43–0.74, as high as A's or higher (Last Interaction
  0.74, Contract Length 0.70), yet nothing is flagged in B.
- So a high interaction share alone does not make the two methods disagree.

**[H] A better candidate: dependence between features.**
- Path-dependent TreeSHAP follows how the training rows were spread across the trees'
  splits. Interventional SHAP breaks the link between features. The two can only differ
  much when features depend on each other.
- **[O]** The largest feature–feature |ρ| is 0.20 in A and 0.06 in B.
- Phase 2 (section 3.4) found that the dependence in A comes from the labelling itself.
  Among training non-churners, Gender and Last Interaction correlate at 0.41, and Age and
  Support Calls at 0.31. Phase 2 explained this as selection bias: some combinations
  always churn, so they never appear among the non-churners.
- I have not tested this. A test would need, for example, interventional SHAP on a
  background with the dependence removed. So I treat it as a hypothesis.

---

## 7. PDP/ICE and where each method puts the steps

### 7.1 Steps line up with each file's own churn-rate steps

`steps_a_vs_b.csv` compares the largest one-step change found by three methods on the same
integer grid:
- the raw churn rate (Phase 2);
- the mean SHAP value (Stage 3);
- the PDP (Stage 4).

| Feature | A: Phase 2 / SHAP / PDP step | A: churn-rate jump (95% CI) | B: Phase 2 / SHAP / PDP step | B: churn-rate jump (95% CI) |
|---|---|---|---|---|
| Age | 50→51 (all three) | +0.642 (0.634–0.650) | 50→51 (all three) | +0.074 (0.036–0.112) |
| Payment Delay | 20→21 | +0.534 (0.527–0.542) | 15→16 | +0.478 (0.452–0.502) |
| Support Calls | 4→5 | +0.362 (0.357–0.368) | 4→5 | +0.286 (0.269–0.303) |
| Last Interaction | 15→16 | +0.169 (0.158–0.180) | Phase 2 9→10, SHAP 1→2, PDP not run | −0.028 (−0.058 to 0.002) |
| Tenure | 5→6 | −0.110 (−0.126 to −0.094) | 23→24 | +0.283 (0.241–0.322) |
| Usage Frequency | 9→10 | −0.065 (−0.077 to −0.054) | 5→6 | −0.153 (−0.182 to −0.124) |

- **[M]** In A, all three methods agree for all 6 features.
- **[M]** In B, they agree for 5 of 6. Last Interaction has no real step in B: its Phase 2
  CI includes 0, its SHAP range is 0.0007 (`shap_steps.csv`), and Stage 4 left it out of the
  PDP because its mean |SHAP| is below 0.01.

The models put their largest change exactly where each file's own churn rate jumps. The
files' steps differ (Payment Delay 20→21 vs 15→16, Tenure 5→6 vs 23→24, Usage Frequency
9→10 vs 5→6), so the models differ in the same way.

Total Spend is left out of this table:
- Phase 2 has no step table for it (it is near-continuous);
- Stage 3 binned it into 40 bins;
- the Stage 4 PDP steps are 500→501 (A) and 501→502 (B);
- in A, Stage 3 found 198 splits at 500.005 across the 200 trees, the most common split
  near 500, matching the Phase 2 rule "Total Spend < 500" (`local_summary.json`).

### 7.2 How much the average hides

![PDP heterogeneity](comparison/figures/pdp_ice_heterogeneity_a_vs_b.png)

**[M]** In both experiments, every feature included in the PDP is flagged: the average
curve hides how unevenly individual rows respond (A 10 of 10, B 8 of 8; `pdp_ice_a_vs_b.csv`).
The pattern differs between the files:

- **A:** at the largest step, rows nearly all either don't move or move with the PDP. The
  share moving against it is 0–0.5% for every feature except Total Spend (10.1%). The
  biggest PDP changes (Age +0.470, Contract Length +0.448, Payment Delay +0.444) are made of
  about half the rows jumping by close to the whole probability range while the other half
  stay still.
- **B:** every included feature has a small share moving against the PDP (1.1–4.0%), and
  the steps are smaller except for Payment Delay (+0.404) and Support Calls (+0.286).
- **[H]** Rows moving the "wrong" way are what you'd expect if a feature's effect depended
  on other features, rather than following a fixed cut-off. B shows more of this than A.
  But I haven't measured how much of it comes from interactions rather than from the
  forest's averaging.

---

## 8. Local explanations and threshold sensitivity

**Local cases [O]/[M]** (`local_cases.csv` in each experiment; Stage 3):

**Experiment A**
- **False positives:** all three sit at Total Spend = 500.00. Total Spend gives the
  largest push up in each (+0.543 to +0.568), and the model predicts churn because of the
  split at 500.005.
- **False negatives:**
  - The 5 false negatives at 0.5 all meet one of the training-file pair rules: Tenure with
    Usage Frequency (3 cases), or Basic plan with short Tenure (2 cases).
  - In every one, Tenure is the largest push toward churn, and the top push down is from
    Support Calls (4 cases) or Age (1 case).
  - These two pair rules are the weakest A interactions, at ranks 14 and 24 of 45
    (Stage 4).
- **[H]** The forest's errors in A sit on its rarest rules (3.9% and 1.6% coverage,
  Phase 2).

**Experiment B**
- None of the 5 errors at 0.47 (FN-1, FN-2, FP-1, FP-2, ET-1) is a confident mistake:
  their probabilities are 0.41–0.54.
- In all five, the largest push up is from Usage Frequency (+0.187 to +0.277).
- The largest push down varies: Gender (FN-1), Support Calls (FN-2) or Tenure (FP-1, FP-2, ET-1).

**Threshold sensitivity [M]** (`threshold_overview_a_vs_b.csv`,
`threshold_crossing_by_feature_a_vs_b.csv`):

![Threshold crossing](comparison/figures/threshold_crossing_a_vs_b.png)

This is a comparison of model sensitivity under each experiment's own conditions:
- its own decision threshold (0.18 in A, 0.47 in B);
- its own holdout sample;
- its own class distribution.

Each count describes how one model reacts at its own threshold. The counts are not
comparable measures of robustness between the two models, so I read only the direction
of each pattern.

| | A (threshold 0.18) | B (threshold 0.47) |
|---|---|---|
| Predicted-stay rows that no single feature can push over | 0 of 866 | 255 of 1,053 (24.2%) |
| Predicted-churn rows that no single feature can pull back | 886 of 1,134 (78.1%) | 7 of 946 (0.7%) |
| Features that can push 100% of predicted-stay rows over | Age, Support Calls, Payment Delay, Total Spend, Contract Length | none (highest: Payment Delay, 40%) |
| Feature that can pull most predicted-churn rows back | Support Calls, 9% | Payment Delay, 86% |
| Stage 3 cases no single feature can cross | 2 of 14 (CC-1, CC-2) | 0 of 11 |

How I read this:
- **[M]** At 0.18, A's model is easy to push toward churn: any one of five features, moved
  across its cut-off, does it for every predicted-stay row. That matches A's labels being an "OR"
  of rules: any single rule that fires means churn.
- **[M]** Most of A's churners are hard to pull back with one feature, because most of them
  meet more than one rule. CC-1 and CC-2 both meet Age > 50 and Payment Delay > 20.
- **[M]** At 0.47, B's model can usually pull a predicted churner back by changing Payment
  Delay alone (86%). Pushing a predicted-stay row over is harder, and for a quarter of them
  no single feature does it.
- **[H]** That fits B's labels needing several conditions together ("AND"-like), with
  Payment Delay as a near-necessary part. It is a reading of model behaviour, not of how
  the file was made.

The two thresholds differ (0.18 vs 0.47) because each was chosen by F1 on its own
out-of-fold predictions. Each crossing sample is 2,000 rows, but they come from different
holdouts (88,167 rows in A, 12,875 in B) with different class mixes (churn 56.71% vs
47.37% in the files). So the crossing results are not on
the same scale. "A's churners are harder to pull back" or "B is harder to push over"
describes each model at its own threshold. It doesn't mean one model is more robust
than the other.

---

## 9. Interaction patterns

From `interactions_a_vs_b.csv`, `interaction_by_feature_a_vs_b.csv` and Stage 4:

| | A | B |
|---|---|---|
| Pairs clear / weak / negligible (of 45) **[S]** | 20 / 13 / 12 | 22 / 8 / 15 |
| Strongest pair (mean \|pair total\|) | Age x Support Calls (0.0915) | Support Calls x Payment Delay (0.0930) |
| Top five pairs involving Support Calls | 4 of 5 | 2 of 5 |
| Top six pairs: sign pattern "mixed" / "opposes the shared push" | 5 / 1 | 6 / 0 |
| Interaction share across features | 0.40–0.69 | 0.43–0.74 |

- **[M]** In A, the strongest pairs follow the training-file rules: Age x Support Calls and
  Last Interaction x Gender are two of the four Phase 2 pair rules, at ranks 1 and 3.
  Support Calls appears in 4 of the top 5 pairs.
- **[M]** In B, the four strongest pairs all involve Payment Delay, Support Calls or Tenure,
  which are B's top three single features. The fifth is Age x Usage Frequency. None of A's pair rules was tested in B (Option C).
- **[M]** Both models rely heavily on interactions (shares around 0.4–0.7 in both), so in
  neither file can a feature's effect be read off its main effect alone.
- **[H]** Because the label is close to deterministic in both files, the interaction values
  describe the forest's version of each file's labelling structure. They are not evidence
  that these features combine in real customers.

---

## 10. Why the two experiments produce different importance and behaviour

This section joins the evidence into one explanation, step by step, and labels each step.

1. **[O] The method is held constant.** Both final models are tuned random forests with the
   same settings (200 trees, max depth 20, max_features 0.5, min_samples_leaf 2). They have
   the same preprocessing and the same 10 features. Both are explained with the same SHAP
   settings (2,000 stratified holdout rows, seed 42; `shap_summary.json`). So model choice,
   tuning and explanation settings are unlikely explanations for the differences. Holding
   these constant doesn't rule out everything else, for example the different holdout
   sizes or random variation in fitting.
2. **[S] The files' raw relationships differ.**
   - Phase 2 effect sizes with CIs show Tenure reversing, Last Interaction disappearing,
     Contract Length and Total Spend weakening, and Payment Delay strengthening.
   - Only Subscription Type's CIs overlap across the files. Gender's CIs don't overlap, but
     the values are close (V 0.175 vs 0.165).
3. **[M] Each model's importance follows its own file's relationships.** Within each file,
   the Phase 2 rank of features matches the SHAP rank (ρ 0.976 in A, 1.000 in B) and the
   permutation rank (0.988 in both). Across the files the ranks match poorly (0.19–0.33).
   All of these ρ values cover only 10 features and are descriptive, not formal
   statistical evidence.
4. **[M] Each model's steps sit on its own file's cut-offs.** The SHAP and PDP steps fall on
   the same values as each file's churn-rate steps (A 6 of 6, B 5 of 6, the sixth having no
   real step).
5. **[O] Covariate shift adds to it.** B's customers sit mostly on the "always churn" side of
   several A cut-offs. For example, A's rule Support Calls > 5 covers 26.9% of A's rows and
   51.5% of B's (Phase 2, section 4C). So even if the same rules applied, the features
   would matter in different proportions in each file.
6. **[H] Conclusion.** The differences between the two models are strongly associated
   with dataset-specific feature–churn relationships: each model follows its own file.
   My working explanation is that the two files were labelled by different processes and
   each model has recovered its own file's process. This fits all the evidence above, but
   the evidence doesn't prove that the files' characteristics are the only explanation.
   Without documentation of how the dataset was made, I also can't confirm that the files
   came from different rule sets rather than, say, one process with different settings
   or added noise.

What this explanation does **not** say:
- that either set of relationships describes real customers;
- that B is "right" and A "wrong", or the other way round;
- that a feature's importance means changing it would change churn.

---

## 11. The synthetic-data concerns, revisited

Phases 1 and 2 raised several signs that the data is generated rather than collected. This
table brings them together with what Phases 3–4 added, and what each sign means for
performance, interpretability and generalisation.

| Concern (where found) | Evidence | Effect on performance | Effect on interpretability | Effect on generalisation |
|---|---|---|---|---|
| **Labels follow simple rules** (P1 5.1, P2 4C) | **[O]** A: nine rules match 99.997% of labels; 14 churners unexplained. B: no pure cut-offs, yet the forest makes 4 errors in 12,875 holdout rows (P3) | Near-perfect tree scores in both files. CV can't separate the models, and tuning changed nothing (P3, sections 7–8) | **[M]** SHAP, PDP and crossing mostly recover the rules: steps at the same cut-offs, pair rules among the top interactions. The explanations are accurate about the model, but the model is a copy of a generator | Scores show how well the generator is recovered, not how well churn is predicted. They are an upper limit that real data wouldn't reach |
| **Step-shaped, near-uniform distributions** (P1 8, P2 3.2, 3.5) | **[O]** Flat blocks with jumps at round values (for example Age 50, Payment Delay 20) | Trees split exactly on the jumps | **[M]** The PDP/ICE curves are steps; at Age 50→51, 49.5% of A's rows move up (PDP +0.470) while 50.5% don't move | Real data has smooth, skewed features; these steps won't carry over |
| **Two files disagree** (P1 5.4, P2 4D) | **[S]** Tenure reverses, Last Interaction disappears, Contract Length V falls from 0.43 to 0.06; the rules match only 50.3% of B | Each file is near-perfect on its own | **[M]** Importance rankings correlate at only ρ 0.19–0.33 across the files (10 features; descriptive, not a formal test) | **[O]** The dataset has no single stable relationship to learn. Gender is the only one that stays about the same in both files (V 0.175 vs 0.165) |
| **Label-sorted row order** (P1 5.2, P2 4A) | **[S]** ID vs churn r = −0.98 (A), +0.61 (B); within each class, ID is unrelated to features (\|ρ\| ≤ 0.018) | Handled: ID dropped, rows shuffled; the shuffled-label check falls to chance (P3, section 11) | No effect after the fix | Shows the files were put together by a process I can't see |
| **Total Spend decimals mark a batch** (P1 5.3, P2 4B) | **[S]** Within the decimal block, V = 0.001 | No effect: truncating or rounding changed PR-AUC by at most 0.00004 (P3, section 3.3) | **[M]** A's forest splits at 500.005, so the three rows at exactly 500.00 that stayed are A's false positives (Stage 3) | A further sign of generation by batches |
| **Unusual churn rates** (P1 4) | **[O]** 56.7% and 47.4% churn | Classes are balanced, so no resampling was needed | – | Real churn is usually far rarer, so precision, recall and thresholds here won't transfer |
| **Unknown timing of measurements** (P1 5.5) | Unknown; can't be checked | If Last Interaction or Payment Delay were measured after churn, the scores would include leakage that no check here can see | Any SHAP reading of these features as "warning signs" assumes they were measured beforehand | A real deployment would need features fixed before the outcome |
| **Dependence created by the labelling** (P2 3.4) | **[O]** Within A's non-churners: Gender x Last Interaction 0.41, Age x Support Calls 0.31; max feature–feature \|ρ\| 0.20 in A vs 0.06 in B | – | **[H]** Probably why the two SHAP methods disagree only in A (section 6) | – |

**Overall.** The near-deterministic labels are what drive everything else:
- they explain the near-perfect scores;
- they explain why tuning and model selection had nothing to work with;
- they explain why every explanation method finds the same sharp steps.

The explanations are internally consistent and pass every check I set (additivity,
reproducibility, agreement with Phase 2), so they are good explanations of the models. But
the models stand in for a data generator, not for customer behaviour. That limits what the
explanations can say about churn.

---

## 12. Are these models and datasets suitable for real-world churn prediction?

**No.** This is my assessment, based on the evidence above.

**Reasons the data is not suitable:**

1. **The labels look rule-made.**
   - **[O]** In A, nine yes/no rules at round cut-offs reproduce all but 14 of 440,832
     labels.
   - **[O]** In B, a tree model gets 4 of 12,875 holdout rows wrong.
   - Real churn depends on things a dataset never records, such as competitors' offers or
     life events. So real data can't be separated this cleanly.
2. **No documentation or provenance [O].** There are no column definitions, units, time
   periods, collection dates or generation method. Phase 1 still lists checking the Kaggle
   page as an open task (ROADMAP question 3).
3. **Unknown timing [O].** I can't tell whether the features were recorded before churn.
   This leaves possible leakage that can't be checked.
4. **The two files disagree [S].** Two files from the same source give opposite Tenure
   effects and different top features. Without knowing which (if either) reflects real
   customers, there's nothing stable to generalise from.
5. **Unrealistic class balance [O].** Churn of 47–57% is far above typical rates, so any
   threshold, precision or recall here would not carry over.

**Reasons the models are not suitable:**

1. **No independent real-world validation.**
   - Each model was tested only on a holdout from its own file.
   - B is not a validation of A: the files follow different relationships, so a cross-file
     score would measure the difference between files, not model quality.
   - No real customer data was used anywhere.
2. **They memorise the generator.** Their explanations (Sections 5–9) show they rely on the
   files' exact cut-offs, for example Total Spend 500.005, Age 50.5 and Payment Delay 20.5
   in A. A real customer one unit across a cut-off would get an extreme change in
   predicted risk:
   - **[M]** Stage 4 showed A's three false positives flip with a Total Spend change of +0.01.
3. **Probabilities near 0 or 1 [O].** The random forest's predictions cluster at the
   extremes (Phase 3, section 9.2). They would give risk scores that look certain but have
   never been checked against real outcomes.
4. **Thresholds ignore costs [O].** The 0.18 and 0.47 thresholds maximise F1 on synthetic
   out-of-fold predictions, with no cost of a missed churner or of a retention offer.
5. **Nothing here is causal.** SHAP, PDP/ICE and threshold crossing describe the models.
   Threshold crossing in particular finds the smallest change that flips the model's output.
   That is not a change a customer could or should make.

**What would be needed before a model like this could be used on real customers:**
- documented real data, with features recorded before the churn date;
- validation over time (train on earlier months, test on later ones);
- an independent external sample;
- realistic churn rates and cost data for choosing a threshold;
- calibration checked on real outcomes;
- monitoring for shift after deployment.

None of this is possible with the current dataset.

**What the project does show.** It is a sound demonstration of a workflow:
- keeping separate experiments separate;
- leakage checks;
- choosing in advance and scoring the holdout once;
- checking explanations against the raw data and against each other;
- reproducibility;
- stating what each result can and cannot support.

The near-perfect scores are a finding about the dataset, not about churn prediction.

---

## 13. Evidence register

| Claim | Type | Source |
|---|---|---|
| A and B use the same model settings, features and SHAP settings | O | `experiment_*/shap_summary.json` |
| Churn rates 56.71% vs 47.37%, with CIs | S | `statistical_analysis/summary.json` |
| Tenure reverses, Last Interaction disappears, Contract Length weakens | S | `relationship_comparison_train_vs_test.csv` |
| Nine rules match 99.997% (A) and 50.3% (B) of labels | O | Phase 2 report 4C; `rules_evaluated_in_*.csv` |
| Holdout errors: RF 8 / 88,167 (A), 4 / 12,875 (B); LR error rate 10.7% vs 17.3% | O | `comparison/tables/performance_a_vs_b.csv` |
| Within-file rank agreement 0.976–1.000; across files 0.188–0.333 (10 features; descriptive, not formal statistical evidence) | M (rank correlations of S/M results) | `comparison/tables/rank_agreement.csv` |
| SHAP and PDP steps fall at each file's churn-rate step (6/6 A, 5/6 B) | M | `comparison/tables/steps_a_vs_b.csv` |
| All PDP features hide row-level variation (10/10, 8/8) | M | `comparison/tables/pdp_ice_a_vs_b.csv` |
| SHAP methods disagree on 4 features in A, none in B | S | `comparison/tables/shap_method_agreement_a_vs_b.csv` |
| Interaction shares overlap between files (0.40–0.69 vs 0.43–0.74) | M | `comparison/tables/interaction_by_feature_a_vs_b.csv` |
| Crossing patterns differ (A: 0 of 866 and 886 of 1,134; B: 255 of 1,053 and 7 of 946). Model sensitivity under each experiment's own threshold, holdout and class mix; the counts are not comparable measures of robustness | M | `comparison/tables/threshold_overview_a_vs_b.csv` |
| Feature dependence explains the A-only method disagreement | H | section 6; not tested |
| B's labels follow combinations of three or more features | H | section 4; not tested |
| B's labels are "AND"-like, A's "OR"-like | H | section 8; reading of model behaviour |
| A vs B differences are strongly associated with each file's own feature–churn relationships | S/M | sections 5 and 10 |
| The files were labelled by different processes (not proven to be the only explanation) | H | section 10; no generator documentation |
| The data is synthetic | H (based on O and S signs) | Phases 1–2 |
| Not suitable for real-world use | Assessment | section 12 |

---

## 14. Limitations of this comparison

- **It is only as good as Phases 1–4.** I reused their outputs and did not re-check them
  beyond confirming that the files exist and that the numbers here match them.
- **Rank correlations over 10 features** are descriptive. I report no p-values or CIs for
  them; with n = 10, swapping two neighbouring features moves ρ by about 0.012.
- **The Phase 2 ranking mixes measures.** Rank-biserial |r| (numeric features) and
  Cramér's V (categorical features) are ranked together. They are not on the same scale,
  so the Phase 2 column ranks are approximate.
- **Different holdout sizes and thresholds.** A's holdout is 88,167 rows and B's 12,875;
  the thresholds are 0.18 and 0.47. Percentages are compared; error counts are not directly
  comparable. The same applies to threshold crossing: it measures each model's sensitivity
  at its own threshold, on its own holdout and class mix, not comparable robustness.
- **One split and one seed per experiment** (Phase 3 limitation 3). All Phase 4 results use
  the 2,000-row Stage 2 sample from that one holdout.
- **The hypotheses in sections 4, 6, 8 and 10 are untested.** Testing them would need new
  analysis, for example three-way rule searches in B, or interventional SHAP with the
  dependence removed. That is beyond this stage's scope.

---

## 15. Validation

- **Sources unchanged.** All 340 files under `reports/`, `models/` and `data/raw/` that
  existed before this stage have identical MD5 hashes after it. The Stage 5 code only writes
  to `reports/explainability/comparison/` and this report.
- **No retraining.** The comparison code imports no training code and loads no model or
  raw data. It stops with an error if any of its 42 input files is missing.
- **Numbers checked.** Every number in this report was checked by a script against the
  saved files (Phase 2–4 outputs and `comparison/`).
- **Reproducible.** Two runs of `scripts/run_explainability_comparison.py` give
  byte-identical tables, figures and JSON.
- **Charts reviewed.** I looked at all five new figures for scales, hidden values and labels.
  Fixes made:
  - the shared y axis was being flipped twice, which put features in reverse order;
  - rank labels overlapped the bars;
  - the cut-off label overlapped the panel title.
- **Tests.** 5 new tests (`tests/test_explainability_comparison.py`); the full suite of
  156 tests passes.

## 16. Files

| Path | Contents |
|---|---|
| `src/churn/explainability_comparison.py` | Stage 5 tables and charts, from saved outputs only |
| `scripts/run_explainability_comparison.py` | Runs it (a few seconds) |
| `reports/explainability/comparison/tables/` | `dataset_a_vs_b`, `performance_a_vs_b`, `importance_a_vs_b`, `rank_agreement`, `shap_method_agreement_a_vs_b`, `steps_a_vs_b`, `pdp_ice_a_vs_b`, `threshold_overview_a_vs_b`, `threshold_crossing_by_feature_a_vs_b`, `interactions_a_vs_b`, `interaction_by_feature_a_vs_b` |
| `reports/explainability/comparison/figures/` | `importance_a_vs_b`, `rank_consistency_within_each_experiment`, `shap_method_agreement_a_vs_b`, `pdp_ice_heterogeneity_a_vs_b`, `threshold_crossing_a_vs_b` |
| `reports/explainability/comparison/comparison_summary.json` | Headline numbers and the list of files |
| `tests/test_explainability_comparison.py` | 5 tests |
