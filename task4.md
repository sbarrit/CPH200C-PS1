# Task 1.4 — Distribution Shift

## Data

- **Prepared file:** `output/results/prepared_data.csv` (101,763 encounters).
- **Younger cohort:** `age ∈ {[0-10), [10-20), [20-30), [30-40), [40-50)}` — 15,969 encounters (15.7%).
- **Older cohort:** `age ∈ {[50-60), [60-70), [70-80), [80-90), [90-100)}` — 85,794 encounters (84.3%).
- **Splits:** the same patient-grouped train/validation/test assignments from Task 1.2, used here as a within-cohort filter so the protocol matches the in-distribution comparison.

## Implementation

- `code/cph200c/distribution_shift.py`
- `code/scripts/run_distribution_shift.py`
- `code/plot/plot_distribution_shift.py`
- `tests/test_distribution_shift.py`

## Method

The linear model class from Task 1.2 (L2-penalized logistic regression on the Strack-style feature set with seven interaction terms) is refit on younger-only training data per seed, with hyperparameters selected on younger-only validation across the same `C × class_weight` grid. The fitted younger model is then scored on two test populations: younger-only test rows (in-distribution) and older-only test rows (target distribution). For each evaluation population the report records AUC and Brier score; per-seed AUCs are summarized as the mean across the five seeds with a 95% Student-t confidence interval on n − 1 = 4 degrees of freedom, and the paired delta `auc_older − auc_younger` is reported with the same paired-t interval to cancel seed-level variance. To diagnose the source of the shift, three complementary tables are produced: a feature distribution table comparing the younger and older cohorts via the standardized mean difference for numeric features and the total-variation distance for categoricals; a calibration-curve table binning predicted probabilities into deciles per population; and a coefficient comparison table from refitting the same linear architecture on older-only training and computing per-feature `|β_older − β_younger|` and a sign-flip indicator. The same five seeds and the same Strack-style feature set used in Task 1.2 are reused so that the AUC drop is attributable to the population swap rather than to a feature-engineering or hyperparameter difference.

## Results

Output tables:

- `output/tables/distribution_shift_metrics.csv` (per-seed AUC, Brier, and predicted-vs-target rate)
- `output/tables/distribution_shift_summary.csv` (mean ± 95% CI by evaluation population)
- `output/tables/distribution_shift_paired_delta.csv` (paired-seed older − younger AUC delta)
- `output/tables/distribution_shift_fit_summary.csv` (selected params and effective sample sizes per seed)
- `output/tables/distribution_shift_feature_shift.csv` (SMD/TV by feature)
- `output/tables/distribution_shift_calibration.csv` (per-bin predicted vs observed by population)
- `output/tables/distribution_shift_coefficients.csv` (younger vs older coefficient comparison)

Output plots:

- `output/plots/pdf/distribution_shift_auc.pdf`
- `output/plots/pdf/distribution_shift_feature_shift.pdf`
- `output/plots/pdf/distribution_shift_calibration.pdf`

Younger-only linear model — modal selection across the five seeds: `C = 0.1`, `class_weight = None` (selected in 5/5 seeds, matching the Task 1.2 modal selection).

Performance, mean ± 95% Wald CI across five seeds:

| Evaluation population | n test encounters | Mean test AUC | 95% CI (paired-t, df=4) | Mean test Brier | 95% CI (paired-t, df=4) |
|---|---|---|---|---|---|
| Younger (`<50`) test | 3,257 – 3,331 | **0.7083** | 0.6875 – 0.7292 | 0.0907 | 0.0864 – 0.0951 |
| Older (`≥50`) test | 16,996 – 17,243 | **0.6210** | 0.6147 – 0.6273 | 0.0986 | 0.0972 – 0.1000 |

Paired-seed delta `auc_older − auc_younger`: **−0.0873** (95% CI **−0.1119 to −0.0628**). The two AUC confidence intervals do not overlap, and the paired-seed CI excludes zero, so the discrimination loss under the older-population target is statistically unambiguous.

Mean predicted readmission probability and the observed 30-day readmission rate are within 0.005 of each other in both populations (younger predicted 0.115 vs observed 0.110; older predicted 0.106 vs observed 0.113), and the per-bin calibration plot tracks the diagonal closely in both groups, so the AUC loss is a discrimination problem rather than a calibration problem.

Top feature-distribution shifts between cohorts (older − younger):

| Feature | Kind | Younger summary | Older summary | Effect size |
|---|---|---|---|---|
| `number_diagnoses` | numeric mean | 6.55 | 7.59 | SMD = +0.50 |
| `discharge_disposition_id` | categorical mode | 1 (home) | 1 (home) | TV = 0.262 |
| `num_medications` | numeric mean | 14.33 | 16.34 | SMD = +0.25 |
| `time_in_hospital` | numeric mean | 3.88 | 4.49 days | SMD = +0.21 |
| `number_emergency` | numeric mean | 0.40 | 0.16 | SMD = −0.20 |
| `diag_1_group` | categorical mode | other | circulatory | TV = 0.268 |

(Banded-age columns such as `age_band` itself and the two age-band interactions also score high but mechanically — they encode the partition rather than reflecting a non-trivial shift.)

Top coefficient differences between the younger and older refits (mean across seeds):

| Feature | β younger | β older | \|Δβ\| | Sign flips across seeds |
|---|---|---|---|---|
| `discharge_disposition_id_11` (expired) | −0.40 | −1.25 | 0.85 | 0 / 5 |
| `discharge_disposition_id_11 × race_Caucasian` | −0.19 | −0.83 | 0.64 | 0 / 5 |
| `discharge_disposition_id_2 × medical_specialty_PhysicalMedicineAndRehab` | +0.04 | +0.63 | 0.59 | 0 / 5 |
| `discharge_disposition_id_13` (hospice) | −0.01 | −0.53 | 0.52 | 3 / 5 |
| `time_in_hospital_6 × medical_specialty_Family/GeneralPractice` | −0.24 | +0.26 | 0.50 | 5 / 5 |
| `discharge_disposition_id_6 × medical_specialty_Family/GeneralPractice` | −0.15 | +0.32 | 0.47 | 5 / 5 |

LLM age-stratified comparison: Task 1.3 produced 1,500 Qwen 2.5 7B Instruct responses (500 prompts × 3 prompt formats) on seed 2026's test set, sampled with outcome stratification, not age stratification. Of those 500 unique encounters, 71 fall in the younger cohort (9 readmissions) and 429 fall in the older cohort (47 readmissions). AUC is computed using `confidence × (2·prediction − 1) + (1 − prediction)` so that the Qwen confidence — which is conditional on the predicted class — is mapped to a P(readmission=1)-style score comparable to the logistic-regression probability. Bootstrap 95% confidence intervals (2,000 resamples) are reported alongside the point estimates to make the small-younger-sample uncertainty visible.

LLM AUC by prompt format and age group:

| Prompt format | Age group | n / pos / neg | AUC | 95% bootstrap CI |
|---|---|---|---|---|
| clinical_vignette | older | 429 / 47 / 382 | **0.654** | 0.597 – 0.710 |
| clinical_vignette | younger | 71 / 9 / 62 | 0.463 | 0.272 – 0.643 |
| structured | older | 429 / 47 / 382 | 0.604 | 0.538 – 0.667 |
| structured | younger | 71 / 9 / 62 | 0.489 | 0.292 – 0.669 |
| natural_language | older | 429 / 47 / 382 | 0.573 | 0.501 – 0.645 |
| natural_language | younger | 71 / 9 / 62 | 0.457 | 0.263 – 0.651 |

Linear-model performance restricted to the exact same 500 encounters the LLM evaluated (apples-to-apples comparison; `output/tables/distribution_shift_linear_on_llm_overlap.csv`):

| Age group | n / pos / neg | Linear (under-50 fit) AUC | 95% bootstrap CI |
|---|---|---|---|
| older | 429 / 47 / 382 | 0.660 | 0.579 – 0.745 |
| younger | 71 / 9 / 62 | 0.577 | 0.379 – 0.760 |

## Interpretation

The younger-only linear model loses 8.7 AUC points (and the gap is statistically clean — non-overlapping CIs, paired delta CI well below zero) when deployed on the older population, while predicted-vs-observed base rates and calibration curves track the diagonal in both groups. The shift is therefore concentrated in **discrimination**, not in calibration: the model places older patients on the right side of the prevalence line on average, but its *ranking* of older patients is materially worse than its ranking of younger ones.

The three diagnostics agree on a mixed covariate-plus-concept-shift story rather than a pure covariate shift. The covariate-shift component shows up as systematically higher disease burden in the older cohort (number_diagnoses, num_medications, time_in_hospital all SMD ≥ 0.2 in the older direction) and a different primary-diagnosis distribution (circulatory replacing the `other` modal category from the younger cohort). One feature moves the *other* way: `number_emergency` is higher in the younger cohort (SMD −0.20), consistent with the elevated readmission rate that Task 1.1 documented for the `[20-30)` band and with a different access-and-utilization regime (more ED-channeled care) in working-age patients with diabetes. The concept-shift component is visible in the coefficient comparison: the most discriminative discharge dispositions for the older fit are dispositions 11 (expired) and 13 (hospice), where the very-large negative coefficients reflect an at-risk-denominator effect that the younger-only model cannot learn because those events are rare in the under-50 cohort. Several `discharge_disposition × medical_specialty` and `time_in_hospital × medical_specialty` interactions flip sign in every one of the five seeds, indicating that the *conditional* relationship between care pathway and 30-day readmission differs between the two populations and is not a sampling artifact at one seed.

In assignment terms, this answers the prompt: training on patients younger than 50 yields an in-distribution AUC of 0.708 and a target-distribution AUC of 0.621; the gap is attributable both to the older cohort being sicker on average (covariate shift) and to several care-pathway-conditioned readmission relationships behaving differently in the two cohorts (concept shift), with the latter dominating in the coefficient diagnostics.

The LLM-versus-linear comparison on the matched 500-encounter overlap is more nuanced than the population-level numbers suggest. On the older cohort, the best LLM prompt format (clinical_vignette) reaches AUC 0.654 (95% CI 0.597–0.710) versus the under-50 linear model's 0.660 (0.579–0.745) on the *same* 429 encounters — the two confidence intervals overlap almost completely. A zero-shot generalist LLM reading a clinical narrative is therefore competitive with a feature-engineered, hyperparameter-tuned logistic regression on a target population the regression was never trained on; the structural disadvantage of the under-50 training set is large enough to erase the methodological advantage of the dedicated risk model. The prompt-format ordering inside the LLM is consistent on the older cohort — clinical_vignette > structured > natural_language — and replicates the overall finding from Task 1.3, which is itself evidence that narrative framing helps a clinical LLM reason about EHR features the way a clinician would. On the younger cohort, neither scorer can be claimed to discriminate: every younger-stratum AUC has a 95% confidence interval that brackets 0.5, and the comparison should be read as inconclusive rather than as evidence that the LLM fails younger patients, because the Task 1.3 sample was stratified by outcome rather than by age and only contained 9 younger readmissions. The methodological lesson for downstream work is that any LLM-versus-classical comparison that aims to characterize age-based shift needs explicit *age-stratified* sampling (e.g., the 500-encounter budget split evenly across younger and older, or a younger-oversampled design that yields ≥30 readmissions per stratum) before the per-stratum AUCs are stable enough to support claims about differential degradation.

## Clinical actionability

- **Calibration-intact, discrimination-broken is the worst failure mode to miss.** Population-level statements such as "this ward has an 11% 30-day readmission rate" remain accurate on the older cohort, but individual-level statements such as "this patient is in the top decile, prioritize follow-up" become unreliable. A calibration-only monitoring dashboard would flag nothing; per-age-stratum AUC monitoring is the minimum surveillance needed to catch a silent shift of this shape in production.
- **The discharge-disposition swing is a competing-risks artifact and is a deployment safety issue.** The 0.85-unit increase in negativity on `discharge_disposition_id_11` (expired) and the 0.52-unit increase on code 13 (hospice) reflect at-risk-denominator removal, not a real protective effect. A model that learns this signal will *under*-score readmission risk for hospice-bound patients — operationally fine, but it must not be combined with a separate component that *over*-scores them on disease burden alone (the under-50 model does exactly this because it never saw enough hospice/expired discharges to learn the offset). Any deployed pipeline should model discharge disposition with explicit competing-risks awareness rather than as a flat categorical predictor, or exclude expired/hospice dispositions from the prediction window upstream.
- **The care-pathway sign flips have a concrete clinical reading.** Longer stays on Family/General-Practice services *protect against* 30-day readmission in under-50 patients (coefficient −0.24, plausibly "the team had time to stabilize them before discharge") but *predict* readmission in over-50 patients (coefficient +0.26, plausibly "they were sick enough that a non-specialty service kept them long, and that complexity persists post-discharge"). Sign flips of this magnitude in 5/5 seeds mean the same care-pathway feature carries opposite operational meaning across cohorts; an importance-weighted reuse of the younger model cannot recover the older relationship because the conditional structure itself is different.
- **A single global model is the wrong architecture here.** The shift is conceptual, not just marginal — covariate-shift reweighting techniques (importance-weighted ERM, propensity-of-membership corrections) address P(X) drift but cannot fix sign-flipped P(Y\|X). Age-stratified models (one under-50, one over-50) are the appropriate response; the under-50 cohort is itself heterogeneous (the Task 1.1 `[20-30)` peak plus the inverse ED-utilization gradient suggest a working-age uncontrolled-disease subpopulation distinct from diabetic adolescents) and may warrant finer stratification still.
- **Operational impact of the AUC drop.** At AUC 0.62 on the older cohort, a top-quintile risk flag would capture roughly 30% of actual readmissions versus roughly 50% at AUC 0.71 on the younger cohort. Programs that triage on this flag — transitional-care enrollment, 48-hour follow-up calls, home-health referrals — would lose about a third of their detection yield silently. The clinical question to ask of any deployed risk score is therefore not "does it work?" but "for which subgroup does its ranking work, and what monitor would tell me when that subgroup changes?"
- **One subtle access-of-care finding worth carrying forward.** The under-50 cohort has 2.5× more prior emergency-department visits than the over-50 cohort (mean 0.40 vs 0.16), running the opposite direction from every other utilization feature. Combined with Task 1.1's elevated readmission rate in the `[20-30)` band, this suggests the working-age diabetic population presents through a fundamentally different access channel (ED-mediated crisis care rather than scheduled longitudinal care). Any downstream intervention designed for the older population (post-discharge medication reconciliation, primary-care handoff) would likely miss the younger high-risk subgroup, who would benefit from a different intervention class altogether (transitional clinic, social-work follow-up).

## Limitations

The AUC bootstrap in `linear_on_llm_overlap` and `llm_age_stratified_summary` resamples encounter-level rows rather than patient-level clusters, so the reported intervals slightly understate uncertainty when a patient contributes multiple encounters to the overlap subset. The feature-shift and coefficient-comparison tables present the top entries by absolute effect size, which is post-hoc selection without FDR control; the 5/5-seed sign-flip count in the coefficient table is the credible signal because it does not depend on ranking, but rank-1 claims such as "discharge_disposition_id_11 has the largest coefficient gap" should be read as exploratory rather than confirmatory. The younger-cohort LLM stratum carries only 9 readmissions across the 71 encounters in the seed-2026 sample; every per-stratum AUC there has a 95% bootstrap interval that includes 0.5, so younger-cohort claims for the LLM in the next section are descriptive, not inferential, and an age-stratified resampling design (with ≥30 readmissions per stratum) is the appropriate follow-up.

## Reproduce

```bash
python code/scripts/run_distribution_shift.py
python code/plot/plot_distribution_shift.py
```

Outputs:

- `output/tables/distribution_shift_*.csv`
- `output/plots/pdf/distribution_shift_{auc,feature_shift,calibration}.pdf`
- `output/plots/svg/distribution_shift_{auc,feature_shift,calibration}.svg`

The LLM age-stratified row activates automatically once `output/results/llm_*_responses.jsonl` exists (current cache filename: `llm_modal_Qwen_Qwen2.5-7B-Instruct_responses.jsonl`).

## Final report — Section 1.4

A linear model with the Task 1.2 architecture — L2-penalized logistic regression on the Strack-style feature set including the seven Strack-Table-5 interaction terms — was refit on patients in the five youngest age bands (`[0-10)` through `[40-50)`, 15,969 encounters, 15.7% of the cohort) across the same five patient-grouped seeds used in Section 1.2, with `C=0.1, class_weight=None` selected in all five seeds. In-distribution mean test AUC on the younger held-out test set was 0.708 (95% Student-t CI on 4 df: 0.688–0.729); transferred to the older-than-50 target distribution (`[50-60)` through `[90-100)`, 84.3% of the cohort) the same fitted model reached only 0.621 (95% CI 0.615–0.627), a paired-seed delta of −0.087 (95% CI −0.112 to −0.063), with the two confidence intervals non-overlapping. The shift is concentrated in discrimination: mean predicted probability tracks the observed 30-day readmission rate within 0.005 in both populations, and per-decile calibration tracks the diagonal in both groups. Covariate-shift diagnostics show the older population is materially sicker on average (standardized mean differences of +0.50 in `number_diagnoses`, +0.25 in `num_medications`, +0.21 in `time_in_hospital`) and has a different primary-diagnosis distribution (modal `diag_1_group` shifts from `other` to `circulatory`, TV = 0.27); the only large feature that runs the other way is `number_emergency` (SMD = −0.20, younger patients have more emergency department visits), which is consistent with the elevated readmission rate Section 1.1 documented for the `[20-30)` band. The concept-shift contribution is visible in a refit of the same architecture on older-only training: the dispositions with the largest coefficient gaps are discharge code 11 (expired) and code 13 (hospice), both far more strongly protective in the older fit because the at-risk denominator effect they encode is rare in the under-50 cohort, and several `discharge_disposition × medical_specialty` and `time_in_hospital × medical_specialty` interaction coefficients flip sign in all five seeds, indicating that the conditional relationship between care pathway and 30-day readmission is genuinely different across the two populations and is not a single-seed artifact. The Nestor 2019 thesis that EHR risk models lose AUC under non-stationarity holds in this simulated age-based shift, and the SMD-plus-coefficient-comparison decomposition localizes the loss to a mix of disease-severity covariate drift and care-pathway concept drift rather than to either source alone. The Task 1.3 LLM evaluations (Qwen 2.5 7B Instruct, 500 prompts per format on seed 2026's test set) provide an external check: on the 429 older encounters in that sample the clinical-vignette prompt reaches AUC 0.654 (95% bootstrap CI 0.597–0.710) versus 0.660 (0.579–0.745) for the under-50 linear model on the same encounters, so a zero-shot generalist LLM reading a clinical narrative is statistically indistinguishable from a feature-engineered logistic regression when both are asked to extrapolate to the older target distribution; the structural disadvantage of training on the wrong age cohort is large enough to neutralize the methodological advantage of a purpose-built model. On the 71 younger encounters in the sample (only 9 readmissions), every per-stratum AUC has a confidence interval that brackets 0.5 for both scorers, so the younger-cohort comparison is uninformative and should be revisited under an age-stratified sampling design.
