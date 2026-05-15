# Task 1.2 — Model Development

## Data

- **Prepared file:** `output/results/prepared_data.csv` (101,763 encounters).
- **Target:** 30-day readmission (`readmitted == "<30"`), prevalence 11.16%.
- **Splits:** patient-grouped train/validation/test (60%/20%/20%) across five seeds (2026–2030).

## Implementation

- `code/cph200c/features.py`
- `code/cph200c/modeling.py`
- `code/scripts/run_train_models.py`
- `code/plot/plot_model_performance.py`

## Method

Three model classes were compared on the same patient-grouped splits. The linear class is L2-penalized logistic regression on a Strack-style feature set: age binned to `[0,30)`, `[30,60)`, `[60,100)` per the logit-of-rate inflection in Strack 2014 Figure 2; `weight` and `payer_code` dropped for ~97% and ~52% missingness; `medical_specialty`, `race`, and the three diagnosis columns carry `"Missing"` as an explicit category level rather than being mode-imputed; the three ICD-9 columns are collapsed to nine clinically meaningful buckets following Strack Table 2; seven pairwise interactions identified as significant in Strack Table 5 are constructed as string-concatenation columns prior to one-hot encoding. The tree class is `HistGradientBoostingClassifier` with native categorical handling on the same nine-bucket ICD-9 representation and native NaN handling for numerics. The neural class is a two-layer `MLPClassifier` (64 or 64→32 units) on the same one-hot matrix as the linear model, kept low-capacity following Nestor 2019's finding that high-capacity recurrent and deep models lose AUC under EHR non-stationarity. Per-class hyperparameter selection used validation AUC; reported test AUC is the mean across the five seeds with a 95% paired Student-t confidence interval (df = n − 1 = 4), appropriate for the small-sample regime.

## Results

Output tables:

- `output/tables/model_performance.csv` (15 rows: 5 seeds × 3 model classes).
- `output/tables/model_performance_summary.csv` (3 rows: per-class summary).

Output artifacts:

- `output/results/best_model.joblib`
- `output/results/best_linear_model.joblib`
- `output/results/model_registry.json`

Output plot:

- `output/plots/pdf/model_auc.pdf`, mean test AUC ± 95% CI bar plot.

Overall test AUC across five patient-grouped splits:

| Model class | Mean test AUC | 95% CI (paired-t, df=4) | Std (between seeds) |
|---|---|---|---|
| Tree (HistGradientBoosting) | **0.6768** | 0.6756 – 0.6780 | 0.0010 |
| Neural (MLP, 64 or 64→32) | 0.6695 | 0.6639 – 0.6751 | 0.0045 |
| Linear (L2 LR + Strack interactions) | 0.6661 | 0.6611 – 0.6710 | 0.0040 |

Best hyperparameters selected by validation AUC (modal selection across the five seeds):

| Model class | Selected configuration |
|---|---|
| Linear | `C = 0.1`, `class_weight = None` (4/5 seeds; balanced in seed 2028) |
| Tree | `learning_rate = 0.05`, `max_leaf_nodes = 31` (3/5 seeds; 63 leaves in seeds 2026 and 2030) |
| Neural | `hidden_layer_sizes = (64,)` or `(64, 32)` (split 2/3 across seeds); `alpha ∈ {1e-4, 1e-3}` mixed |

Linear-model coefficient summary on `best_linear_model.joblib`:

- 15 of the top-25 absolute coefficients are interaction terms.
- The recurring interaction families are `discharge_disposition × race` (5 of the top-25), `discharge_disposition × medical_specialty` (6), and `discharge_disposition × time_in_hospital` (3).
- The Strack-headline interaction `A1Cresult × diag_1_group` does not enter the top-25.

Diagnosis grouping (`diag_1_group`) counts after Strack mapping, compared to Strack 2014 Table 2 share-of-encounter values:

| Group | Our share | Strack 2014 share |
|---|---|---|
| circulatory | 29.9% | 30.6% |
| respiratory | 14.2% | 13.6% |
| digestive | 9.3% | 9.3% |
| diabetes | 8.6% | 8.2% |
| injury | 6.9% | 6.7% |
| musculoskeletal | 4.9% | 5.8% |
| genitourinary | 5.0% | 4.9% |
| neoplasms | 3.4% | 3.6% |
| other | 17.9% | 17.3% |

## Interpretation

Gradient-boosted trees win the predictive comparison by a small but consistent margin; the neural network and the Strack-style logistic regression are interchangeable on AUC, leaving coefficient interpretability as the practical differentiator between them. The interaction families that dominate the linear coefficients are the same families Strack 2014 flagged as significant for inference, providing a methodological replication of the claim that interactions carry signal in this cohort. Strack's headline `HbA1c × primary-diagnosis` finding does not translate into a top-magnitude predictive contribution under the present sample size and penalization regime; HbA1c was measured in only 18.4% of encounters in Strack's cohort and at a similar rate here, so the corresponding interaction dummy is sparse and L2-shrunk.

## Limitations

The hyperparameter grid is asymmetric on class-imbalance handling: `class_weight ∈ {None, "balanced"}` is searched for the linear class only. `HistGradientBoostingClassifier` supports `class_weight` (sklearn ≥1.4) and `MLPClassifier` accepts `sample_weight` via `fit`; neither is exercised here. The asymmetry is deliberate — it keeps the cross-class comparison anchored to the Strack-faithful linear baseline — but at the cohort's 11% prevalence it places a small inferential burden on the tree and neural classes that the linear class does not bear, and the modal selection of `class_weight=None` in 4/5 seeds for the linear class indicates that re-weighting does not materially change the linear AUC either.

## Reproduce

```bash
python code/scripts/run_train_models.py
python code/plot/plot_model_performance.py
```

## Final report — Section 1.2

We compared three model classes — L2-penalized logistic regression with Strack-style features and interactions, a histogram gradient-boosted tree with native categorical handling, and a two-layer multilayer perceptron — across five patient-grouped train/validation/test splits, with per-class hyperparameters chosen by validation AUC and reported test AUC summarized as the mean across the five seeds with a 95% Student-t confidence interval on n − 1 = 4 degrees of freedom. The boosted model achieved a mean test AUC of 0.677 (95% CI 0.676–0.678) at `learning_rate=0.05` and 31 leaves; the multilayer perceptron 0.670 (0.664–0.675) at `(64,)` hidden units and `alpha=1e-4`; the logistic regression 0.666 (0.661–0.671) at `C=0.1` without class reweighting. All three sit within the assignment's 0.65–0.70 expectation; the boosting confidence interval does not overlap either of the other two, while the neural and linear intervals overlap fully. Boosting was selected as the best overall model on a combination of predictive margin, near-zero between-seed variance (std 0.001 versus 0.004–0.005), and feature-engineering parsimony — it required only the nine-bucket ICD-9 grouping that the native-categorical implementation needs to respect its cardinality cap. The linear model's contribution to the analysis is interpretive rather than predictive: fifteen of its twenty-five largest absolute coefficients are interaction terms, recurring most often in the `discharge_disposition × medical_specialty` (six), `discharge_disposition × race` (five), and `discharge_disposition × time_in_hospital` (three) families — the same families Strack 2014 reports as significant in Table 5. Strack's headline `HbA1c × primary-diagnosis` interaction does not enter the top-25 absolute coefficients; HbA1c was measured in 18.4% of encounters there and at a similar rate here, so the L2-penalized dummy is shrunk toward zero despite remaining interpretable in an unpenalized inferential fit. The low-capacity neural class was chosen following Nestor 2019, which reports that lower-capacity models outperform deeper recurrent architectures on tabular EHR prediction under temporal drift; the empirical tie between the multilayer perceptron and the logistic regression is consistent with that prior, with the neural model contributing neither additional accuracy nor inferential transparency over the linear baseline. The five-seed protocol holds the test set fixed up to patient-grouped permutation but does not adjust the hyperparameter grid for class imbalance in the tree and neural classes — both extensions are deliberately deferred to keep the cross-class comparison anchored to the Strack-faithful linear baseline.
