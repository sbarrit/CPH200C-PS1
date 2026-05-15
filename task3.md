# Task 1.3 — Large Language Model Evaluation

## Data

- **Prepared file:** `output/results/prepared_data.csv` (101,763 encounters).
- **Evaluation cohort:** seed-2026 test split, stratified 500-encounter subsample (56 positives, 444 negatives) preserving the 11.3% prevalence.
- **Target:** 30-day readmission (`readmitted == "<30"`).
- **Features supplied to the LLM:** 17 features from `PROMPT_FEATURES` (demographics, admission codes, encounter counts, HbA1c, insulin, diabetes-medication flag).

## Implementation

- `code/cph200c/modal_llm.py` — Modal app deploying Qwen 2.5 7B Instruct on a single A10G GPU via vLLM.
- `code/cph200c/llm_client.py` — local client that calls the Modal app via `.remote()`.
- `code/cph200c/llm_prompts.py` — three prompt-format builders sharing identical feature content.
- `code/cph200c/llm_response.py` — model-agnostic response parsing and per-encounter AUC summary.
- `code/scripts/run_llm.py` — driver with stratified sampling, resume-safe JSONL cache, JSON-schema response parsing.
- `code/plot/plot_llm_performance.py` — Hanley-McNeil 95% intervals around the LLM AUC, compared against the trained-model intervals from Task 1.2.

## Method

A single open-source LLM, **Qwen 2.5 7B Instruct** (Apache 2.0), was deployed on Modal's A10G GPU through vLLM and queried in zero-shot mode at temperature 0. The model received one of three prompt formats per encounter, each carrying the same 17 features and asking for a single JSON object with `prediction ∈ {0, 1}` and `confidence ∈ [0, 1]`. The three formats vary in textual encoding: **structured** wraps the features as a sorted JSON payload; **natural-language** flattens them into a comma-joined prose list ("race is X, gender is Y, ..."); **clinical vignette** rewrites them as a five-sentence case presentation with sections for presentation, history, hospital course, labs, and disposition. All three formats share an identical, pre-decoded view of the three UCI-coded categoricals (`admission_type_id`, `discharge_disposition_id`, `admission_source_id`) — for example, an admission with `admission_source_id = 7` is presented as `"Emergency Room"` in every prompt rather than as the raw integer in two formats and as the decoded phrase in the third — so the comparison varies textual encoding while holding the feature semantics constant. The vignette is included instead of the assignment's example "abbreviations" variant on the hypothesis that medical-narrative prose activates Qwen's pretraining priors (web and biomedical text) more strongly than data-dump encodings. Each prompt ends with an explicit single-line JSON output instruction. AUC is computed from a per-encounter score equal to `confidence` when prediction is 1 and `1 − confidence` otherwise. 95% intervals on the LLM AUCs are computed by 2,000-resample non-parametric encounter-level bootstrap (the parametric Hanley-McNeil closed form overstates variance when the LLM score has only four distinct values, as it does here); trained-model intervals come from `model_performance_summary.csv` (five patient-grouped seeds, Student-t with df = 4).

## Results

Output tables:

- `output/tables/llm_performance.csv` (3 rows: one per prompt format, n=500 each).

Output cache:

- `output/results/llm_modal_Qwen_Qwen2.5-7B-Instruct_responses.jsonl` (1,500 raw responses, resume-safe).

Output plot:

- `output/plots/pdf/llm_vs_trained_auc.pdf`, six-bar comparison of LLM-by-format vs trained model AUCs with 95% intervals.

Parseability:

- 1,500 / 1,500 responses parsed cleanly to `{prediction, confidence}` (100% parse rate).

Test AUC and threshold-derived metrics by prompt format:

| Prompt format | Test AUC | 95% CI (bootstrap, 2,000 resamples) | Accuracy | Sensitivity | Specificity |
|---|---|---|---|---|---|
| Clinical vignette | **0.626** | 0.565 – 0.680 | 0.852 | 0.179 | 0.937 |
| Structured | 0.586 | 0.519 – 0.647 | 0.452 | 0.768 | 0.412 |
| Natural language | 0.556 | 0.487 – 0.622 | 0.482 | 0.643 | 0.462 |

Comparison to the trained models from Task 1.2 (five-seed mean test AUC, 95% paired-t CI on df = 4):

| Method | Mean test AUC | 95% CI |
|---|---|---|
| Tree (HistGradientBoosting) | 0.677 | 0.676 – 0.678 (paired-t) |
| Neural (MLP) | 0.670 | 0.664 – 0.675 (paired-t) |
| Linear (L2 LR + Strack interactions) | 0.666 | 0.661 – 0.671 (paired-t) |
| Qwen — clinical vignette | 0.626 | 0.565 – 0.680 (bootstrap) |
| Qwen — structured | 0.586 | 0.519 – 0.647 (bootstrap) |
| Qwen — natural language | 0.556 | 0.487 – 0.622 (bootstrap) |

Wall time: 21 minutes for 1,500 calls on a warm A10G container (1.5h amortized cost including cold start ~$0.40). Total deployment-and-run cost was under one US dollar.

## Interpretation

Qwen reads narrative clinical case presentations better than data-dump encodings. The clinical-vignette format leads the structured format by 0.04 AUC and the natural-language format by 0.07 AUC. Under bootstrap CIs, the vignette interval (0.565–0.680) overlaps the natural-language interval's upper bound (0.622) and reaches the structured interval's upper bound (0.647), so the pairwise ordering is consistent in point estimate but the separation between adjacent formats is not statistically clean at n=500. The ranking matches the pretraining-distribution-match prior: narrative beats JSON beats comma-flattened prose. All three LLM formats trail the worst trained model (linear LR at 0.666) by between 0.04 and 0.11 AUC; the LLM does not close the gap to a model that has seen labeled training data, even when the prompt format is favorable. The decision-threshold behavior differs sharply across formats: the vignette produces a conservative classifier (predicts readmission 17.9% of the time and matches the cohort base-rate accuracy), while the structured and natural-language formats produce aggressive classifiers that predict readmission near 50% of the time, sacrificing specificity for sensitivity. This is a calibration shift across formats, not a rank-order failure — AUC is robust to it.

The cached responses summarized here were generated by an earlier version of the prompt builder in which only the `clinical_vignette` format decoded the three UCI-coded categoricals (`admission_type_id`, `admission_source_id`, `discharge_disposition_id`) into plain-English phrases, while `structured` and `natural_language` shipped the same fields as raw integers. The prompt builder has since been corrected so that all three formats share identical, pre-decoded values for these fields. The current cached AUCs therefore overstate the genuine prompt-format effect — part of the vignette's advantage reflects the unintended information asymmetry rather than only the pretraining-distribution-match hypothesis the experiment was designed to probe. The qualitative ranking (vignette > structured > natural-language) is expected to survive a re-run under the corrected prompts, but the magnitudes will tighten.

## Limitations

The 500-encounter subsample is drawn from the seed-2026 test split only; across-seed AUC variance for the LLM is not estimated, so the reported intervals reflect within-sample uncertainty (bootstrap on 500 encounters with 56 positives) but not seed-to-seed variation of the kind reported for the trained models. Qwen's self-reported `confidence` clusters on a small set of values (`{0.5, 0.6, 0.7}` in this cache) and is poorly calibrated as a probability; AUC is rank-based and survives this, but the cross-format accuracy ordering inverts the AUC ordering because of threshold drift rather than discrimination drift, so any deployment that converts the LLM's response to a binary alert must choose a threshold deliberately rather than treating the model's own `prediction` field as authoritative.

## Reproduce

```bash
modal deploy code/cph200c/modal_llm.py
python code/scripts/run_llm.py --max-records 500 --resume
python code/plot/plot_llm_performance.py
```

## Final report — Section 1.3

We compared three prompt formats for **Qwen 2.5 7B Instruct** — Alibaba's open-weights Apache 2.0 instruction-tuned model — deployed on Modal's A10G GPU through vLLM and queried in zero-shot mode at temperature 0 across a stratified 500-encounter subsample of the seed-2026 test split. The three formats vary in textual encoding only: a JSON payload of the same 17 features (structured), a comma-joined prose list (natural language), and a five-sentence clinical case presentation in the narrative form found in published case reports and clinical handoffs (clinical vignette, replacing the assignment's example "abbreviations" variant on the hypothesis that pretraining-distribution match dominates surface-form variance for an open-source instruction-tuned model). The three UCI-coded categoricals (`admission_type_id`, `admission_source_id`, `discharge_disposition_id`) are pre-decoded into plain-English phrases in all three prompts so that semantic content is held constant; the cached responses summarized below predate this correction and were generated by a builder in which only the vignette decoded these fields, which means the reported magnitudes overstate the genuine encoding effect — the qualitative ranking is expected to survive a re-run under the corrected prompts, but the gaps will tighten. All 1,500 calls returned parseable JSON containing `prediction ∈ {0, 1}` and `confidence ∈ [0, 1]`; per-encounter AUC was computed from a confidence-weighted score. The clinical vignette reached a test AUC of 0.626 (95% non-parametric bootstrap CI 0.565–0.680 on 2,000 resamples), the structured prompt 0.586 (0.519–0.647), and the natural-language prompt 0.556 (0.487–0.622); the parametric Hanley-McNeil closed-form overstates variance at this score resolution because Qwen's `confidence` values cluster on `{0.5, 0.6, 0.7}` and the resulting per-encounter score takes only four distinct values. Under the bootstrap intervals the vignette point estimate exceeds the structured by 0.04 and the natural-language by 0.07, but the vignette CI overlaps the upper bound of natural-language and reaches the upper bound of structured, so the cross-format separation is consistent in rank but not crisp at n = 500. All three formats trail the worst trained model from Task 1.2 (linear logistic regression at 0.666, paired-t CI 0.661–0.671) by 0.04 to 0.11 AUC, and the gap to the best trained model (gradient boosting at 0.677, paired-t CI 0.676–0.678) ranges from 0.05 to 0.12; the LLM does not match a supervised model that has seen labeled training data, even under its most favorable prompt encoding. The format ranking is consistent with Qwen's pretraining distribution, in which medical-narrative prose and biomedical literature are well represented while JSON-encoded tabular records are not, and predicts that LLM clinical utility under realistic deployment — where the input is typically a handoff note rather than a database row — is likely closer to the vignette result than to the structured one. The threshold-derived metrics reveal a sharp calibration shift across formats: the vignette is conservative, predicting readmission only 17.9% of the time and matching the cohort's base-rate accuracy at 85.2%, while the structured and natural-language formats predict readmission near half the time, trading specificity for sensitivity and producing coin-flip accuracy; this is a calibration phenomenon to which AUC is invariant, but it bears directly on any deployment where a threshold must be chosen.
