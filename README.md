# CPH200C Problem Set 1: Diabetes 30-Day Readmission Risk Stratification

Companion code and report for CPH200C (Computational Precision Health) Problem Set 1, Spring 2026.

The analysis covers four quantitative tasks on the UCI Diabetes 130-US Hospitals cohort (Strack et al., 2014) and a fifth document-review task on FDA AI device guidance:

1. **Task 1.1** — Demographic exploration of 30-day readmission rates by age, gender, and race.
2. **Task 1.2** — Three-class predictive comparison (Strack-style L2 logistic regression with interactions, histogram gradient boosting, two-layer MLP) across five patient-grouped seeds.
3. **Task 1.3** — Zero-shot evaluation of Qwen 2.5 7B Instruct under three prompt formats (structured / natural-language / clinical-vignette) on a stratified 500-encounter subsample, deployed on Modal.
4. **Task 1.4** — Age-based distribution-shift analysis with paired-seed delta AUC, calibration diagnostics, and coefficient-shift decomposition; includes an LLM-vs-linear apples-to-apples comparison on the overlap subset.
5. **Task 2** — Review of the FDA January 2025 AI-enabled device draft guidance (docket FDA-2024-D-4488) and the Wolters Kluwer Health public comment of April 2, 2025.

Per-task working notes (`task1.md` through `task5.md`) carry quantitative results and report-integration paragraphs; the compiled write-up lives at `manuscript/report.pdf`.

## Requirements

- Python 3.11
- Install dependencies: `pip install -r requirements.txt`
- For Task 1.3 (LLM evaluation): a Modal account with A10G GPU access and the `modal` CLI authenticated (`modal token new`).

## Data

The UCI dataset is publicly hosted and not redistributed here. Download:

```bash
curl -L "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip" \
    -o input/diabetes_130_us_hospitals.zip
unzip -o input/diabetes_130_us_hospitals.zip -d input/
```

After unzipping, `input/diabetic_data.csv` and `input/IDS_mapping.csv` should be present.

The two PDFs cited in Task 2 (`input/fda_draft.pdf`, `input/wolter.pdf`) and the reference PDFs under `input/references/` ship with the repository.

## Reproduce

Run sequentially from the project root. Each script writes a timestamped log to `output/logs/`. Every plot is saved as both PDF and SVG.

```bash
# Task 1.1 — exploration
python code/scripts/run_prepare_data.py
python code/scripts/run_explore.py
python code/plot/plot_exploration.py

# Task 1.2 — model development (3 minutes)
python code/scripts/run_train_models.py
python code/plot/plot_model_performance.py

# Task 1.3 — LLM evaluation (~21 minutes; requires Modal)
modal deploy code/cph200c/modal_llm.py
python code/scripts/run_llm.py --max-records 500 --resume
python code/plot/plot_llm_performance.py

# Task 1.4 — distribution shift
python code/scripts/run_distribution_shift.py
python code/plot/plot_distribution_shift.py
```

Compile the report:

```bash
cd manuscript && bash compile.sh
```

Run the test contracts:

```bash
python -m pytest
```

## Repository Structure

```
code/cph200c/      analysis modules (data, features, modeling, distribution_shift, LLM client, response parsing)
code/scripts/      run_* drivers
code/plot/         plot_* scripts and shared figures.mplstyle
input/             UCI dataset (after download), assignment text, cited reference PDFs
output/plots/      publication figures (PDF + SVG)
output/tables/     summary CSVs
manuscript/        LaTeX source, compiled report.pdf, figure/table includes, compile script
tests/             pytest contracts on data preparation, splits, prompt builder, response parser
task[1-5].md       per-task working notes with results and report-integration paragraphs
```

## Methodological notes

- Patient-level splits (`make_patient_grouped_splits`) ensure no patient straddles train / validation / test.
- Five-seed mean AUCs are reported with Student-t confidence intervals on 4 degrees of freedom (small-sample appropriate).
- LLM AUC intervals are computed by 2,000-resample non-parametric bootstrap on per-encounter scores, because Qwen's self-reported confidence clusters on a small discrete set and the parametric Hanley-McNeil form is anti-conservative at that score resolution.
- Strack 2014 feature transforms (`apply_strack_transforms`): three-level age bins, nine-bucket ICD-9 diagnosis groups, "Missing" as an explicit category level for sparse categoricals, and the seven pairwise interactions identified as significant in Strack Table 5.

The `Limitations` sections in `task2.md`, `task3.md`, and `task4.md` document known caveats: asymmetric class-imbalance handling in the Task 1.2 grid, encounter-level bootstrap and post-hoc selection in Task 1.4, single-seed sampling in Task 1.3, and a documented prompt-information asymmetry in the cached Task 1.3 responses that the current code corrects but pre-cached results do not yet reflect.

## License

MIT (see [LICENSE](LICENSE)).
