# Task 1.1 — Data Exploration

## Data

- **Dataset:** UCI Diabetes 130-US Hospitals for Years 1999-2008.
- **Raw file:** `input/diabetic_data.csv`.
- **Prepared file:** `output/results/prepared_data.csv`.
- **Target:** `readmitted == "<30"` mapped to 1.
- **Current run status:** full Task 1.1 exploration completed on 101,763 prepared encounters.

## Implementation

- `code/scripts/run_prepare_data.py`
- `code/scripts/run_explore.py`
- `code/plot/plot_exploration.py`

## Method

Prepare the raw diabetes encounters, remove `Unknown/Invalid` gender rows, convert `?` to missing values, and compute 30-day readmission rates by age, gender, and race. The 95% intervals are Wald-style binomial intervals computed as `p +/- 1.96 * sqrt(p * (1 - p) / n)`, where `p` is the observed group readmission rate and `n` is the group encounter count; intervals are clipped to the 0 to 1 range.

## Results

Output tables:

- `output/tables/readmission_by_age.csv`
- `output/tables/readmission_by_gender.csv`
- `output/tables/readmission_by_race.csv`

Output plot:

- `output/plots/pdf/readmission_by_demographics.pdf`, a single consolidated 30-day readmission plot with plain group labels on the x-axis.

Overall 30-day readmission rate: **11.16%**.

| Grouping | Highest or notable groups |
|---|---|
| Age | `[20-30)` was highest at 14.24%; `[80-90)` was next at 12.08%; `[70-80)` was 11.77%. |
| Gender | Female 11.25%; male 11.06%. Difference is small with overlapping intervals. |
| Race | Caucasian 11.29%; AfricanAmerican 11.22%; Hispanic 10.41%; Asian 10.14%; Other 9.63%; missing race 8.28%. |

## Interpretation

Age is the clearest correlate of 30-day readmission in the exploratory summaries. Very young patients have low readmission rates, the `[20-30)` group is elevated, and older groups from 70 to 90 are also above the overall rate. Gender has minimal separation. Race has modest differences, with Caucasian and AfricanAmerican encounters essentially tied among the large groups; smaller Asian and Other categories should be interpreted cautiously.

## Reproduce

```bash
python code/scripts/run_prepare_data.py
python code/scripts/run_explore.py
python code/plot/plot_exploration.py
```

Outputs:

- `output/tables/readmission_by_*.csv`
- `output/plots/pdf/readmission_by_demographics.pdf`
- `output/plots/svg/readmission_by_demographics.svg`

## Final report — Section 1.1

Across 101,763 inpatient encounters in the UCI Diabetes 130-US Hospitals cohort, the overall 30-day readmission rate is 11.16%. Age is the strongest demographic correlate: the rate rises from 1.86% in `[0-10)` and 5.79% in `[10-20)` to a local peak of 14.24% in `[20-30)`, drops to 9.67% in `[50-60)`, then climbs back to 12.08% in `[80-90)`, with the four oldest decades (`[60-70)` to `[90-100)`) all at or above the cohort mean. Gender separates by 0.18 percentage points (female 11.25%, male 11.06%) with overlapping 95% intervals. Race differences are modest among the two large groups (Caucasian 11.29%, AfricanAmerican 11.22%) and trend lower for Asian 10.14%, Hispanic 10.41%, Other 9.63%, and encounters with missing race 8.28%; the smaller groups carry wide intervals and should not be over-interpreted. The clearest signal for downstream risk stratification is therefore age, with the elevated rate in the `[20-30)` band and the consistent elevation across the oldest four decades both warranting representation in the modeling feature set.
