# Input Data

Place raw external files here and treat them as read-only after download.

Expected files:

- `diabetic_data.csv`
- `IDS_mapping.csv`
- `assignment.pdf`
- `references/*.pdf`

Download command:

```bash
curl -L "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip" -o input/diabetes_130_us_hospitals.zip
unzip -o input/diabetes_130_us_hospitals.zip -d input/
```

Dataset source: UCI Machine Learning Repository, Diabetes 130-US Hospitals for Years 1999-2008, DOI `10.24432/C5230J`.

## Assignment Dataset Check

`assignment.pdf` describes "10 years (1999-2008) of clinical care at 130 US hospitals and integrated
delivery networks" for patients diagnosed with diabetes, with laboratory tests, medications, stays up to
14 days, and a 30-day readmission target. That description matches the UCI Diabetes 130-US Hospitals
dataset used here. The assignment PDF does not expose a separate dataset URL in extracted text.

The current raw file was downloaded from:

```text
https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip
```

The corresponding publication page also identifies the same dataset as supplementary data:

```text
https://scholarscompass.vcu.edu/cmsc_pubs/1/
```
