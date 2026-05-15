from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


CODE_DIR = Path(__file__).resolve().parents[1] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from cph200c.config import PATIENT_COLUMN, TARGET_COLUMN  # noqa: E402
from cph200c.data import make_patient_grouped_splits, prepare_diabetes_data  # noqa: E402
from cph200c.llm_response import parse_prediction  # noqa: E402
from cph200c.llm_prompts import build_prompt_variants  # noqa: E402


def test_prepare_data_maps_30_day_target() -> None:
    raw = synthetic_raw_data(n_patients=20)
    prepared = prepare_diabetes_data(raw)
    assert TARGET_COLUMN in prepared.columns
    assert prepared[TARGET_COLUMN].isin([0, 1]).all()
    assert prepared.loc[prepared["readmitted"] == "<30", TARGET_COLUMN].eq(1).all()
    assert prepared.loc[prepared["gender"] == "Unknown/Invalid"].empty


def test_patient_grouped_splits_do_not_overlap() -> None:
    prepared = prepare_diabetes_data(synthetic_raw_data(n_patients=60))
    splits = make_patient_grouped_splits(prepared, seeds=[2026])
    split_sets = {
        split: set(group[PATIENT_COLUMN].astype(str))
        for split, group in splits.groupby("split")
    }
    assert split_sets["train"].isdisjoint(split_sets["validation"])
    assert split_sets["train"].isdisjoint(split_sets["test"])
    assert split_sets["validation"].isdisjoint(split_sets["test"])


def test_llm_prompt_builder_has_three_formats() -> None:
    row = prepare_diabetes_data(synthetic_raw_data(n_patients=2)).iloc[0]
    prompts = build_prompt_variants(row)
    assert set(prompts) == {"structured", "natural_language", "clinical_vignette"}
    assert all("0" in prompt or "1" in prompt for prompt in prompts.values())
    vignette = prompts["clinical_vignette"]
    assert "diabetes" in vignette.lower()
    assert "Emergency" in vignette or "Discharged" in vignette


def test_llm_prediction_parser_handles_json_and_fences() -> None:
    prediction, confidence, status = parse_prediction('{"prediction": 1, "confidence": 0.83}')
    assert (prediction, confidence, status) == (1, 0.83, "json")

    prediction, confidence, status = parse_prediction('```json\n{"prediction": 0, "confidence": 0.74}\n```')
    assert (prediction, confidence, status) == (0, 0.74, "json")


def synthetic_raw_data(n_patients: int) -> pd.DataFrame:
    rows = []
    for patient in range(n_patients):
        rows.append(
            {
                "encounter_id": patient + 1000,
                "patient_nbr": patient,
                "race": "Caucasian" if patient % 2 else "AfricanAmerican",
                "gender": "Female" if patient % 3 else "Male",
                "age": "[40-50)" if patient % 2 else "[70-80)",
                "admission_type_id": 1,
                "discharge_disposition_id": 1,
                "admission_source_id": 7,
                "time_in_hospital": patient % 10 + 1,
                "num_lab_procedures": patient % 20 + 1,
                "num_procedures": patient % 3,
                "num_medications": patient % 8 + 1,
                "number_outpatient": patient % 2,
                "number_emergency": patient % 2,
                "number_inpatient": patient % 3,
                "number_diagnoses": patient % 5 + 1,
                "A1Cresult": "None",
                "insulin": "No",
                "diabetesMed": "Yes",
                "readmitted": "<30" if patient % 4 == 0 else "NO",
            }
        )
    rows.append(rows[-1] | {"patient_nbr": n_patients + 1, "gender": "Unknown/Invalid"})
    return pd.DataFrame(rows)
