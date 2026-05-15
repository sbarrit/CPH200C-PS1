from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import pandas as pd

from cph200c.config import ENCOUNTER_COLUMN, PATIENT_COLUMN, READMISSION_COLUMN, TARGET_COLUMN
from cph200c.data import load_id_mapping


PROMPT_FEATURES = [
    "race",
    "gender",
    "age",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
    "A1Cresult",
    "insulin",
    "diabetesMed",
]


@lru_cache(maxsize=1)
def load_id_code_lookups() -> dict[str, dict[int, str]]:
    raw = load_id_mapping()
    lookups: dict[str, dict[int, str]] = {}
    current_table: str | None = str(raw.columns[0]).strip() if str(raw.columns[0]).endswith("_id") else None
    if current_table:
        lookups.setdefault(current_table, {})
    for _, row in raw.iterrows():
        first = row.iloc[0]
        second = row.iloc[1] if len(row) > 1 else None
        if pd.isna(first) or str(first).strip() == "":
            current_table = None
            continue
        first_text = str(first).strip()
        if first_text.endswith("_id"):
            current_table = first_text
            lookups.setdefault(current_table, {})
            continue
        if current_table is None or pd.isna(second):
            continue
        try:
            code = int(first_text)
        except ValueError:
            continue
        lookups[current_table][code] = str(second).strip()
    return lookups


def prompt_records(
    data: pd.DataFrame,
    model_name: str = "pending_model",
    response_mode: str = "binary",
) -> list[dict[str, Any]]:
    code_lookups = load_id_code_lookups()
    records = []
    for _, row in data.iterrows():
        for prompt_format, prompt_text in build_prompt_variants(
            row, response_mode=response_mode, code_lookups=code_lookups
        ).items():
            records.append(
                {
                    "encounter_id": row.get(ENCOUNTER_COLUMN),
                    "patient_nbr": row.get(PATIENT_COLUMN),
                    "prompt_format": prompt_format,
                    "model_name": model_name,
                    "prompt_text": prompt_text,
                    "target": int(row[TARGET_COLUMN]),
                    "raw_readmitted": row.get(READMISSION_COLUMN),
                    "prediction": None,
                    "status": "pending",
                }
            )
    return records


def build_prompt_variants(
    row: pd.Series,
    response_mode: str = "binary",
    code_lookups: dict[str, dict[int, str]] | None = None,
) -> dict[str, str]:
    values = {feature: _clean_value(row.get(feature)) for feature in PROMPT_FEATURES if feature in row.index}
    lookups = code_lookups if code_lookups is not None else load_id_code_lookups()
    decoded = _decoded_values(values, lookups)
    return {
        "structured": _structured_prompt(decoded, response_mode),
        "natural_language": _natural_language_prompt(decoded, response_mode),
        "clinical_vignette": _clinical_vignette_prompt(decoded, response_mode),
    }


def _decoded_values(
    values: dict[str, Any],
    code_lookups: dict[str, dict[int, str]],
) -> dict[str, Any]:
    coded_id_fields = ("admission_type_id", "admission_source_id", "discharge_disposition_id")
    decoded = dict(values)
    for field in coded_id_fields:
        if field in decoded:
            decoded[field] = _phrase_for_code(decoded.get(field), code_lookups.get(field))
    return decoded


def _structured_prompt(values: dict[str, Any], response_mode: str) -> str:
    payload = json.dumps(values, sort_keys=True)
    return (
        "Task: predict whether this diabetes inpatient encounter results in readmission within 30 days.\n"
        f"Patient features: {payload}\n"
        f"{_output_instruction(response_mode)}"
    )


def _natural_language_prompt(values: dict[str, Any], response_mode: str) -> str:
    return (
        "Task: predict whether this diabetes inpatient encounter results in readmission within 30 days.\n"
        f"Patient encounter characteristics: {_phrase(values)}.\n"
        f"{_output_instruction(response_mode)}"
    )


def _clinical_vignette_prompt(
    values: dict[str, Any],
    response_mode: str,
) -> str:
    age = values.get("age", "missing")
    gender = _person_noun(values.get("gender"))
    race = values.get("race", "missing")
    admission_type = values.get("admission_type_id", "unspecified")
    admission_source = values.get("admission_source_id", "unspecified")
    discharge = values.get("discharge_disposition_id", "unspecified")
    time_in_hospital = values.get("time_in_hospital", "missing")
    num_lab = values.get("num_lab_procedures", "missing")
    num_proc = values.get("num_procedures", "missing")
    num_meds = values.get("num_medications", "missing")
    num_dx = values.get("number_diagnoses", "missing")
    outpt = values.get("number_outpatient", "missing")
    ed = values.get("number_emergency", "missing")
    inpt = values.get("number_inpatient", "missing")
    a1c = _a1c_phrase(values.get("A1Cresult"))
    insulin = values.get("insulin", "missing")
    diabetes_med = values.get("diabetesMed", "missing")

    presentation = (
        f"A {age} {race} {gender} with diabetes was admitted via {admission_source} "
        f"under an admission type of {admission_type}."
    )
    history = (
        f"In the preceding year the patient had {inpt} prior inpatient admissions, "
        f"{ed} emergency department visits, and {outpt} outpatient visits."
    )
    course = (
        f"During a {time_in_hospital}-day stay, {num_lab} laboratory tests and {num_proc} procedures were performed, "
        f"{num_meds} medications were administered, and {num_dx} diagnoses were coded."
    )
    labs = (
        f"HbA1c was {a1c}. Insulin status during the encounter was {insulin}; "
        f"any diabetes medication administered: {diabetes_med}."
    )
    disposition = f"The patient was {discharge}."

    body = " ".join([presentation, history, course, labs, disposition])
    return (
        "Task: predict whether this diabetes inpatient encounter results in readmission within 30 days.\n"
        f"{body}\n"
        f"{_output_instruction(response_mode)}"
    )


def _output_instruction(response_mode: str) -> str:
    if response_mode == "binary":
        return "Answer with only 0 for no or 1 for yes."
    if response_mode == "json":
        return (
            "Respond with exactly one JSON object on a single line and nothing else. "
            "Do not include reasoning, explanation, prose, or markdown. "
            'Schema: {"prediction": 0 or 1, "confidence": 0..1}. '
            "Use prediction=1 if readmitted within 30 days, prediction=0 otherwise. "
            "Confidence is your estimated probability that prediction is correct."
        )
    raise ValueError(f"Unsupported response mode: {response_mode}")


def _phrase(values: dict[str, Any]) -> str:
    return ", ".join(f"{key.replace('_', ' ')} is {value}" for key, value in values.items())


def _clean_value(value: Any) -> Any:
    if pd.isna(value):
        return "missing"
    if hasattr(value, "item") and not isinstance(value, str):
        return value.item()
    return value


def _person_noun(gender: Any) -> str:
    if isinstance(gender, str):
        lowered = gender.lower()
        if lowered.startswith("f"):
            return "woman"
        if lowered.startswith("m"):
            return "man"
    return "patient"


def _phrase_for_code(value: Any, table: dict[int, str] | None) -> str:
    if table is None or value in (None, "missing"):
        return "unspecified"
    try:
        code = int(value)
    except (TypeError, ValueError):
        return "unspecified"
    phrase = table.get(code)
    if phrase is None or phrase.lower() in {"null", "not mapped", "not available", "unknown/invalid"}:
        return "unspecified"
    return phrase


def _a1c_phrase(value: Any) -> str:
    if value in (None, "None", "missing"):
        return "not measured"
    return f"{value}"
