from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from cph200c.config import (
    INPUT_DIR,
    NON_FEATURE_COLUMNS,
    NUMERIC_COLUMNS,
    PATIENT_COLUMN,
    RAW_DATA_FILE,
    RAW_MAPPING_FILE,
    RAW_ZIP_FILE,
    READMISSION_COLUMN,
    RESULTS_DIR,
    SPLIT_SEEDS,
    TABLES_DIR,
    TARGET_COLUMN,
    ensure_output_dirs,
)


@dataclass(frozen=True)
class PreparedPaths:
    data: Path
    splits: Path
    metadata: Path


def prepared_paths() -> PreparedPaths:
    return PreparedPaths(
        data=RESULTS_DIR / "prepared_data.csv",
        splits=RESULTS_DIR / "split_assignments.csv",
        metadata=RESULTS_DIR / "prepared_metadata.json",
    )


def _read_csv_from_input(filename: str) -> pd.DataFrame:
    file_path = INPUT_DIR / filename
    if file_path.exists():
        return pd.read_csv(file_path)

    zip_path = INPUT_DIR / RAW_ZIP_FILE
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as archive:
            matches = [name for name in archive.namelist() if name.endswith(filename)]
            if not matches:
                raise FileNotFoundError(f"{filename} not found inside {zip_path}")
            with archive.open(matches[0]) as handle:
                return pd.read_csv(handle)

    raise FileNotFoundError(
        f"Missing {filename}. Download raw UCI files into {INPUT_DIR}; see input/README.md."
    )


def load_raw_diabetes_data() -> pd.DataFrame:
    data = _read_csv_from_input(RAW_DATA_FILE)
    data = data.replace("?", pd.NA)
    if READMISSION_COLUMN not in data.columns:
        raise ValueError(f"Missing required target column: {READMISSION_COLUMN}")
    return data


def load_id_mapping() -> pd.DataFrame:
    return _read_csv_from_input(RAW_MAPPING_FILE)


def prepare_diabetes_data(raw: pd.DataFrame) -> pd.DataFrame:
    data = raw.copy()
    data[TARGET_COLUMN] = (data[READMISSION_COLUMN] == "<30").astype(int)
    data = data[data["gender"] != "Unknown/Invalid"].copy()
    for column in NUMERIC_COLUMNS:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    for column in data.columns:
        if column not in NUMERIC_COLUMNS and column not in NON_FEATURE_COLUMNS:
            data[column] = data[column].astype("string")
    return data.reset_index(drop=True)


def make_patient_grouped_splits(
    data: pd.DataFrame,
    seeds: list[int] | None = None,
    test_size: float = 0.2,
    validation_size: float = 0.2,
) -> pd.DataFrame:
    if seeds is None:
        seeds = SPLIT_SEEDS

    patient_targets = (
        data.groupby(PATIENT_COLUMN, as_index=False)[TARGET_COLUMN]
        .max()
        .rename(columns={TARGET_COLUMN: "patient_has_readmission_30d"})
    )
    assignments = []
    for seed in seeds:
        patient_ids = patient_targets[PATIENT_COLUMN]
        strata = patient_targets["patient_has_readmission_30d"]
        train_valid, test = train_test_split(
            patient_ids,
            test_size=test_size,
            random_state=seed,
            stratify=strata,
        )
        train_valid_targets = patient_targets.set_index(PATIENT_COLUMN).loc[train_valid, "patient_has_readmission_30d"]
        relative_validation = validation_size / (1 - test_size)
        train, validation = train_test_split(
            train_valid,
            test_size=relative_validation,
            random_state=seed + 1000,
            stratify=train_valid_targets,
        )
        assignments.append(_assignment_frame(train, seed, "train"))
        assignments.append(_assignment_frame(validation, seed, "validation"))
        assignments.append(_assignment_frame(test, seed, "test"))

    return pd.concat(assignments, ignore_index=True)


def _assignment_frame(patient_ids: pd.Series, seed: int, split: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            PATIENT_COLUMN: patient_ids.astype(str).to_numpy(),
            "split_seed": seed,
            "split": split,
        }
    )


def write_prepared_outputs(data: pd.DataFrame, splits: pd.DataFrame) -> PreparedPaths:
    ensure_output_dirs()
    paths = prepared_paths()
    data.to_csv(paths.data, index=False)
    splits.to_csv(paths.splits, index=False)

    metadata = {
        "n_rows": int(len(data)),
        "n_patients": int(data[PATIENT_COLUMN].nunique()),
        "target_rate": float(data[TARGET_COLUMN].mean()),
        "split_seeds": sorted(int(seed) for seed in splits["split_seed"].unique()),
    }
    paths.metadata.write_text(json.dumps(metadata, indent=2) + "\n")

    summary = pd.DataFrame([metadata])
    summary.to_csv(TABLES_DIR / "dataset_summary.csv", index=False)
    data_for_summary = data[[PATIENT_COLUMN, TARGET_COLUMN]].copy()
    data_for_summary[PATIENT_COLUMN] = data_for_summary[PATIENT_COLUMN].astype(str)
    split_summary = (
        splits.merge(data_for_summary, on=PATIENT_COLUMN, how="left")
        .groupby(["split_seed", "split"], as_index=False)
        .agg(
            n_rows=(TARGET_COLUMN, "size"),
            n_patients=(PATIENT_COLUMN, "nunique"),
            target_rate=(TARGET_COLUMN, "mean"),
        )
    )
    split_summary.to_csv(TABLES_DIR / "split_summary.csv", index=False)
    return paths


def load_prepared_data() -> pd.DataFrame:
    paths = prepared_paths()
    if not paths.data.exists():
        raise FileNotFoundError("Prepared data missing. Run code/scripts/run_prepare_data.py first.")
    return pd.read_csv(paths.data, low_memory=False)


def load_split_assignments() -> pd.DataFrame:
    paths = prepared_paths()
    if not paths.splits.exists():
        raise FileNotFoundError("Split assignments missing. Run code/scripts/run_prepare_data.py first.")
    splits = pd.read_csv(paths.splits)
    splits[PATIENT_COLUMN] = splits[PATIENT_COLUMN].astype(str)
    return splits


def attach_split(data: pd.DataFrame, splits: pd.DataFrame, seed: int) -> pd.DataFrame:
    split_map = splits[splits["split_seed"] == seed][[PATIENT_COLUMN, "split"]].copy()
    working = data.copy()
    working[PATIENT_COLUMN] = working[PATIENT_COLUMN].astype(str)
    merged = working.merge(split_map, on=PATIENT_COLUMN, how="inner")
    if merged.empty:
        raise ValueError(f"No rows found for split seed {seed}")
    return merged


def feature_columns(data: pd.DataFrame) -> list[str]:
    return [column for column in data.columns if column not in NON_FEATURE_COLUMNS and column != "split"]
