from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from cph200c.config import NUMERIC_COLUMNS, TARGET_COLUMN
from cph200c.data import feature_columns

STRACK_DROP_COLUMNS = ["weight", "payer_code"]

STRACK_MISSING_CATEGORICALS = [
    "medical_specialty",
    "race",
    "diag_1_group",
    "diag_2_group",
    "diag_3_group",
]

STRACK_INTERACTIONS: list[tuple[str, str]] = [
    ("A1Cresult", "diag_1_group"),
    ("discharge_disposition_id", "race"),
    ("age_band", "medical_specialty"),
    ("discharge_disposition_id", "medical_specialty"),
    ("time_in_hospital", "medical_specialty"),
    ("time_in_hospital", "diag_1_group"),
    ("discharge_disposition_id", "time_in_hospital"),
]

_AGE_BINS = {
    "[0-10)": "[0,30)",
    "[10-20)": "[0,30)",
    "[20-30)": "[0,30)",
    "[30-40)": "[30,60)",
    "[40-50)": "[30,60)",
    "[50-60)": "[30,60)",
    "[60-70)": "[60,100)",
    "[70-80)": "[60,100)",
    "[80-90)": "[60,100)",
    "[90-100)": "[60,100)",
}


def group_icd9(code: object) -> str:
    if code is None or (isinstance(code, float) and pd.isna(code)) or code == "" or code == "?":
        return "Missing"
    text = str(code).strip()
    if not text or text.lower() == "nan":
        return "Missing"
    if text.startswith("V") or text.startswith("E"):
        return "other"
    try:
        number = float(text)
    except ValueError:
        return "other"
    integer = int(number)
    if integer == 250 or (250 <= number < 251):
        return "diabetes"
    if 390 <= integer <= 459 or integer == 785:
        return "circulatory"
    if 460 <= integer <= 519 or integer == 786:
        return "respiratory"
    if 520 <= integer <= 579 or integer == 787:
        return "digestive"
    if 800 <= integer <= 999:
        return "injury"
    if 710 <= integer <= 739:
        return "musculoskeletal"
    if 580 <= integer <= 629 or integer == 788:
        return "genitourinary"
    if 140 <= integer <= 239:
        return "neoplasms"
    return "other"


def bin_age(value: object) -> str:
    if not isinstance(value, str):
        return "Missing"
    return _AGE_BINS.get(value, "Missing")


def apply_strack_transforms(data: pd.DataFrame) -> pd.DataFrame:
    working = data.copy()
    for column in STRACK_DROP_COLUMNS:
        if column in working.columns:
            working = working.drop(columns=[column])

    working["age_band"] = working["age"].map(bin_age) if "age" in working.columns else "Missing"
    for source, target in [("diag_1", "diag_1_group"), ("diag_2", "diag_2_group"), ("diag_3", "diag_3_group")]:
        working[target] = working[source].map(group_icd9) if source in working.columns else "Missing"

    for column in STRACK_MISSING_CATEGORICALS:
        if column in working.columns:
            working[column] = working[column].astype("object").where(working[column].notna(), "Missing")
            working[column] = working[column].replace({"nan": "Missing", "": "Missing"})

    for index, (left, right) in enumerate(STRACK_INTERACTIONS):
        column_name = f"interaction_{index}_{left}_x_{right}"
        if left in working.columns and right in working.columns:
            left_values = working[left].astype("string").fillna("Missing")
            right_values = working[right].astype("string").fillna("Missing")
            working[column_name] = left_values.str.cat(right_values, sep="|")
        else:
            working[column_name] = "Missing"

    return working


def linear_feature_columns(data: pd.DataFrame) -> tuple[list[str], list[str]]:
    excluded = {"age", "diag_1", "diag_2", "diag_3", "split"} | set(STRACK_DROP_COLUMNS)
    base = [column for column in feature_columns(data) if column not in excluded]
    numeric = [column for column in NUMERIC_COLUMNS if column in base]
    categorical = [column for column in base if column not in numeric]
    return numeric, categorical


def tree_feature_columns(data: pd.DataFrame) -> tuple[list[str], list[str]]:
    excluded = {"age", "diag_1", "diag_2", "diag_3", "split"} | set(STRACK_DROP_COLUMNS)
    excluded |= {name for name in data.columns if name.startswith("interaction_")}
    base = [column for column in feature_columns(data) if column not in excluded]
    numeric = [column for column in NUMERIC_COLUMNS if column in base]
    categorical = [column for column in base if column not in numeric]
    return numeric, categorical


def make_linear_preprocessor(data: pd.DataFrame) -> ColumnTransformer:
    numeric, categorical = linear_feature_columns(data)
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=True)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, numeric),
            ("categorical", categorical_pipe, categorical),
        ],
        remainder="drop",
    )


def make_tree_preprocessor(data: pd.DataFrame) -> tuple[ColumnTransformer, list[int]]:
    numeric, categorical = tree_feature_columns(data)
    numeric_pipe = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            (
                "ordinal",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                ),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, numeric),
            ("categorical", categorical_pipe, categorical),
        ],
        remainder="drop",
    )
    categorical_indices = list(range(len(numeric), len(numeric) + len(categorical)))
    return preprocessor, categorical_indices
