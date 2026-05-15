from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = PROJECT_ROOT / "input"
OUTPUT_DIR = PROJECT_ROOT / "output"
RESULTS_DIR = OUTPUT_DIR / "results"
TABLES_DIR = OUTPUT_DIR / "tables"
LOGS_DIR = OUTPUT_DIR / "logs"
PLOTS_SVG_DIR = OUTPUT_DIR / "plots" / "svg"
PLOTS_PDF_DIR = OUTPUT_DIR / "plots" / "pdf"
PLOT_STYLE_PATH = PROJECT_ROOT / "code" / "plot" / "figures.mplstyle"

RAW_DATA_FILE = "diabetic_data.csv"
RAW_MAPPING_FILE = "IDS_mapping.csv"
RAW_ZIP_FILE = "diabetes_130_us_hospitals.zip"

TARGET_COLUMN = "target_readmitted_30d"
READMISSION_COLUMN = "readmitted"
PATIENT_COLUMN = "patient_nbr"
ENCOUNTER_COLUMN = "encounter_id"

SPLIT_SEEDS = [2026, 2027, 2028, 2029, 2030]
DEFAULT_LLM_RECORDS = 500
DEFAULT_LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct"

NUMERIC_COLUMNS = [
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]

NON_FEATURE_COLUMNS = [
    ENCOUNTER_COLUMN,
    PATIENT_COLUMN,
    READMISSION_COLUMN,
    TARGET_COLUMN,
]

AGE_ORDER = [
    "[0-10)",
    "[10-20)",
    "[20-30)",
    "[30-40)",
    "[40-50)",
    "[50-60)",
    "[60-70)",
    "[70-80)",
    "[80-90)",
    "[90-100)",
]


def ensure_output_dirs() -> None:
    for path in [RESULTS_DIR, TABLES_DIR, LOGS_DIR, PLOTS_SVG_DIR, PLOTS_PDF_DIR]:
        path.mkdir(parents=True, exist_ok=True)
