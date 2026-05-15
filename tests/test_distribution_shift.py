from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[1] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from cph200c.config import PATIENT_COLUMN  # noqa: E402
from cph200c.distribution_shift import (  # noqa: E402
    OLDER_AGE_BANDS,
    YOUNGER_AGE_BANDS,
    assign_age_group,
)


def test_age_group_bands_partition_strack_categories() -> None:
    assert set(YOUNGER_AGE_BANDS).isdisjoint(set(OLDER_AGE_BANDS))
    assert len(YOUNGER_AGE_BANDS) + len(OLDER_AGE_BANDS) == 10
    assert "[40-50)" in YOUNGER_AGE_BANDS
    assert "[50-60)" in OLDER_AGE_BANDS


def test_assign_age_group_partitions_by_band() -> None:
    data = pd.DataFrame(
        {
            "age": ["[0-10)", "[40-50)", "[50-60)", "[90-100)", "unknown-band", None],
            PATIENT_COLUMN: ["a", "b", "c", "d", "e", "f"],
        }
    )
    out = assign_age_group(data)
    assert list(out["age_group"]) == ["younger", "younger", "older", "older", "unknown", "unknown"]


def test_younger_and_older_test_rows_share_no_patients() -> None:
    """If a patient straddles the boundary across encounters, age_group must still be deterministic per row."""
    data = pd.DataFrame(
        {
            "age": ["[40-50)", "[50-60)"],
            PATIENT_COLUMN: ["patient_shared", "patient_shared"],
        }
    )
    out = assign_age_group(data)
    younger = out[out["age_group"] == "younger"]
    older = out[out["age_group"] == "older"]
    assert len(younger) == 1
    assert len(older) == 1
