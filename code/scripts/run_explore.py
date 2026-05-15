from __future__ import annotations

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from cph200c.config import AGE_ORDER, TABLES_DIR, TARGET_COLUMN
from cph200c.data import load_prepared_data
from cph200c.logging_utils import configure_logger, logged_runtime


def main() -> None:
    logger = configure_logger("explore")
    with logged_runtime(logger, "explore"):
        data = load_prepared_data()
        outputs = {
            "age": group_rate(data, "age", AGE_ORDER),
            "gender": group_rate(data, "gender"),
            "race": group_rate(data, "race"),
        }
        for name, table in outputs.items():
            path = TABLES_DIR / f"readmission_by_{name}.csv"
            table.to_csv(path, index=False)
            logger.info("wrote=%s rows=%s", path, len(table))


def group_rate(data: pd.DataFrame, column: str, order: list[str] | None = None) -> pd.DataFrame:
    working = data.copy()
    working[column] = working[column].fillna("Missing")
    summary = (
        working.groupby(column, dropna=False)[TARGET_COLUMN]
        .agg(n="size", readmissions="sum", readmission_rate="mean")
        .reset_index()
        .rename(columns={column: "group"})
    )
    summary["standard_error"] = np.sqrt(
        summary["readmission_rate"] * (1 - summary["readmission_rate"]) / summary["n"].clip(lower=1)
    )
    summary["ci_lower"] = (summary["readmission_rate"] - 1.96 * summary["standard_error"]).clip(lower=0)
    summary["ci_upper"] = (summary["readmission_rate"] + 1.96 * summary["standard_error"]).clip(upper=1)
    if order:
        summary["group"] = pd.Categorical(summary["group"], categories=order, ordered=True)
        summary = summary.sort_values("group")
        summary["group"] = summary["group"].astype(str)
    return summary


if __name__ == "__main__":
    main()
