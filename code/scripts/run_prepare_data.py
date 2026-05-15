from __future__ import annotations

import _bootstrap  # noqa: F401

from cph200c.data import load_id_mapping, load_raw_diabetes_data, make_patient_grouped_splits, prepare_diabetes_data
from cph200c.data import write_prepared_outputs
from cph200c.logging_utils import configure_logger, logged_runtime


def main() -> None:
    logger = configure_logger("prepare_data")
    with logged_runtime(logger, "prepare_data"):
        raw = load_raw_diabetes_data()
        mapping = load_id_mapping()
        prepared = prepare_diabetes_data(raw)
        splits = make_patient_grouped_splits(prepared)
        paths = write_prepared_outputs(prepared, splits)
        logger.info("raw_rows=%s prepared_rows=%s mapping_rows=%s", len(raw), len(prepared), len(mapping))
        logger.info("prepared_data=%s split_assignments=%s metadata=%s", paths.data, paths.splits, paths.metadata)


if __name__ == "__main__":
    main()
