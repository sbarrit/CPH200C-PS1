from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
import pandas as pd

from cph200c.config import RESULTS_DIR, SPLIT_SEEDS, TABLES_DIR
from cph200c.data import attach_split, load_prepared_data, load_split_assignments
from cph200c.features import apply_strack_transforms
from cph200c.logging_utils import configure_logger, logged_runtime
from cph200c.modeling import fit_select_evaluate, save_model_artifacts, summarize_model_performance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="*", default=SPLIT_SEEDS)
    args = parser.parse_args()

    logger = configure_logger("train_models")
    with logged_runtime(logger, "train_models"):
        data = apply_strack_transforms(load_prepared_data())
        splits = load_split_assignments()
        all_results = []
        models_by_seed: dict[int, dict] = {}

        for seed in args.seeds:
            split_data = attach_split(data, splits, seed)
            logger.info("seed=%s rows=%s", seed, len(split_data))
            seed_results, selected_models = fit_select_evaluate(split_data, seed=seed)
            for row in seed_results:
                logger.info(
                    "seed=%s class=%s validation_auc=%.4f test_auc=%.4f",
                    seed,
                    row["model_class"],
                    row["validation_auc"],
                    row["test_auc"],
                )
            all_results.extend(seed_results)
            models_by_seed[seed] = selected_models

        results = pd.DataFrame(all_results)
        summary = summarize_model_performance(results)
        results_path = TABLES_DIR / "model_performance.csv"
        summary_path = TABLES_DIR / "model_performance_summary.csv"
        results.to_csv(results_path, index=False)
        summary.to_csv(summary_path, index=False)
        save_model_artifacts(results, summary, models_by_seed)
        logger.info("wrote=%s rows=%s", results_path, len(results))
        logger.info("wrote=%s rows=%s", summary_path, len(summary))
        logger.info("artifacts_dir=%s", RESULTS_DIR)


if __name__ == "__main__":
    main()
