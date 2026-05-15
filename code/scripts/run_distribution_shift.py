from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from cph200c.config import RESULTS_DIR, SPLIT_SEEDS, TABLES_DIR
from cph200c.data import attach_split, load_prepared_data, load_split_assignments
from cph200c.distribution_shift import (
    assign_age_group,
    calibration_curve_points,
    coefficient_comparison,
    evaluate_population,
    feature_shift_table,
    fit_older_linear,
    fit_younger_linear,
    linear_on_llm_overlap,
    llm_age_stratified_summary,
    summarize_paired_delta,
    summarize_population_performance,
)
from cph200c.features import apply_strack_transforms
from cph200c.logging_utils import configure_logger, logged_runtime


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="*", type=int, default=SPLIT_SEEDS)
    args = parser.parse_args()

    logger = configure_logger("distribution_shift")
    with logged_runtime(logger, "distribution_shift"):
        data = assign_age_group(apply_strack_transforms(load_prepared_data()))
        splits = load_split_assignments()

        per_seed_metrics: list[dict[str, object]] = []
        per_seed_calibration: list[pd.DataFrame] = []
        per_seed_summaries: list[dict[str, object]] = []
        coefficient_frames: list[pd.DataFrame] = []
        fitted_younger_by_seed: dict[int, dict[str, object]] = {}
        split_data_by_seed: dict[int, pd.DataFrame] = {}

        for seed in args.seeds:
            split_data = attach_split(data, splits, seed)
            split_data_by_seed[seed] = split_data
            fitted_younger = fit_younger_linear(split_data, seed)
            fitted_younger_by_seed[seed] = fitted_younger
            for population in ("younger", "older"):
                metric_row = evaluate_population(fitted_younger, split_data, population)
                per_seed_metrics.append(metric_row)
                calibration = calibration_curve_points(fitted_younger, split_data, population)
                if not calibration.empty:
                    calibration["split_seed"] = seed
                    per_seed_calibration.append(calibration)

            fitted_older = fit_older_linear(split_data, seed, fitted_younger["params"])
            seed_coefficients = coefficient_comparison(
                fitted_younger["pipeline"],
                fitted_older["pipeline"],
                fitted_younger["features"],
                fitted_older["features"],
            )
            seed_coefficients["split_seed"] = seed
            coefficient_frames.append(seed_coefficients)

            per_seed_summaries.append(
                {
                    "split_seed": seed,
                    "selected_params": json.dumps(_jsonable(fitted_younger["params"]), sort_keys=True),
                    "validation_auc_younger": fitted_younger["validation_auc"],
                    "n_train_younger": fitted_younger["n_train_younger"],
                    "n_validation_younger": fitted_younger["n_validation_younger"],
                    "n_train_older": fitted_older["n_train_older"],
                }
            )
            logger.info(
                "seed=%s params=%s validation_auc_younger=%.4f", seed, fitted_younger["params"], fitted_younger["validation_auc"]
            )

        metrics_table = pd.DataFrame(per_seed_metrics)
        metrics_table.to_csv(TABLES_DIR / "distribution_shift_metrics.csv", index=False)

        summary_table = summarize_population_performance(metrics_table)
        summary_table.to_csv(TABLES_DIR / "distribution_shift_summary.csv", index=False)

        paired_delta = summarize_paired_delta(metrics_table)
        if not paired_delta.empty:
            paired_delta.to_csv(TABLES_DIR / "distribution_shift_paired_delta.csv", index=False)

        seeds_table = pd.DataFrame(per_seed_summaries)
        seeds_table.to_csv(TABLES_DIR / "distribution_shift_fit_summary.csv", index=False)

        if per_seed_calibration:
            calibration_table = pd.concat(per_seed_calibration, ignore_index=True)
            calibration_table.to_csv(TABLES_DIR / "distribution_shift_calibration.csv", index=False)

        younger_pool = data[data["age_group"] == "younger"]
        older_pool = data[data["age_group"] == "older"]
        feature_shift = feature_shift_table(younger_pool, older_pool)
        feature_shift.to_csv(TABLES_DIR / "distribution_shift_feature_shift.csv", index=False)

        coefficients_combined = (
            pd.concat(coefficient_frames, ignore_index=True)
            .groupby("feature", as_index=False)
            .agg(
                younger_coefficient_mean=("younger_coefficient", "mean"),
                older_coefficient_mean=("older_coefficient", "mean"),
                absolute_difference_mean=("absolute_difference", "mean"),
                sign_flip_rate=("sign_flip", "mean"),
                n_seeds=("split_seed", "nunique"),
            )
            .sort_values("absolute_difference_mean", ascending=False)
        )
        coefficients_combined.to_csv(TABLES_DIR / "distribution_shift_coefficients.csv", index=False)

        llm_responses = load_llm_responses()
        anchor_seed = args.seeds[0]
        if not llm_responses.empty:
            test_with_age = split_data_by_seed[anchor_seed]
            test_with_age = test_with_age[test_with_age["split"] == "test"]
            llm_summary = llm_age_stratified_summary(llm_responses, test_with_age)
            llm_summary.to_csv(TABLES_DIR / "distribution_shift_llm_by_age.csv", index=False)
            logger.info("wrote LLM age-stratified summary with %s rows", len(llm_summary))

            llm_encounter_ids = set(llm_responses["encounter_id"].astype(str).unique())
            linear_overlap = linear_on_llm_overlap(
                fitted_younger_by_seed[anchor_seed],
                split_data_by_seed[anchor_seed],
                llm_encounter_ids,
            )
            if not linear_overlap.empty:
                linear_overlap["scorer"] = "linear_under50"
                linear_overlap["anchor_seed"] = anchor_seed
                linear_overlap.to_csv(TABLES_DIR / "distribution_shift_linear_on_llm_overlap.csv", index=False)
                logger.info("wrote linear-on-LLM-overlap AUCs for seed %s", anchor_seed)
        else:
            logger.info("LLM age-stratified summary skipped — cached responses not found")

        logger.info(
            "younger_rows=%s older_rows=%s seeds=%s",
            int((data["age_group"] == "younger").sum()),
            int((data["age_group"] == "older").sum()),
            args.seeds,
        )


def load_llm_responses() -> pd.DataFrame:
    cache_files = sorted(Path(RESULTS_DIR).glob("llm_*_responses.jsonl"))
    if not cache_files:
        return pd.DataFrame()
    rows = []
    for path in cache_files:
        with path.open() as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                rows.append(json.loads(stripped))
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def _jsonable(params: dict[str, object]) -> dict[str, object]:
    cleaned: dict[str, object] = {}
    for key, value in params.items():
        if isinstance(value, tuple):
            cleaned[key] = list(value)
        else:
            cleaned[key] = value
    return cleaned


if __name__ == "__main__":
    main()
