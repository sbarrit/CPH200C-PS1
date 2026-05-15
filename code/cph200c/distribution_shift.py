from __future__ import annotations

import json
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.metrics import brier_score_loss, roc_auc_score

from cph200c.config import PATIENT_COLUMN, TARGET_COLUMN
from cph200c.features import linear_feature_columns, make_linear_preprocessor
from cph200c.modeling import candidate_grid, make_linear_pipeline, predict_probabilities

YOUNGER_AGE_BANDS = ["[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)"]
OLDER_AGE_BANDS = ["[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"]

# Fixed seed used for the AUC bootstrap CIs in linear_on_llm_overlap and
# llm_age_stratified_summary. The training-time five-seed protocol is separate
# from this; this seed only governs the bootstrap resampling rng on a fixed
# evaluation subset, so a single value keeps the reported CIs reproducible.
BOOTSTRAP_SEED = 2026


def assign_age_group(data: pd.DataFrame) -> pd.DataFrame:
    working = data.copy()
    working["age_group"] = working["age"].map(_age_group)
    return working


def _age_group(value: object) -> str:
    if value in YOUNGER_AGE_BANDS:
        return "younger"
    if value in OLDER_AGE_BANDS:
        return "older"
    return "unknown"


def fit_younger_linear(
    split_data: pd.DataFrame,
    seed: int,
) -> dict[str, Any]:
    """Fit the 1.2 linear class on younger-only train; select on younger-only validation."""
    train_younger = split_data[(split_data["split"] == "train") & (split_data["age_group"] == "younger")]
    validation_younger = split_data[
        (split_data["split"] == "validation") & (split_data["age_group"] == "younger")
    ]
    if len(train_younger) == 0 or len(validation_younger) == 0:
        raise ValueError(f"Seed {seed} has empty younger train or validation")

    numeric, categorical = linear_feature_columns(train_younger)
    features = numeric + categorical

    best: dict[str, Any] | None = None
    for params in candidate_grid()["linear"]:
        pipeline = make_linear_pipeline(train_younger, seed)
        pipeline.set_params(**params)
        pipeline.fit(train_younger[features], train_younger[TARGET_COLUMN])
        validation_auc = _auc(pipeline, validation_younger[features], validation_younger[TARGET_COLUMN])
        if best is None or validation_auc > best["validation_auc"]:
            best = {"pipeline": pipeline, "params": params, "validation_auc": validation_auc}
    if best is None:
        raise ValueError(f"No candidates evaluated for seed {seed}")

    return {
        "seed": seed,
        "pipeline": best["pipeline"],
        "params": best["params"],
        "validation_auc": best["validation_auc"],
        "features": features,
        "n_train_younger": int(len(train_younger)),
        "n_validation_younger": int(len(validation_younger)),
    }


def fit_older_linear(
    split_data: pd.DataFrame,
    seed: int,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Refit the same architecture on older-only training to enable coefficient comparison."""
    train_older = split_data[(split_data["split"] == "train") & (split_data["age_group"] == "older")]
    if len(train_older) == 0:
        raise ValueError(f"Seed {seed} has empty older train")
    numeric, categorical = linear_feature_columns(train_older)
    features = numeric + categorical
    pipeline = make_linear_pipeline(train_older, seed)
    pipeline.set_params(**params)
    pipeline.fit(train_older[features], train_older[TARGET_COLUMN])
    return {
        "seed": seed,
        "pipeline": pipeline,
        "features": features,
        "n_train_older": int(len(train_older)),
    }


def evaluate_population(
    fitted: dict[str, Any],
    split_data: pd.DataFrame,
    population: str,
) -> dict[str, Any]:
    if population == "younger":
        subset = split_data[(split_data["split"] == "test") & (split_data["age_group"] == "younger")]
    elif population == "older":
        subset = split_data[(split_data["split"] == "test") & (split_data["age_group"] == "older")]
    else:
        raise ValueError(f"Unsupported population: {population}")

    if len(subset) == 0:
        raise ValueError(f"Empty {population} test set for seed {fitted['seed']}")

    features = fitted["features"]
    probabilities = predict_probabilities(fitted["pipeline"], subset[features])
    target = subset[TARGET_COLUMN].to_numpy()
    auc = float(roc_auc_score(target, probabilities))
    brier = float(brier_score_loss(target, probabilities))
    return {
        "split_seed": fitted["seed"],
        "evaluation_population": population,
        "test_auc": auc,
        "test_brier": brier,
        "n_test": int(len(subset)),
        "n_patients": int(subset[PATIENT_COLUMN].nunique()),
        "target_rate": float(target.mean()),
        "mean_predicted_probability": float(probabilities.mean()),
        "params": json.dumps(_jsonable(fitted["params"]), sort_keys=True) if "params" in fitted else None,
    }


def summarize_population_performance(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for population, group in metrics.groupby("evaluation_population"):
        for metric in ["test_auc", "test_brier"]:
            values = group[metric].to_numpy()
            mean = float(np.mean(values))
            std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            standard_error = std / np.sqrt(len(values)) if len(values) > 1 else 0.0
            critical_value = float(student_t.ppf(0.975, df=len(values) - 1)) if len(values) > 1 else 0.0
            margin = critical_value * standard_error
            rows.append(
                {
                    "evaluation_population": population,
                    "metric": metric,
                    "mean": mean,
                    "std": std,
                    "ci_lower": mean - margin,
                    "ci_upper": mean + margin,
                    "n_seeds": int(len(values)),
                }
            )
    return pd.DataFrame(rows)


def summarize_paired_delta(metrics: pd.DataFrame) -> pd.DataFrame:
    pivot = metrics.pivot(index="split_seed", columns="evaluation_population", values="test_auc")
    if "younger" not in pivot.columns or "older" not in pivot.columns:
        return pd.DataFrame()
    delta = (pivot["older"] - pivot["younger"]).to_numpy()
    mean = float(np.mean(delta))
    std = float(np.std(delta, ddof=1)) if len(delta) > 1 else 0.0
    standard_error = std / np.sqrt(len(delta)) if len(delta) > 1 else 0.0
    critical_value = float(student_t.ppf(0.975, df=len(delta) - 1)) if len(delta) > 1 else 0.0
    margin = critical_value * standard_error
    return pd.DataFrame(
        [
            {
                "comparison": "older_minus_younger_test_auc",
                "mean": mean,
                "std": std,
                "ci_lower": mean - margin,
                "ci_upper": mean + margin,
                "n_seeds": int(len(delta)),
            }
        ]
    )


def feature_shift_table(younger: pd.DataFrame, older: pd.DataFrame) -> pd.DataFrame:
    """Per-feature drift diagnostics: SMD for numerics, total-variation distance for categoricals, sorted by absolute effect size."""
    numeric, categorical = linear_feature_columns(younger)
    rows: list[dict[str, Any]] = []
    for column in numeric:
        rows.append(_numeric_shift_row(column, younger[column], older[column]))
    rows.append(_numeric_shift_row(TARGET_COLUMN, younger[TARGET_COLUMN], older[TARGET_COLUMN]))
    for column in categorical:
        rows.append(_categorical_shift_row(column, younger[column], older[column]))
    table = pd.DataFrame(rows)
    table["abs_effect"] = table["effect_size"].abs()
    return table.sort_values("abs_effect", ascending=False).drop(columns=["abs_effect"])


def _numeric_shift_row(name: str, younger: pd.Series, older: pd.Series) -> dict[str, Any]:
    younger_values = pd.to_numeric(younger, errors="coerce").dropna().to_numpy()
    older_values = pd.to_numeric(older, errors="coerce").dropna().to_numpy()
    younger_mean = float(np.mean(younger_values)) if younger_values.size else float("nan")
    older_mean = float(np.mean(older_values)) if older_values.size else float("nan")
    pooled = np.sqrt((np.var(younger_values, ddof=1) + np.var(older_values, ddof=1)) / 2.0) if (
        younger_values.size > 1 and older_values.size > 1
    ) else float("nan")
    smd = float((older_mean - younger_mean) / pooled) if pooled and not np.isnan(pooled) and pooled > 0 else float("nan")
    return {
        "feature": name,
        "feature_kind": "numeric",
        "younger_summary": younger_mean,
        "older_summary": older_mean,
        "effect_size": smd,
        "effect_metric": "standardized_mean_difference",
    }


def _categorical_shift_row(name: str, younger: pd.Series, older: pd.Series) -> dict[str, Any]:
    younger_counts = younger.fillna("Missing").astype(str).value_counts()
    older_counts = older.fillna("Missing").astype(str).value_counts()
    categories = sorted(set(younger_counts.index) | set(older_counts.index))
    younger_proportions = np.array([younger_counts.get(category, 0) / max(younger_counts.sum(), 1) for category in categories])
    older_proportions = np.array([older_counts.get(category, 0) / max(older_counts.sum(), 1) for category in categories])
    total_variation = float(0.5 * np.abs(younger_proportions - older_proportions).sum())
    top_younger = younger_counts.idxmax() if younger_counts.size else ""
    top_older = older_counts.idxmax() if older_counts.size else ""
    return {
        "feature": name,
        "feature_kind": "categorical",
        "younger_summary": top_younger,
        "older_summary": top_older,
        "effect_size": total_variation,
        "effect_metric": "total_variation_distance",
    }


def coefficient_comparison(
    younger_pipeline,
    older_pipeline,
    younger_features: list[str],
    older_features: list[str],
) -> pd.DataFrame:
    """Per-feature comparison of younger-only vs older-only refit coefficients, with absolute differences and a sign-flip indicator."""
    younger_names, younger_coefficients = _named_coefficients(younger_pipeline, younger_features)
    older_names, older_coefficients = _named_coefficients(older_pipeline, older_features)
    younger_map = dict(zip(younger_names, younger_coefficients))
    older_map = dict(zip(older_names, older_coefficients))
    all_names = sorted(set(younger_names) | set(older_names))
    rows = []
    for name in all_names:
        younger_coefficient = float(younger_map.get(name, 0.0))
        older_coefficient = float(older_map.get(name, 0.0))
        rows.append(
            {
                "feature": name,
                "younger_coefficient": younger_coefficient,
                "older_coefficient": older_coefficient,
                "absolute_difference": abs(older_coefficient - younger_coefficient),
                "sign_flip": bool(
                    younger_coefficient * older_coefficient < 0
                    and abs(younger_coefficient) > 1e-6
                    and abs(older_coefficient) > 1e-6
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("absolute_difference", ascending=False)


def calibration_curve_points(
    fitted: dict[str, Any],
    split_data: pd.DataFrame,
    population: str,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Decile-binned predicted-vs-observed readmission rates on the named test population (younger or older)."""
    subset = split_data[(split_data["split"] == "test") & (split_data["age_group"] == population)]
    if len(subset) == 0:
        return pd.DataFrame()
    features = fitted["features"]
    probabilities = predict_probabilities(fitted["pipeline"], subset[features])
    target = subset[TARGET_COLUMN].to_numpy()
    quantile_edges = np.unique(np.quantile(probabilities, np.linspace(0, 1, n_bins + 1)))
    if len(quantile_edges) < 3:
        quantile_edges = np.linspace(probabilities.min(), probabilities.max() + 1e-9, n_bins + 1)
    bin_indices = np.clip(np.digitize(probabilities, quantile_edges[1:-1]), 0, len(quantile_edges) - 2)
    rows = []
    for bin_index in range(len(quantile_edges) - 1):
        mask = bin_indices == bin_index
        if mask.sum() == 0:
            continue
        rows.append(
            {
                "population": population,
                "bin_index": bin_index,
                "n": int(mask.sum()),
                "predicted_mean": float(probabilities[mask].mean()),
                "observed_rate": float(target[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


def _auc(pipeline, x: pd.DataFrame, y: pd.Series) -> float:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories", category=UserWarning)
        probabilities = pipeline.predict_proba(x)[:, 1]
    return float(roc_auc_score(y, probabilities))


def _named_coefficients(pipeline, features: list[str]) -> tuple[list[str], np.ndarray]:
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    names = list(preprocessor.get_feature_names_out(features))
    coefficients = classifier.coef_[0]
    return names, coefficients


def _jsonable(params: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, tuple):
            cleaned[key] = list(value)
        else:
            cleaned[key] = value
    return cleaned


def linear_on_llm_overlap(
    fitted: dict[str, Any],
    split_data: pd.DataFrame,
    llm_encounter_ids: set[str],
) -> pd.DataFrame:
    """Score the younger-only linear model on the exact encounters the LLM evaluated.

    Provides the apples-to-apples paired comparison: same patients, same age groups,
    different scorer (logistic-regression vs LLM).
    """
    test = split_data[split_data["split"] == "test"].copy()
    test["encounter_id"] = test["encounter_id"].astype(str)
    subset = test[test["encounter_id"].isin(llm_encounter_ids)].copy()
    if subset.empty:
        return pd.DataFrame()

    features = fitted["features"]
    probabilities = predict_probabilities(fitted["pipeline"], subset[features])
    rows = []
    for age_group in ["younger", "older"]:
        mask = (subset["age_group"] == age_group).to_numpy()
        target = subset[TARGET_COLUMN].to_numpy()[mask]
        scores = probabilities[mask]
        if target.size == 0:
            continue
        n_positive = int((target == 1).sum())
        n_negative = int((target == 0).sum())
        if n_positive < 2 or n_negative < 2:
            auc = float("nan")
            ci_lower = float("nan")
            ci_upper = float("nan")
        else:
            auc = float(roc_auc_score(target, scores))
            ci_lower, ci_upper = _bootstrap_auc_ci(target, scores, seed=BOOTSTRAP_SEED)
        rows.append(
            {
                "age_group": age_group,
                "n": int(target.size),
                "n_positive": n_positive,
                "n_negative": n_negative,
                "target_rate": float(target.mean()),
                "auc": auc,
                "auc_ci_lower": ci_lower,
                "auc_ci_upper": ci_upper,
            }
        )
    return pd.DataFrame(rows)


def llm_age_stratified_summary(responses: pd.DataFrame, test_with_age: pd.DataFrame) -> pd.DataFrame:
    """Join cached LLM predictions to test set and report per-prompt-format AUC by age group.

    Activates when Task 1.3 produces a cache. Returns an empty frame if predictions are missing.
    """
    required = {"encounter_id", "prompt_format", "prediction", "status"}
    if not required.issubset(responses.columns):
        return pd.DataFrame()
    successful = responses[responses["status"] == "success"].copy()
    if successful.empty:
        return pd.DataFrame()
    test = test_with_age[["encounter_id", TARGET_COLUMN, "age_group"]].copy()
    test["encounter_id"] = test["encounter_id"].astype(str)
    successful["encounter_id"] = successful["encounter_id"].astype(str)
    merged = successful.merge(test, on="encounter_id", how="inner")
    if merged.empty:
        return pd.DataFrame()

    has_confidence = "confidence" in merged.columns and merged["confidence"].notna().any()
    score_label = "confidence_signed_by_prediction" if has_confidence else "prediction"
    rows = []
    for (prompt_format, age_group), group in merged.groupby(["prompt_format", "age_group"]):
        scores = _llm_scores(group, has_confidence)
        target = group[TARGET_COLUMN].astype(int)
        if target.nunique() < 2 or (target == 1).sum() < 2 or (target == 0).sum() < 2:
            auc = float("nan")
            ci_lower = float("nan")
            ci_upper = float("nan")
        else:
            auc = float(roc_auc_score(target, scores))
            ci_lower, ci_upper = _bootstrap_auc_ci(target.to_numpy(), scores.to_numpy(), seed=BOOTSTRAP_SEED)
        rows.append(
            {
                "prompt_format": prompt_format,
                "age_group": age_group,
                "score": score_label,
                "n": int(len(group)),
                "n_positive": int((target == 1).sum()),
                "n_negative": int((target == 0).sum()),
                "target_rate": float(target.mean()),
                "accuracy": float((group["prediction"].astype(int) == target).mean()),
                "auc": auc,
                "auc_ci_lower": ci_lower,
                "auc_ci_upper": ci_upper,
            }
        )
    return pd.DataFrame(rows).sort_values(["prompt_format", "age_group"]).reset_index(drop=True)


def _bootstrap_auc_ci(
    target: np.ndarray,
    scores: np.ndarray,
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(target)
    estimates: list[float] = []
    for _ in range(n_bootstrap):
        indices = rng.integers(0, n, size=n)
        boot_target = target[indices]
        if len(np.unique(boot_target)) < 2:
            continue
        estimates.append(float(roc_auc_score(boot_target, scores[indices])))
    if not estimates:
        return float("nan"), float("nan")
    lower = float(np.percentile(estimates, 2.5))
    upper = float(np.percentile(estimates, 97.5))
    return lower, upper


def _llm_scores(group: pd.DataFrame, has_confidence: bool) -> pd.Series:
    """Convert raw predictions + confidences to a P(target=1)-style score for AUC.

    Qwen's confidence is conditional on the predicted class, so a raw confidence column
    is not a probability of readmission. The 1.3 evaluator handles this via
    `confidence if prediction == 1 else 1 - confidence`; we mirror that here.
    """
    predictions = group["prediction"].astype(float)
    if not has_confidence:
        return predictions
    confidence = pd.to_numeric(group["confidence"], errors="coerce").fillna(0.5)
    return predictions * confidence + (1 - predictions) * (1 - confidence)
