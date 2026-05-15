from __future__ import annotations

import json
import warnings
from itertools import product
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from cph200c.config import RESULTS_DIR, TARGET_COLUMN
from cph200c.features import (
    linear_feature_columns,
    make_linear_preprocessor,
    make_tree_preprocessor,
    tree_feature_columns,
)


def candidate_grid() -> dict[str, list[dict[str, Any]]]:
    return {
        "linear": [
            {"classifier__C": c, "classifier__class_weight": weight}
            for c, weight in product([0.1, 1.0, 10.0], [None, "balanced"])
        ],
        "tree": [
            {"classifier__learning_rate": rate, "classifier__max_leaf_nodes": leaves}
            for rate, leaves in product([0.05, 0.1], [31, 63])
        ],
        "neural": [
            {"classifier__hidden_layer_sizes": hidden, "classifier__alpha": alpha}
            for hidden, alpha in product([(64,), (64, 32)], [0.0001, 0.001])
        ],
    }


def make_linear_pipeline(data: pd.DataFrame, seed: int) -> Pipeline:
    del seed
    classifier = LogisticRegression(max_iter=2000, solver="lbfgs")
    return Pipeline(
        [
            ("preprocessor", make_linear_preprocessor(data)),
            ("classifier", classifier),
        ]
    )


def make_tree_pipeline(data: pd.DataFrame, seed: int) -> Pipeline:
    preprocessor, categorical_indices = make_tree_preprocessor(data)
    classifier = HistGradientBoostingClassifier(
        random_state=seed,
        max_iter=200,
        l2_regularization=0.01,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=10,
        categorical_features=categorical_indices if categorical_indices else None,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def make_neural_pipeline(data: pd.DataFrame, seed: int) -> Pipeline:
    classifier = MLPClassifier(
        random_state=seed,
        max_iter=100,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=10,
    )
    return Pipeline(
        [
            ("preprocessor", make_linear_preprocessor(data)),
            ("classifier", classifier),
        ]
    )


def make_pipeline_for_class(model_class: str, data: pd.DataFrame, seed: int) -> Pipeline:
    if model_class == "linear":
        return make_linear_pipeline(data, seed)
    if model_class == "tree":
        return make_tree_pipeline(data, seed)
    if model_class == "neural":
        return make_neural_pipeline(data, seed)
    raise ValueError(f"Unsupported model class: {model_class}")


def feature_inputs(model_class: str, data: pd.DataFrame) -> list[str]:
    if model_class == "tree":
        numeric, categorical = tree_feature_columns(data)
    else:
        numeric, categorical = linear_feature_columns(data)
    return numeric + categorical


def fit_select_evaluate(
    split_data: pd.DataFrame,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Pipeline]]:
    train = split_data[split_data["split"] == "train"]
    validation = split_data[split_data["split"] == "validation"]
    test = split_data[split_data["split"] == "test"]
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError(f"Seed {seed} has an empty train/validation/test split")

    results: list[dict[str, Any]] = []
    selected_models: dict[str, Pipeline] = {}
    for model_class, params_list in candidate_grid().items():
        features = feature_inputs(model_class, train)
        best: dict[str, Any] | None = None
        for params in params_list:
            pipeline = make_pipeline_for_class(model_class, train, seed)
            pipeline.set_params(**params)
            pipeline.fit(train[features], train[TARGET_COLUMN])
            validation_score = auc_score(pipeline, validation[features], validation[TARGET_COLUMN])
            if best is None or validation_score > best["validation_auc"]:
                best = {
                    "pipeline": pipeline,
                    "params": params,
                    "validation_auc": validation_score,
                }
        if best is None:
            raise ValueError(f"No model candidates evaluated for {model_class}")

        test_auc = auc_score(best["pipeline"], test[features], test[TARGET_COLUMN])
        selected_models[model_class] = best["pipeline"]
        results.append(
            {
                "split_seed": seed,
                "model_class": model_class,
                "best_params": json.dumps(_jsonable_params(best["params"]), sort_keys=True),
                "validation_auc": best["validation_auc"],
                "test_auc": test_auc,
                "n_train": len(train),
                "n_validation": len(validation),
                "n_test": len(test),
            }
        )
    return results, selected_models


def auc_score(model: Pipeline, x: pd.DataFrame, y: pd.Series) -> float:
    probabilities = predict_probabilities(model, x)
    return float(roc_auc_score(y, probabilities))


def predict_probabilities(model: Pipeline, x: pd.DataFrame) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories", category=UserWarning)
        if hasattr(model, "predict_proba"):
            return model.predict_proba(x)[:, 1]
        if hasattr(model, "decision_function"):
            scores = model.decision_function(x)
            return 1 / (1 + np.exp(-scores))
    raise ValueError("Model does not expose predict_proba or decision_function")


def summarize_model_performance(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_class, group in results.groupby("model_class"):
        values = group["test_auc"].to_numpy()
        mean = float(np.mean(values))
        if len(values) > 1:
            standard_error = float(np.std(values, ddof=1) / np.sqrt(len(values)))
            critical_value = float(student_t.ppf(0.975, df=len(values) - 1))
            margin = critical_value * standard_error
            std = float(np.std(values, ddof=1))
        else:
            margin = 0.0
            std = 0.0
        rows.append(
            {
                "model_class": model_class,
                "mean_test_auc": mean,
                "std_test_auc": std,
                "ci_lower": mean - margin,
                "ci_upper": mean + margin,
                "n_splits": int(len(values)),
            }
        )
    return pd.DataFrame(rows).sort_values("mean_test_auc", ascending=False)


def save_model_artifacts(
    results: pd.DataFrame,
    summary: pd.DataFrame,
    models_by_seed: dict[int, dict[str, Pipeline]],
) -> None:
    best_row = results.sort_values("test_auc", ascending=False).iloc[0]
    best_seed = int(best_row["split_seed"])
    best_class = str(best_row["model_class"])
    best_model = models_by_seed[best_seed][best_class]
    joblib.dump(best_model, RESULTS_DIR / "best_model.joblib")

    linear_rows = results[results["model_class"] == "linear"].sort_values("test_auc", ascending=False)
    if not linear_rows.empty:
        linear_seed = int(linear_rows.iloc[0]["split_seed"])
        joblib.dump(models_by_seed[linear_seed]["linear"], RESULTS_DIR / "best_linear_model.joblib")

    registry = {
        "best_overall": best_row.to_dict(),
        "model_summary": summary.to_dict(orient="records"),
    }
    (RESULTS_DIR / "model_registry.json").write_text(json.dumps(registry, indent=2, default=str) + "\n")


def _jsonable_params(params: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, tuple):
            cleaned[key] = list(value)
        else:
            cleaned[key] = value
    return cleaned
