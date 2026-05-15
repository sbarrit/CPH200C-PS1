from __future__ import annotations

import json
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score


def parse_prediction(text: str) -> tuple[int | None, float | None, str]:
    stripped = text.strip()
    for payload in _candidate_json_objects(stripped):
        if "prediction" not in payload:
            continue
        prediction = _parse_binary(payload.get("prediction"))
        confidence = _parse_confidence(payload.get("confidence"))
        if prediction is not None:
            return prediction, confidence, "json"

    first_token = stripped[:1]
    prediction = _parse_binary(first_token)
    if prediction is not None:
        return prediction, None, "binary"
    return None, None, "unparseable"


def summarize_llm_performance(records: list[dict[str, Any]]) -> pd.DataFrame:
    data = pd.DataFrame(records)
    if data.empty:
        return pd.DataFrame()
    data["_record_key"] = data.apply(lambda row: record_key(row.to_dict()), axis=1)
    data = data.drop_duplicates("_record_key", keep="last")

    rows = []
    for keys, group in data.groupby(["model_name", "prompt_format"], dropna=False):
        parseable = group[group["prediction"].isin([0, 1])].copy()
        row = {
            "model_name": keys[0],
            "prompt_format": keys[1],
            "n_prompts": int(len(group)),
            "n_success": int((group["status"] == "success").sum()),
            "n_parseable": int(len(parseable)),
        }
        if parseable.empty or parseable["target"].nunique() < 2:
            row.update(_empty_metrics())
        else:
            y_true = parseable["target"].astype(int)
            y_pred = parseable["prediction"].astype(int)
            scores = parseable.apply(_score_from_prediction, axis=1)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
            row.update(
                {
                    "accuracy": float(accuracy_score(y_true, y_pred)),
                    "auc": float(roc_auc_score(y_true, scores)),
                    "sensitivity": _safe_divide(tp, tp + fn),
                    "specificity": _safe_divide(tn, tn + fp),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["model_name", "prompt_format"])


def read_jsonl(path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def record_key(record: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(record["encounter_id"]),
        str(record["prompt_format"]),
        str(record["model_name"]),
    )


def _candidate_json_objects(text: str) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    starts: list[int] = []
    for index, character in enumerate(text):
        if character == "{":
            starts.append(index)
        elif character == "}" and starts:
            start = starts.pop()
            try:
                payload = json.loads(text[start : index + 1])
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                candidates.append(payload)
    candidates.reverse()
    return candidates


def _parse_binary(value: Any) -> int | None:
    if value in {0, "0", False}:
        return 0
    if value in {1, "1", True}:
        return 1
    return None


def _parse_confidence(value: Any) -> float | None:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return None
    if 0 <= confidence <= 1:
        return confidence
    return None


def _score_from_prediction(row: pd.Series) -> float:
    confidence = row.get("confidence")
    prediction = int(row["prediction"])
    if pd.isna(confidence):
        return float(prediction)
    confidence = float(confidence)
    return confidence if prediction == 1 else 1 - confidence


def _empty_metrics() -> dict[str, float | None]:
    return {
        "accuracy": None,
        "auc": None,
        "sensitivity": None,
        "specificity": None,
    }


def _safe_divide(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return float(numerator / denominator)
