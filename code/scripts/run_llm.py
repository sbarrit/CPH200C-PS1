from __future__ import annotations

import argparse
import json
import time

import _bootstrap  # noqa: F401
import pandas as pd

from cph200c.config import DEFAULT_LLM_RECORDS, RESULTS_DIR, SPLIT_SEEDS, TABLES_DIR, TARGET_COLUMN
from cph200c.data import attach_split, load_prepared_data, load_split_assignments
from cph200c.llm_response import parse_prediction, read_jsonl, record_key, summarize_llm_performance
from cph200c.llm_client import ModalLLMClient
from cph200c.llm_prompts import prompt_records
from cph200c.logging_utils import configure_logger, logged_runtime
from cph200c.modal_llm import MODEL_REPO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SPLIT_SEEDS[0])
    parser.add_argument("--max-records", type=int, default=DEFAULT_LLM_RECORDS)
    parser.add_argument("--model-name", default=MODEL_REPO)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    logger = configure_logger("llm_modal")
    with logged_runtime(logger, "llm_modal"):
        source_records = load_modal_prompt_records(args.seed, args.max_records, args.model_name)
        cache_path = RESULTS_DIR / f"llm_modal_{safe_name(args.model_name)}_responses.jsonl"
        existing = read_jsonl(cache_path) if args.resume else []
        existing_keys = {record_key(record) for record in existing if record.get("status") == "success"}
        pending = [record for record in source_records if record_key(record) not in existing_keys]
        logger.info("cache=%s existing=%s pending=%s dry_run=%s", cache_path, len(existing), len(pending), args.dry_run)

        if args.dry_run:
            write_performance_table(existing)
            logger.info("dry_run complete; no Modal API calls made")
            return

        client = ModalLLMClient(max_tokens=args.max_tokens)
        completed = list(existing)
        with cache_path.open("a") as handle:
            for index, record in enumerate(pending, start=1):
                result = evaluate_record(client, record)
                handle.write(json.dumps(result, default=str) + "\n")
                handle.flush()
                completed.append(result)
                logger.info(
                    "completed=%s/%s prompt_format=%s status=%s prediction=%s",
                    index,
                    len(pending),
                    result["prompt_format"],
                    result["status"],
                    result["prediction"],
                )
                if args.sleep_seconds > 0:
                    time.sleep(args.sleep_seconds)

        write_performance_table(completed)
        logger.info("wrote=%s", TABLES_DIR / "llm_performance.csv")


def load_modal_prompt_records(seed: int, max_records: int, model: str) -> list[dict[str, object]]:
    data = load_prepared_data()
    splits = load_split_assignments()
    split_data = attach_split(data, splits, seed)
    test = split_data[split_data["split"] == "test"]
    sample = _stratified_sample(test, n=max_records, seed=seed)
    return prompt_records(sample, model_name=model, response_mode="json")


def _stratified_sample(test: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    target_rate = float(test[TARGET_COLUMN].mean())
    n_positive = max(1, round(n * target_rate))
    n_negative = max(1, n - n_positive)
    positives = test[test[TARGET_COLUMN] == 1].sample(n=n_positive, random_state=seed)
    negatives = test[test[TARGET_COLUMN] == 0].sample(n=n_negative, random_state=seed)
    return pd.concat([positives, negatives]).sample(frac=1, random_state=seed).reset_index(drop=True)


def evaluate_record(client: ModalLLMClient, record: dict[str, object]) -> dict[str, object]:
    try:
        response = client.generate_text(str(record["prompt_text"]))
        prediction, confidence, parse_status = parse_prediction(response["response_text"])
        status = "success" if prediction is not None else "unparseable"
        return record | {
            "prediction": prediction,
            "confidence": confidence,
            "status": status,
            "parse_status": parse_status,
            "response_text": response["response_text"],
            "model_version": response["model_version"],
            "usage_metadata": response["usage_metadata"],
        }
    except Exception as error:
        return record | {
            "prediction": None,
            "confidence": None,
            "status": "error",
            "parse_status": "error",
            "response_text": "",
            "model_version": None,
            "usage_metadata": {},
            "error": str(error),
        }


def write_performance_table(records: list[dict[str, object]]) -> None:
    if not records:
        return
    summary = summarize_llm_performance(records)
    summary.to_csv(TABLES_DIR / "llm_performance.csv", index=False)


def safe_name(value: str) -> str:
    return value.replace("/", "_").replace(":", "_")


if __name__ == "__main__":
    main()
