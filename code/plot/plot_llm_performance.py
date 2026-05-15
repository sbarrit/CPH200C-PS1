from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from cph200c.config import PLOT_STYLE_PATH, PLOTS_PDF_DIR, PLOTS_SVG_DIR, RESULTS_DIR, TABLES_DIR  # noqa: E402
from cph200c.llm_response import read_jsonl  # noqa: E402
from cph200c.logging_utils import configure_logger, logged_runtime  # noqa: E402

BOOTSTRAP_SEED = 2026
BOOTSTRAP_RESAMPLES = 2000


def main() -> None:
    logger = configure_logger("plot_llm_performance")
    with logged_runtime(logger, "plot_llm_performance"):
        plt.style.use(PLOT_STYLE_PATH)

        trained = pd.read_csv(TABLES_DIR / "model_performance_summary.csv")
        llm = pd.read_csv(TABLES_DIR / "llm_performance.csv")
        responses = _load_responses()

        rows = []
        for _, row in trained.iterrows():
            rows.append(
                {
                    "label": _trained_label(row["model_class"]),
                    "auc": float(row["mean_test_auc"]),
                    "ci_lower": float(row["ci_lower"]),
                    "ci_upper": float(row["ci_upper"]),
                    "group": "Trained (Task 1.2)",
                }
            )
        for _, row in llm.iterrows():
            auc = float(row["auc"])
            ci_lower, ci_upper = _bootstrap_auc_ci(responses, row["prompt_format"])
            rows.append(
                {
                    "label": _llm_label(row["prompt_format"]),
                    "auc": auc,
                    "ci_lower": ci_lower,
                    "ci_upper": ci_upper,
                    "group": "Qwen 2.5 7B (Task 1.3)",
                }
            )

        frame = pd.DataFrame(rows).sort_values("auc", ascending=True).reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(6.5, 3.6), constrained_layout=True)
        colors = {"Trained (Task 1.2)": "#59A14F", "Qwen 2.5 7B (Task 1.3)": "#4E79A7"}
        bar_colors = [colors[group] for group in frame["group"]]
        positions = range(len(frame))
        ax.barh(list(positions), frame["auc"], color=bar_colors, edgecolor="black", linewidth=0.4)
        ax.errorbar(
            frame["auc"],
            list(positions),
            xerr=[frame["auc"] - frame["ci_lower"], frame["ci_upper"] - frame["auc"]],
            fmt="none",
            ecolor="black",
            capsize=3,
            linewidth=1,
        )
        ax.set_yticks(list(positions))
        ax.set_yticklabels(frame["label"])
        ax.set_xlabel("Test AUC")
        ax.set_xlim(0.5, 0.75)
        ax.axvline(0.5, color="gray", linewidth=0.5, linestyle=":")
        legend_handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in colors.values()]
        ax.legend(legend_handles, list(colors.keys()), loc="lower right", frameon=False, fontsize=8)
        save_figure(fig, "llm_vs_trained_auc")
        logger.info("saved llm_vs_trained_auc")


def _trained_label(model_class: str) -> str:
    return {
        "linear": "Linear (LR + Strack)",
        "tree": "Tree (HGB)",
        "neural": "Neural (MLP)",
    }.get(model_class, model_class)


def _llm_label(prompt_format: str) -> str:
    return {
        "structured": "Qwen — structured",
        "natural_language": "Qwen — natural language",
        "clinical_vignette": "Qwen — clinical vignette",
    }.get(prompt_format, f"Qwen — {prompt_format}")


def _load_responses() -> pd.DataFrame:
    rows = []
    for path in sorted(RESULTS_DIR.glob("llm_*_responses.jsonl")):
        rows.extend(read_jsonl(path))
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def _bootstrap_auc_ci(responses: pd.DataFrame, prompt_format: str) -> tuple[float, float]:
    if responses.empty:
        return 0.0, 1.0
    subset = responses[
        (responses["prompt_format"] == prompt_format) & responses["prediction"].isin([0, 1])
    ]
    if subset.empty or subset["target"].nunique() < 2:
        return 0.0, 1.0
    targets = subset["target"].astype(int).to_numpy()
    scores = subset.apply(_score_from_record, axis=1).to_numpy()
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(targets)
    aucs = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        indices = rng.integers(0, n, size=n)
        resampled_targets = targets[indices]
        if len(np.unique(resampled_targets)) < 2:
            continue
        aucs.append(roc_auc_score(resampled_targets, scores[indices]))
    if not aucs:
        return 0.0, 1.0
    lower = float(np.percentile(aucs, 2.5))
    upper = float(np.percentile(aucs, 97.5))
    return lower, upper


def _score_from_record(record: pd.Series) -> float:
    prediction = int(record["prediction"])
    confidence = record.get("confidence")
    if pd.isna(confidence):
        return float(prediction)
    confidence = float(confidence)
    return confidence if prediction == 1 else 1.0 - confidence


def save_figure(fig, stem: str) -> None:
    fig.savefig(PLOTS_SVG_DIR / f"{stem}.svg")
    fig.savefig(PLOTS_PDF_DIR / f"{stem}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
