from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch


CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from cph200c.config import PLOT_STYLE_PATH, PLOTS_PDF_DIR, PLOTS_SVG_DIR, TABLES_DIR  # noqa: E402
from cph200c.logging_utils import configure_logger, logged_runtime  # noqa: E402


def main() -> None:
    logger = configure_logger("plot_distribution_shift")
    with logged_runtime(logger, "plot_distribution_shift"):
        plt.style.use(PLOT_STYLE_PATH)
        plot_population_auc()
        plot_feature_shift()
        plot_calibration_curves()
        logger.info("plots written to %s and %s", PLOTS_SVG_DIR, PLOTS_PDF_DIR)


def plot_population_auc() -> None:
    summary = pd.read_csv(TABLES_DIR / "distribution_shift_summary.csv")
    auc_summary = summary[summary["metric"] == "test_auc"].set_index("evaluation_population")
    if not {"younger", "older"}.issubset(auc_summary.index):
        return
    populations = ["younger", "older"]
    means = [auc_summary.loc[population, "mean"] for population in populations]
    lower = [auc_summary.loc[population, "ci_lower"] for population in populations]
    upper = [auc_summary.loc[population, "ci_upper"] for population in populations]
    errors = np.array([
        [means[i] - lower[i] for i in range(len(populations))],
        [upper[i] - means[i] for i in range(len(populations))],
    ])

    fig, ax = plt.subplots(figsize=(4.6, 3.4), constrained_layout=True)
    positions = np.arange(len(populations))
    ax.bar(positions, means, yerr=errors, color=["#4C78A8", "#F28E2B"], capsize=6)
    ax.set_xticks(positions)
    ax.set_xticklabels(["younger<50 test", "older≥50 test"])
    ax.set_ylabel("test AUC")
    ax.set_ylim(0.5, max(0.75, max(upper) + 0.03))
    ax.axhline(0.5, linestyle=":", color="grey", linewidth=0.8)
    ax.set_title("Younger-only linear model: AUC by evaluation population")
    save_figure(fig, "distribution_shift_auc")


MECHANICAL_AGE_FEATURES = {"age_group", "age_band", "interaction_2_age_band_x_medical_specialty"}

FEATURE_LABELS = {
    "number_diagnoses": "number of diagnoses",
    "num_medications": "number of medications",
    "num_lab_procedures": "number of lab procedures",
    "num_procedures": "number of procedures",
    "number_outpatient": "prior outpatient visits",
    "number_emergency": "prior emergency visits",
    "number_inpatient": "prior inpatient admissions",
    "time_in_hospital": "length of stay (days)",
    "discharge_disposition_id": "discharge disposition",
    "admission_type_id": "admission type",
    "admission_source_id": "admission source",
    "medical_specialty": "medical specialty",
    "diag_1_group": "primary diagnosis group",
    "diag_2_group": "secondary diagnosis group",
    "diag_3_group": "tertiary diagnosis group",
    "A1Cresult": "HbA1c result",
    "diabetesMed": "diabetes medication",
    "max_glu_serum": "max serum glucose",
    "race": "race",
    "gender": "gender",
    "change": "medication change",
    "insulin": "insulin status",
    "target_readmitted_30d": "30-day readmission outcome",
}

INTERACTION_PREFIX = "interaction_"


def humanize_feature(name: str) -> str:
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    if name.startswith(INTERACTION_PREFIX):
        body = name.split("_", maxsplit=2)[-1]
        parts = body.split("_x_")
        if len(parts) == 2:
            left = FEATURE_LABELS.get(parts[0], parts[0].replace("_", " "))
            right = FEATURE_LABELS.get(parts[1], parts[1].replace("_", " "))
            return f"{left} × {right}"
    return name.replace("_", " ")


def plot_feature_shift() -> None:
    table = pd.read_csv(TABLES_DIR / "distribution_shift_feature_shift.csv")
    filtered = table[~table["feature"].isin(MECHANICAL_AGE_FEATURES)].copy()
    top = filtered.reindex(filtered["effect_size"].abs().sort_values(ascending=False).index).head(12).iloc[::-1]
    colors = ["#4C78A8" if kind == "numeric" else "#E15759" for kind in top["feature_kind"]]
    labels = [humanize_feature(name) for name in top["feature"]]

    fig, ax = plt.subplots(figsize=(8.5, 4.6), constrained_layout=True)
    positions = np.arange(len(top))
    ax.barh(positions, top["effect_size"], color=colors)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Effect size")
    ax.set_title(
        "Largest feature distribution shifts, younger vs older\n"
        "(numeric: standardized mean difference;  categorical: total-variation distance)",
        fontsize=10,
    )
    ax.axvline(0, color="grey", linewidth=0.6)
    legend_handles = [
        Patch(facecolor="#4C78A8", label="numeric (SMD)"),
        Patch(facecolor="#E15759", label="categorical (TV distance)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=False, fontsize=9)
    save_figure(fig, "distribution_shift_feature_shift")


def plot_calibration_curves() -> None:
    path = TABLES_DIR / "distribution_shift_calibration.csv"
    if not path.exists():
        return
    table = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(4.6, 4.0), constrained_layout=True)
    for population, color in [("younger", "#4C78A8"), ("older", "#F28E2B")]:
        subset = table[table["population"] == population]
        if subset.empty:
            continue
        grouped = subset.groupby("bin_index", as_index=False).agg(
            predicted_mean=("predicted_mean", "mean"),
            observed_rate=("observed_rate", "mean"),
        )
        ax.plot(
            grouped["predicted_mean"],
            grouped["observed_rate"],
            marker="o",
            color=color,
            label=f"{population} test",
        )
    ax.plot([0, 0.5], [0, 0.5], linestyle=":", color="grey", linewidth=0.8, label="perfect calibration")
    ax.set_xlabel("mean predicted probability (per decile bin, averaged over seeds)")
    ax.set_ylabel("observed 30-day readmission rate")
    ax.set_title("Calibration of younger-only linear model")
    ax.legend(loc="upper left", frameon=False)
    save_figure(fig, "distribution_shift_calibration")


def save_figure(fig, stem: str) -> None:
    fig.savefig(PLOTS_SVG_DIR / f"{stem}.svg")
    fig.savefig(PLOTS_PDF_DIR / f"{stem}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
