from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from cph200c.config import PLOT_STYLE_PATH, PLOTS_PDF_DIR, PLOTS_SVG_DIR, TABLES_DIR  # noqa: E402
from cph200c.logging_utils import configure_logger, logged_runtime  # noqa: E402


def main() -> None:
    logger = configure_logger("plot_model_performance")
    with logged_runtime(logger, "plot_model_performance"):
        plt.style.use(PLOT_STYLE_PATH)
        table = pd.read_csv(TABLES_DIR / "model_performance_summary.csv")
        table = table.sort_values("mean_test_auc", ascending=False)
        lower = table["mean_test_auc"] - table["ci_lower"]
        upper = table["ci_upper"] - table["mean_test_auc"]

        fig, ax = plt.subplots(figsize=(4.8, 3.2), constrained_layout=True)
        ax.bar(table["model_class"], table["mean_test_auc"], color="#59A14F")
        ax.errorbar(
            table["model_class"],
            table["mean_test_auc"],
            yerr=[lower, upper],
            fmt="none",
            color="black",
            capsize=3,
            linewidth=1,
        )
        ax.set_ylabel("Test AUC")
        ax.set_ylim(0.5, min(1.0, max(0.75, table["ci_upper"].max() + 0.05)))
        save_figure(fig, "model_auc")
        logger.info("saved model_auc")


def save_figure(fig, stem: str) -> None:
    fig.savefig(PLOTS_SVG_DIR / f"{stem}.svg")
    fig.savefig(PLOTS_PDF_DIR / f"{stem}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
