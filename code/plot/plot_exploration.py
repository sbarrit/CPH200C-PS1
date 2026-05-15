from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from cph200c.config import PLOT_STYLE_PATH, PLOTS_PDF_DIR, PLOTS_SVG_DIR, TABLES_DIR  # noqa: E402
from cph200c.logging_utils import configure_logger, logged_runtime  # noqa: E402


def main() -> None:
    logger = configure_logger("plot_exploration")
    with logged_runtime(logger, "plot_exploration"):
        plt.style.use(PLOT_STYLE_PATH)
        combined = pd.concat(
            [
                load_group_table("age", "Age"),
                load_group_table("gender", "Gender"),
                load_group_table("race", "Race", sort_by_rate=True),
            ],
            ignore_index=True,
        )
        overall_rate = pd.read_csv(TABLES_DIR / "dataset_summary.csv").loc[0, "target_rate"] * 100

        fig, ax = plt.subplots(figsize=(9.2, 4.8), constrained_layout=True)
        plot_data = combined.reset_index(drop=True)
        x_positions = range(len(plot_data))
        rates = plot_data["readmission_rate"] * 100
        y_errors = [
            rates - plot_data["ci_lower"] * 100,
            plot_data["ci_upper"] * 100 - rates,
        ]

        colors = plot_data["grouping"].map(GROUP_COLORS)
        ax.bar(
            x_positions,
            rates,
            yerr=y_errors,
            color=colors,
            ecolor="#333333",
            capsize=2,
            width=0.72,
        )
        ax.axhline(overall_rate, color="#333333", linestyle="--", linewidth=1)
        add_group_separators(ax, combined)
        ax.set_xticks(list(x_positions), plot_data["plot_label"])
        ax.tick_params(axis="x", rotation=45)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
        ax.set_xlabel("")
        ax.set_ylabel("30-day readmission (%)")
        ax.set_ylim(0, max(plot_data["ci_upper"] * 100) + 2)
        ax.set_title("30-day readmission by demographic group")
        ax.legend(
            handles=[
                Patch(facecolor=color, label=label) for label, color in GROUP_COLORS.items()
            ]
            + [
                Line2D(
                    [0],
                    [0],
                    color="#333333",
                    linestyle="--",
                    linewidth=1,
                    label=f"Overall 30-day readmission ({overall_rate:.1f}%)",
                )
            ],
            loc="upper right",
            frameon=False,
        )

        save_figure(fig, "readmission_by_demographics")
        logger.info("saved readmission_by_demographics")


GROUP_COLORS = {
    "Age": "#4C78A8",
    "Gender": "#F58518",
    "Race": "#54A24B",
}


def load_group_table(name: str, grouping: str, sort_by_rate: bool = False) -> pd.DataFrame:
    table = pd.read_csv(TABLES_DIR / f"readmission_by_{name}.csv").copy()
    if sort_by_rate:
        table = table.sort_values("readmission_rate", ascending=False)
    table["grouping"] = grouping
    table["plot_label"] = table["group"].astype(str)
    return table


def add_group_separators(ax: plt.Axes, combined: pd.DataFrame) -> None:
    sizes_left_to_right = combined.groupby("grouping", sort=False).size().to_list()
    boundary = 0
    for size in sizes_left_to_right[:-1]:
        boundary += size
        ax.axvline(boundary - 0.5, color="#cccccc", linewidth=0.8)


def save_figure(fig, stem: str) -> None:
    fig.savefig(PLOTS_SVG_DIR / f"{stem}.svg")
    fig.savefig(PLOTS_PDF_DIR / f"{stem}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
