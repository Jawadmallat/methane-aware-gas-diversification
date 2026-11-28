"""Figures for the paper and slides (static, light background, colour-blind-checked palette)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Categorical slots in fixed order (validated reference palette, light mode).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
MARKERS = ["o", "s", "^", "v", "P"]
SATELLITE = SERIES[6]  # violet: only shown beside the neutral reported marker


def apply_style() -> None:
    """Set a quiet, print-friendly matplotlib style."""
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.edgecolor": TEXT_SECONDARY,
            "axes.labelcolor": TEXT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "legend.frameon": False,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def save(figure: plt.Figure, path: Path) -> None:
    """Save a figure as PDF (for LaTeX) and PNG (for previews), then close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    figure.savefig(path.with_suffix(".png"), metadata={"Software": None})
    plt.close(figure)


def plot_source_comparison(table: pd.DataFrame, path: Path, top: int = 12) -> None:
    """Two-panel dot plot of oil-and-gas CH4 by source for the main EU suppliers (log scale).

    Left: inventory and model estimates for the latest year. Right: satellite inversion
    against the UNFCCC-reported prior for 2019, only where the satellite is informative.
    """
    apply_style()
    data = table.head(top).iloc[::-1].reset_index(drop=True)
    left = [
        ("iea", "IEA 2026 (2025)"),
        ("edgar", "EDGAR 2026 (2024, all oil and gas)"),
        ("climate_trace", "Climate TRACE (2024, production)"),
    ]
    left = [
        (slot, column, label)
        for slot, (column, label) in enumerate(left)
        if column in data and data[column].notna().any()
    ]
    figure, (axis_a, axis_b) = plt.subplots(1, 2, figsize=(6.6, 3.4), sharey=True)
    y = list(range(len(data)))
    for slot, column, label in left:
        offset = (slot - (len(left) - 1) / 2) * 0.18
        axis_a.scatter(
            data[column],
            [v + offset for v in y],
            s=22,
            marker=MARKERS[slot],
            color=SERIES[slot],
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
            label=label,
        )
    informative = data["shen_kernel"].ge(1)
    sat = data[informative]
    axis_b.hlines(
        sat.index,
        sat["shen_satellite_lo"],
        sat["shen_satellite_hi"],
        color=SATELLITE,
        linewidth=1.2,
        alpha=0.7,
    )
    axis_b.scatter(
        sat["shen_satellite"],
        sat.index,
        s=22,
        marker="D",
        color=SATELLITE,
        edgecolor="white",
        linewidth=0.6,
        zorder=3,
        label="TROPOMI satellite (95% interval)",
    )
    axis_b.scatter(
        sat["shen_reported"],
        sat.index,
        s=22,
        marker="o",
        facecolor="white",
        edgecolor=TEXT_SECONDARY,
        linewidth=1.0,
        zorder=4,
        label="UNFCCC reported (prior)",
    )
    weak = data[~informative & data["shen_name_present"]]
    for idx in weak.index:
        axis_b.text(
            0.02,
            idx,
            "satellite not informative",
            transform=axis_b.get_yaxis_transform(),
            va="center",
            fontsize=6,
            color=TEXT_SECONDARY,
        )
    for idx in data.index[~data["shen_name_present"]]:
        axis_b.text(
            0.02,
            idx,
            "not in inversion",
            transform=axis_b.get_yaxis_transform(),
            va="center",
            fontsize=6,
            color=TEXT_SECONDARY,
        )
    axis_a.set_yticks(y, data["name"])
    for axis, title in ((axis_a, "Inventories and models"), (axis_b, "Satellite check, 2019")):
        axis.set_xscale("log")
        axis.grid(axis="y", visible=False)
        axis.set_title(title, fontsize=8, color=TEXT, loc="left")
        axis.set_xlabel("kt CH$_4$ per year (log scale)")
        axis.legend(loc="upper left", bbox_to_anchor=(0, -0.16), fontsize=6.5)
    save(figure, path)
