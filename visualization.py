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
        ("iea", "IEA 2026 (2025, upstream)"),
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


MODE_STYLE = {"pipeline": (SERIES[0], "o", "Pipeline"), "lng": (SERIES[1], "s", "LNG")}


def plot_supplier_intensity(summary: pd.DataFrame, path: Path, basis: str) -> None:
    """Key figure 1: supplier intensity (headline dot, 5-95% band) under GWP100 and GWP20."""
    apply_style()
    data = summary.dropna(subset=["di_gwp100_headline"]).sort_values(
        "di_gwp100_headline", ascending=False
    )
    labels = [
        f"{n} ({'LNG' if m == 'lng' else 'pipeline'})"
        for n, m in zip(data["name"], data["mode"], strict=True)
    ]
    y = list(range(len(data)))
    figure, axes = plt.subplots(1, 2, figsize=(6.6, 0.22 * len(data) + 1.2), sharey=True)
    for axis, gwp, title in ((axes[0], "gwp100", "GWP100"), (axes[1], "gwp20", "GWP20")):
        for mode, (color, marker, label) in MODE_STYLE.items():
            rows = [i for i, m in enumerate(data["mode"]) if m == mode]
            sub = data.iloc[rows]
            axis.hlines(
                rows,
                sub[f"di_{gwp}_p05"],
                sub[f"di_{gwp}_p95"],
                color=color,
                linewidth=1.4,
                alpha=0.6,
            )
            axis.scatter(
                sub[f"di_{gwp}_headline"],
                rows,
                color=color,
                marker=marker,
                s=22,
                edgecolor="white",
                linewidth=0.6,
                zorder=3,
                label=label,
            )
        axis.set_title(title, fontsize=8, loc="left", color=TEXT)
        axis.set_xlabel(f"g CO$_2$e per MJ ({basis})")
        axis.grid(axis="y", visible=False)
        axis.set_xlim(left=0)
    axes[0].set_yticks(y, labels)
    axes[0].legend(loc="upper right", fontsize=7)
    save(figure, path)


def plot_scenarios(grid: pd.DataFrame, mc: pd.DataFrame, path: Path, pathway: str = "bau") -> None:
    """Key figure 2: change in import intensity vs 2024 for the lowest and highest feasible mix.

    Bars span the lowest to the highest intensity mix (headline); dots and whiskers show the
    lowest mix with its 5-95% Monte Carlo range, paired with each draw's own 2024 baseline.
    """
    apply_style()
    figure, axes = plt.subplots(1, 2, figsize=(6.6, 2.8))
    figure.subplots_adjust(wspace=0.3)
    for axis, gwp, title in ((axes[0], "gwp100", "GWP100"), (axes[1], "gwp20", "GWP20")):
        rows = grid[grid["gwp"].eq(gwp) & grid["pathway"].eq(pathway)].reset_index(drop=True)
        draws = mc[mc["gwp"].eq(gwp)]
        axis.axhline(0, color=TEXT_SECONDARY, lw=1, ls="--")
        axis.text(
            len(rows) - 0.45,
            0,
            "2024 level",
            ha="right",
            va="bottom",
            fontsize=6.5,
            color=TEXT_SECONDARY,
        )
        labels = []
        for x, row in rows.iterrows():
            base = row["baseline_2024"]
            axis.vlines(
                x,
                row["min_intensity"] - base,
                row["max_intensity"] - base,
                color=SERIES[1],
                lw=6,
                alpha=0.35,
                label="Lowest to highest feasible mix" if x == 0 else None,
            )
            sub = draws[draws["scenario"].eq(row["scenario"]) & draws["year"].eq(row["year"])]
            low, high = sub["min_minus_baseline"].quantile([0.05, 0.95])
            axis.vlines(x, low, high, color=SERIES[0], lw=1.4)
            axis.scatter(
                x,
                row["min_intensity"] - base,
                color=SERIES[0],
                s=22,
                zorder=3,
                edgecolor="white",
                linewidth=0.6,
                label="Lowest-intensity mix (5-95%)" if x == 0 else None,
            )
            labels.append(f"{row['scenario'][:2]}\n{row['year']}")
        axis.set_xticks(range(len(rows)), labels)
        axis.set_xlim(-0.6, len(rows) - 0.4)
        axis.set_title(title, fontsize=8, loc="left", color=TEXT)
        axis.grid(axis="x", visible=False)
    axes[0].set_ylabel("Change vs 2024 (g CO$_2$e per MJ)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.subplots_adjust(bottom=0.26)
    figure.legend(handles, labels, loc="lower center", ncol=2, fontsize=6.5, frameon=False)
    save(figure, path)


def plot_tornado(table: pd.DataFrame, central: float, path: Path) -> None:
    """Tornado: change in the S2 2030 lowest achievable intensity for each sensitivity case."""
    apply_style()
    plt.rcParams.update({"font.size": 9})
    data = table.dropna(subset=["delta_min"]).iloc[::-1]
    figure, axis = plt.subplots(figsize=(4.2, 0.26 * len(data) + 1.0))
    colors = [SERIES[7] if d > 0 else SERIES[0] for d in data["delta_min"]]
    axis.barh(range(len(data)), data["delta_min"], color=colors, height=0.6)
    axis.axvline(0, color=TEXT_SECONDARY, lw=0.8)
    axis.set_yticks(range(len(data)), data["case"])
    axis.set_xlabel(f"Change vs central {central:.2f} g CO$_2$e/MJ")
    axis.grid(axis="y", visible=False)
    infeasible = table[~table["feasible"].astype(bool)]["case"].tolist()
    if infeasible:
        axis.set_title(
            "Infeasible: " + "; ".join(infeasible), fontsize=7, loc="left", color=TEXT_SECONDARY
        )
    save(figure, path)
