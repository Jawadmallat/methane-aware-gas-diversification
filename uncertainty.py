"""Robustness of rankings and scenario results: rank stability, source choice, tornado, split."""

import numpy as np
import pandas as pd

import intensity
import scenario_analysis
import scenarios as sc
import transport

SOURCE_LABELS = {
    "iea": "IEA only",
    "edgar": "EDGAR only",
    "climate_trace": "Climate TRACE only",
    "satellite_2019": "satellite (2019) where informative",
}


def rank_stability(draws: pd.DataFrame, column: str = "di_gwp100", top_k: int = 3) -> pd.DataFrame:
    """Rank of every supplier-mode in each draw (1 = lowest intensity) and its spread."""
    table = draws.dropna(subset=[column]).copy()
    table["rank"] = table.groupby("draw")[column].rank(method="min")
    grouped = table.groupby(["iso3", "mode"])["rank"]
    out = pd.DataFrame(
        {
            "rank_median": grouped.median(),
            "rank_p05": grouped.quantile(0.05),
            "rank_p95": grouped.quantile(0.95),
            f"prob_top{top_k}": grouped.apply(lambda r: (r <= top_k).mean()),
        }
    )
    return out.reset_index().sort_values("rank_median").reset_index(drop=True)


def upstream_for_source(members: pd.DataFrame, source: str) -> pd.DataFrame:
    """Upstream CH4/CO2 per country from one source, falling back to the median elsewhere."""
    median = intensity.headline_upstream(members, headline="none").set_index("iso3")
    rows = members[members["source"].eq(source)].set_index("iso3")
    median.loc[rows.index.intersection(median.index), "ch4_g_per_mj"] = rows["ch4_g_per_mj"]
    return median.reset_index()


def single_source_cases(members, params, eu_base, pipeline, year=2030, gwp="gwp100"):
    """S2 minimum intensity and 2024 baseline when each emission source is used alone."""
    universe = scenario_analysis.supplier_universe(eu_base)
    scenario = sc.SCENARIOS[1]
    supply = sc.availability(scenario, year, eu_base, pipeline, "central")
    demand = sc.demand(year, eu_base["bcm"].sum())
    rows = []
    for source in intensity.ENSEMBLE:
        if source not in set(members["source"]):
            continue
        components = transport.headline(universe, upstream_for_source(members, source), params)
        result = scenario_analysis.solve_case(supply, components, "bau", year, gwp, demand)
        rows.append(
            {
                "case": f"emission source: {SOURCE_LABELS[source]}",
                "min_intensity": result.get("intensity", np.nan),
                "baseline_2024": scenario_analysis.baseline_intensity(eu_base, components, gwp),
                "feasible": result["feasible"],
            }
        )
    return pd.DataFrame(rows)


def tornado(sensitivities: pd.DataFrame, sources: pd.DataFrame) -> pd.DataFrame:
    """Change in the S2 2030 minimum intensity and in its gap to the baseline, per case."""
    central = sensitivities.loc[sensitivities["case"].eq("central")].iloc[0]
    table = pd.concat([sensitivities, sources], ignore_index=True)
    table = table[table["case"].ne("central")].copy()
    table["delta_min"] = table["min_intensity"] - central["min_intensity"]
    table["gap_to_baseline"] = table["min_intensity"] - table["baseline_2024"]
    table["central_gap"] = central["min_intensity"] - central["baseline_2024"]
    return table.sort_values("delta_min", key=np.abs, ascending=False).reset_index(drop=True)


def uncertainty_split(grid: pd.DataFrame, mc: pd.DataFrame) -> pd.DataFrame:
    """Compare epistemic spread (draws within a scenario) with scenario spread (across S1-S3)."""
    rows = []
    for (year, gwp), group in mc.groupby(["year", "gwp"]):
        widths = group.groupby("scenario")["min_intensity"].quantile([0.05, 0.95]).unstack()
        same = grid["year"].eq(year) & grid["gwp"].eq(gwp)
        heads = grid[same & grid["pathway"].eq("bau")]
        s2 = grid[same & grid["scenario"].eq(sc.SCENARIOS[1].name)]
        s2_bau = s2[s2["pathway"].eq("bau")].iloc[0]
        rows.append(
            {
                "year": year,
                "gwp": gwp,
                "epistemic_width_mean": (widths[0.95] - widths[0.05]).mean(),
                "scenario_range": heads["min_intensity"].max() - heads["min_intensity"].min(),
                "procurement_range_s2": s2_bau["max_intensity"] - s2_bau["min_intensity"],
                "pathway_range_s2": s2["min_intensity"].max() - s2["min_intensity"].min(),
            }
        )
    return pd.DataFrame(rows)
