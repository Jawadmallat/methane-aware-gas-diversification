"""Decarbonisation levers: each recommendation sized from a model result, in Mt CO2e per year.

Intensity differences (g CO2e/MJ) are converted with the 2030 import energy. Monetary
values use illustrative carbon values, not a market price forecast.
"""

import numpy as np
import pandas as pd

import scenario_analysis
import scenarios as sc

GCV_MJ_PER_M3 = 38.5  # common calorific value used by the LP (volume weighting)
CARBON_VALUES_EUR = (50, 80, 100)  # illustrative EUR per t CO2e


def mt_per_year(delta_g_per_mj: float, volume_bcm: float) -> float:
    """Convert an intensity difference to Mt CO2e per year for an import volume."""
    return delta_g_per_mj * volume_bcm * GCV_MJ_PER_M3 / 1000


def prorata_intensity(supply, components, pathway, year, gwp, demand) -> float:
    """Intensity of a mix proportional to availability (no methane criterion in procurement)."""
    table = supply.merge(
        scenario_analysis.with_intensity(components, pathway, year, gwp), on=["iso3", "mode"]
    ).dropna(subset=["di"])
    if table["available_bcm"].sum() < demand:
        return np.nan
    weights = table["available_bcm"] / table["available_bcm"].sum()
    return float((weights * table["di"]).sum())


def us_rule_effect(mix: pd.DataFrame, components: pd.DataFrame, year: int, gwp: str) -> float:
    """Portfolio intensity change if US upstream methane fell 30% (US share x DI change)."""
    us = components[components["iso3"].eq("USA")]
    if us.empty:
        return 0.0
    before = scenario_analysis.with_intensity(us, "bau", year, gwp)["di"].iloc[0]
    after = scenario_analysis.with_intensity(us, "pledge", year, gwp)["di"].iloc[0]
    share = mix.loc[mix["iso3"].eq("USA"), "share"].sum()
    return float(share * (after - before))


def lever_table(eu_base, pipeline, components, grid, split, year=2030, gwp="gwp100"):
    """Rows: lever, intensity effect (g/MJ), Mt CO2e per year, and the result it comes from."""
    scenario = sc.SCENARIOS[1]
    supply = sc.availability(scenario, year, eu_base, pipeline, "central")
    demand = sc.demand(year, eu_base["bcm"].sum())
    select = grid["scenario"].eq(scenario.name) & grid["year"].eq(year) & grid["gwp"].eq(gwp)
    bau = grid[select & grid["pathway"].eq("bau")].iloc[0]
    pledge = grid[select & grid["pathway"].eq("pledge")].iloc[0]
    later = grid["scenario"].eq(scenario.name) & grid["year"].eq(2035) & grid["gwp"].eq(gwp)
    mr_2035 = grid[later & grid["pathway"].eq("eu_mr")].iloc[0]
    bau_2035 = grid[later & grid["pathway"].eq("bau")].iloc[0]
    prorata = prorata_intensity(supply, components, "bau", year, gwp, demand)
    best = scenario_analysis.solve_case(supply, components, "bau", year, gwp, demand)
    cap30 = scenario_analysis.solve_case(
        supply, components, "bau", year, gwp, demand, cap=0.30
    ).get("intensity", np.nan)
    epistemic = split[split["year"].eq(year) & split["gwp"].eq(gwp)].iloc[0]
    rows = [
        (
            "Methane criterion in procurement (lowest-intensity mix vs pro-rata mix)",
            best["intensity"] - prorata,
            "scenario_results.csv: S2 2030 BAU min; pro-rata mix",
        ),
        (
            "Avoiding the worst feasible mix (lowest vs highest)",
            bau["min_intensity"] - bau["max_intensity"],
            "scenario_results.csv: S2 2030 BAU",
        ),
        (
            "Supplier abatement at pledge level (-30% upstream methane), lowest mix",
            pledge["min_intensity"] - bau["min_intensity"],
            "scenario_results.csv: S2 2030",
        ),
        (
            "EU-MR-style intensity cap in force by 2035, lowest mix",
            mr_2035["min_intensity"] - bau_2035["min_intensity"],
            "scenario_results.csv: S2 2035",
        ),
        (
            "US methane rules cut US upstream methane by 30%",
            us_rule_effect(best["mix"], components, year, gwp),
            "scenario_min_mix.csv: US share",
        ),
        (
            "Tighter diversification (country cap 30% instead of 40%)",
            cap30 - bau["min_intensity"],
            "share_cap_frontier.csv",
        ),
        (
            "Measurement uncertainty (5-95% width of lowest mix, reducible by MRV)",
            epistemic["epistemic_width_mean"],
            "uncertainty_split.csv",
        ),
    ]
    table = pd.DataFrame(rows, columns=["lever", "intensity_change_g_per_mj", "source"])
    table["mt_co2e_per_year"] = table["intensity_change_g_per_mj"].apply(
        lambda d: mt_per_year(d, demand)
    )
    for value in CARBON_VALUES_EUR:
        table[f"eur_m_at_{value}"] = table["mt_co2e_per_year"] * value
    table.insert(1, "gwp", gwp)
    table.insert(2, "year", year)
    return table


def footprint_table(grid: pd.DataFrame, eu_base: pd.DataFrame) -> pd.DataFrame:
    """Absolute import footprints (Mt CO2e/yr): 2024 baseline and 2030/2035 lowest and highest."""
    rows = []
    base_bcm = eu_base["bcm"].sum()
    for (scenario, year, pathway, gwp), row in grid.set_index(
        ["scenario", "year", "pathway", "gwp"]
    ).iterrows():
        demand = sc.demand(year, base_bcm)
        rows.append(
            {
                "scenario": scenario,
                "year": year,
                "pathway": pathway,
                "gwp": gwp,
                "baseline_2024_mt": mt_per_year(row["baseline_2024"], base_bcm),
                "lowest_mix_mt": mt_per_year(row["min_intensity"], demand),
                "highest_mix_mt": mt_per_year(row["max_intensity"], demand),
            }
        )
    return pd.DataFrame(rows)
