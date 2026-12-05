"""Decarbonisation levers: each recommendation sized from a model result, in Mt CO2e per year.

Intensity differences (g CO2e/MJ) are converted with the 2030 import energy. Monetary
values use illustrative carbon values, not a market price forecast.
"""

import numpy as np
import pandas as pd

import data_processing as dp
import scenario_analysis
import scenarios as sc
import transport

GCV_MJ_PER_M3 = 38.5  # common calorific value used by the LP (volume weighting)
CARBON_VALUES_EUR = (50, 80, 100)  # illustrative EUR per t CO2e


def mt_per_year(delta_g_per_mj: float, volume_bcm: float) -> float:
    """Convert an intensity difference to Mt CO2e per year for an import volume."""
    return delta_g_per_mj * volume_bcm * GCV_MJ_PER_M3 / 1000


def prorata_mix(supply, components, pathway, year, gwp, demand) -> pd.DataFrame | None:
    """Mix proportional to availability (no methane criterion), with shares and DI.

    Returns None if available supply cannot meet demand.
    """
    table = supply.merge(
        scenario_analysis.with_intensity(components, pathway, year, gwp), on=["iso3", "mode"]
    ).dropna(subset=["di"])
    if table["available_bcm"].sum() < demand:
        return None
    table["share"] = table["available_bcm"] / table["available_bcm"].sum()
    return table[["iso3", "mode", "share", "di"]]


def prorata_intensity(supply, components, pathway, year, gwp, demand) -> float:
    """Intensity of a mix proportional to availability (no methane criterion in procurement)."""
    mix = prorata_mix(supply, components, pathway, year, gwp, demand)
    return np.nan if mix is None else float((mix["share"] * mix["di"]).sum())


def base_mix(eu_base: pd.DataFrame, components: pd.DataFrame) -> pd.DataFrame:
    """The observed 2024 EU import mix (volume shares over suppliers with an intensity)."""
    table = eu_base.merge(components[["iso3", "mode"]], on=["iso3", "mode"])
    return table.assign(share=table["bcm"] / table["bcm"].sum())[["iso3", "mode", "share"]]


def us_rule_effect(mix: pd.DataFrame, components: pd.DataFrame, year: int, gwp: str) -> float:
    """Portfolio intensity change if US upstream methane fell 30% (US share x DI change)."""
    us = components[components["iso3"].eq("USA")]
    if us.empty:
        return 0.0
    before = scenario_analysis.with_intensity(us, "bau", year, gwp)["di"].iloc[0]
    after = scenario_analysis.with_intensity(us, "pledge", year, gwp)["di"].iloc[0]
    share = mix.loc[mix["iso3"].eq("USA"), "share"].sum()
    return float(share * (after - before))


def no_net_cost_abatement() -> pd.DataFrame | None:
    """IEA upstream gas methane abatable at no net cost, by country (kt and share).

    Satellite-detected emitters are allocated to gas by the same gas share as their
    emissions. Returns None without the IEA files.
    """
    methane, abatement = dp.iea_methane(), dp.iea_abatement()
    if methane is None or abatement is None:
        return None
    upstream = abatement[abatement["segment"].eq("upstream")]
    saved = upstream.pivot_table(
        index="iso3", columns="fuel", values="no_net_cost_kt", aggfunc="sum", fill_value=0.0
    )
    table = methane.set_index("iso3")[["ch4_kt", "gas_share_upstream"]]
    table = table.join(saved[["gas", "satellite"]], how="left").fillna(0.0)
    table["no_net_cost_kt"] = table["gas"] + table["satellite"] * table["gas_share_upstream"]
    table["share"] = (table["no_net_cost_kt"] / table["ch4_kt"]).where(table["ch4_kt"].gt(0))
    table["share"] = table["share"].clip(upper=1.0)
    return table[["ch4_kt", "no_net_cost_kt", "share"]].reset_index()


def abatement_effect(mix: pd.DataFrame, components: pd.DataFrame, shares: pd.Series, gwp: str):
    """Portfolio intensity change if each supplier cut upstream methane by its abatable share."""
    after = components.copy()
    after["up_ch4"] = after["up_ch4"] * (1 - after["iso3"].map(shares).fillna(0.0))
    change = (
        transport.add_delivered(after)[f"di_{gwp}"]
        - transport.add_delivered(components)[f"di_{gwp}"]
    )
    table = components[["iso3", "mode"]].assign(change=change.to_numpy())
    merged = mix.merge(table, on=["iso3", "mode"])
    return float((merged["share"] * merged["change"]).sum())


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
    abatement = no_net_cost_abatement()
    abatable = None if abatement is None else abatement.set_index("iso3")["share"]
    pledge_cut = pd.Series(1 - sc.PLEDGE_FACTOR, index=components["iso3"].unique())
    other_mixes = {
        "2024 mix": base_mix(eu_base, components),
        "pro-rata 2030 mix": prorata_mix(supply, components, "bau", year, gwp, demand),
    }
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
            "Supplier abatement at no net cost (IEA 2025 measures), lowest mix",
            abatement_effect(best["mix"], components, abatable, gwp)
            if abatable is not None
            else np.nan,
            "iea_no_net_cost_abatement.csv; scenario_min_mix.csv",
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
    for label, mix in other_mixes.items():
        rows.append(
            (
                f"Supplier abatement at no net cost (IEA 2025 measures), {label}",
                abatement_effect(mix, components, abatable, gwp)
                if abatable is not None and mix is not None
                else np.nan,
                "iea_no_net_cost_abatement.csv; fixed mix, 2030 volume",
            )
        )
        rows.append(
            (
                f"Supplier abatement at pledge level (-30% upstream methane), {label}",
                abatement_effect(mix, components, pledge_cut, gwp) if mix is not None else np.nan,
                "fixed mix, 2030 volume",
            )
        )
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
