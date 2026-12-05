"""Run the scenario grid: lowest and highest achievable import intensity vs the 2024 baseline.

Intensities are volume-weighted (common calorific value) so that the LP and the 2024
baseline are computed the same way.
"""

import numpy as np
import pandas as pd

import config
import optimization
import scenarios as sc
import transport

GWPS = {"gwp100": config.GWP100_CH4, "gwp20": config.GWP20_CH4}
SHARE_CAP = 0.40  # assumed maximum share of EU imports from one country
FRONTIER_CAPS = np.round(np.arange(0.25, 1.0001, 0.05), 2)


def supplier_universe(eu_base: pd.DataFrame) -> pd.DataFrame:
    """All supplier-mode pairs: 2024 EU suppliers plus Atlantic- or Suez-route LNG exporters."""
    new = pd.DataFrame({"iso3": sorted(sc.EUROPE_ROUTE_LNG), "mode": "lng"})
    return pd.concat([eu_base[["iso3", "mode"]], new]).drop_duplicates().reset_index(drop=True)


def with_intensity(components: pd.DataFrame, pathway: str, year: int, gwp: str) -> pd.DataFrame:
    """Return iso3, mode and DI (g CO2e/MJ) after applying an intensity pathway."""
    adjusted = transport.add_delivered(sc.apply_pathway(components, pathway, year))
    return adjusted[["iso3", "mode", f"di_{gwp}"]].rename(columns={f"di_{gwp}": "di"})


def baseline_intensity(eu_base: pd.DataFrame, components: pd.DataFrame, gwp: str) -> float:
    """2024 import intensity (volume-weighted) with current intensities."""
    table = eu_base.merge(
        with_intensity(components, "bau", config.BASE_YEAR, gwp), on=["iso3", "mode"]
    ).dropna(subset=["di"])
    return float((table["bcm"] * table["di"]).sum() / table["bcm"].sum())


def solve_case(supply, components, pathway, year, gwp, demand, cap=SHARE_CAP, maximise=False):
    """Solve one LP case with pathway-adjusted intensities."""
    table = supply.merge(with_intensity(components, pathway, year, gwp), on=["iso3", "mode"])
    return optimization.solve(table, "di", demand, cap, maximise)


def headline_grid(eu_base, pipeline, components) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Min and max intensity per scenario, year, pathway and GWP, with the min-intensity mix."""
    base_bcm = eu_base["bcm"].sum()
    rows, mixes = [], []
    for scenario in sc.SCENARIOS:
        for year in config.PROJECTION_YEARS:
            supply = sc.availability(scenario, year, eu_base, pipeline, "central")
            demand = sc.demand(year, base_bcm)
            for pathway in sc.PATHWAYS:
                for gwp in GWPS:
                    low = solve_case(supply, components, pathway, year, gwp, demand)
                    high = solve_case(supply, components, pathway, year, gwp, demand, maximise=True)
                    baseline = baseline_intensity(eu_base, components, gwp)
                    row = {
                        "scenario": scenario.name,
                        "year": year,
                        "pathway": pathway,
                        "gwp": gwp,
                        "demand_bcm": demand,
                        "baseline_2024": baseline,
                        "feasible": low["feasible"],
                        "shortfall_bcm": low["shortfall_bcm"],
                        "min_intensity": low.get("intensity", np.nan),
                        "max_intensity": high.get("intensity", np.nan),
                        "hhi_at_min": low.get("hhi", np.nan),
                    }
                    row["min_minus_baseline"] = row["min_intensity"] - baseline
                    rows.append(row)
                    if low["feasible"] and gwp == "gwp100":
                        mixes.append(
                            low["mix"].assign(scenario=scenario.name, year=year, pathway=pathway)
                        )
    return pd.DataFrame(rows), pd.concat(mixes, ignore_index=True)


def monte_carlo_grid(eu_base, pipeline, draws: pd.DataFrame, n_draws: int) -> pd.DataFrame:
    """Per Monte Carlo draw: min intensity vs that draw's 2024 baseline (BAU pathway)."""
    base_bcm = eu_base["bcm"].sum()
    rows = []
    for scenario in sc.SCENARIOS:
        for year in config.PROJECTION_YEARS:
            supply = sc.availability(scenario, year, eu_base, pipeline, "central")
            demand = sc.demand(year, base_bcm)
            for draw in range(n_draws):
                components = draws[draws["draw"].eq(draw)]
                for gwp in GWPS:
                    low = solve_case(supply, components, "bau", year, gwp, demand)
                    baseline = baseline_intensity(eu_base, components, gwp)
                    rows.append(
                        {
                            "scenario": scenario.name,
                            "year": year,
                            "gwp": gwp,
                            "draw": draw,
                            "baseline_2024": baseline,
                            "min_intensity": low.get("intensity", np.nan),
                        }
                    )
    table = pd.DataFrame(rows)
    table["min_minus_baseline"] = table["min_intensity"] - table["baseline_2024"]
    return table


def summarise_monte_carlo(table: pd.DataFrame) -> pd.DataFrame:
    """5th, 50th and 95th percentiles and the share of draws that stay below the baseline."""
    grouped = table.groupby(["scenario", "year", "gwp"])
    out = grouped["min_minus_baseline"].quantile([0.05, 0.5, 0.95]).unstack()
    out.columns = ["diff_p05", "diff_p50", "diff_p95"]
    out["share_below_baseline"] = grouped["min_minus_baseline"].apply(lambda s: (s <= 0).mean())
    out["share_feasible"] = grouped["min_intensity"].apply(lambda s: s.notna().mean())
    return out.reset_index()


def frontier(eu_base, pipeline, components, scenario, year, gwp="gwp100") -> pd.DataFrame:
    """Lowest achievable intensity as the country share cap tightens (diversification cost)."""
    supply = sc.availability(scenario, year, eu_base, pipeline, "central")
    demand = sc.demand(year, eu_base["bcm"].sum())
    rows = []
    for cap in FRONTIER_CAPS:
        result = solve_case(supply, components, "bau", year, gwp, demand, cap=float(cap))
        rows.append(
            {
                "share_cap": cap,
                "feasible": result["feasible"],
                "min_intensity": result.get("intensity", np.nan),
                "hhi": result.get("hhi", np.nan),
            }
        )
    return pd.DataFrame(rows)


def sensitivities(eu_base, pipeline, components, year: int, gwp: str = "gwp100") -> pd.DataFrame:
    """One-at-a-time changes to the S2 case: supply band, demand, capture share, share cap."""
    scenario = sc.SCENARIOS[1]
    base_bcm = eu_base["bcm"].sum()
    cases = {
        "central": (scenario, "central", sc.demand(year, base_bcm), SHARE_CAP),
        "pipeline supply low (80% band)": (scenario, "low80", sc.demand(year, base_bcm), SHARE_CAP),
        "pipeline supply high (80% band)": (
            scenario,
            "high80",
            sc.demand(year, base_bcm),
            SHARE_CAP,
        ),
        "demand flat at 2024": (
            scenario,
            "central",
            sc.demand(year, base_bcm, flat=True),
            SHARE_CAP,
        ),
        "capture share 0.3": (
            sc.Scenario("kappa 0.3", False, 0.3),
            "central",
            sc.demand(year, base_bcm),
            SHARE_CAP,
        ),
        "capture share 0.7": (
            sc.Scenario("kappa 0.7", False, 0.7),
            "central",
            sc.demand(year, base_bcm),
            SHARE_CAP,
        ),
        "share cap 0.30": (scenario, "central", sc.demand(year, base_bcm), 0.30),
        "share cap 0.60": (scenario, "central", sc.demand(year, base_bcm), 0.60),
        "no Mozambique expansion": (scenario, "central", sc.demand(year, base_bcm), SHARE_CAP),
    }
    rows = []
    for label, (case, band, demand, cap) in cases.items():
        supply = sc.availability(case, year, eu_base, pipeline, band)
        if label == "no Mozambique expansion":
            supply = supply[~supply["iso3"].eq("MOZ")]
        result = solve_case(supply, components, "bau", year, gwp, demand, cap=cap)
        rows.append(
            {
                "case": label,
                "year": year,
                "gwp": gwp,
                "feasible": result["feasible"],
                "shortfall_bcm": result["shortfall_bcm"],
                "min_intensity": result.get("intensity", np.nan),
                "baseline_2024": baseline_intensity(eu_base, components, gwp),
            }
        )
    return pd.DataFrame(rows)
