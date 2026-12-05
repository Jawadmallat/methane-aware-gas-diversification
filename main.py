"""Run the full analysis and reproduce every table and figure in outputs/."""

import argparse
from pathlib import Path

import pandas as pd

import config
import data_audit
import data_download
import data_processing
import intensity
import levers
import portfolio
import reporting
import routes
import scenario_analysis
import scenarios
import supply_projection
import transport
import uncertainty
import visualization


def parse_args() -> argparse.Namespace:
    """Read command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Download open datasets again instead of using the stored snapshots.",
    )
    parser.add_argument(
        "--manual-folder",
        type=Path,
        default=None,
        help="Folder with hand-downloaded GEM, IEA and EI files to import (subfolders searched).",
    )
    return parser.parse_args()


def run_audit(year: int) -> None:
    """Write the data-quality tables and the source-comparison figure."""
    tables = {
        "eu_import_reconciliation": data_audit.eu_reconciliation(year),
        "us_eu_lng_crosscheck": data_audit.us_eu_lng_crosscheck(range(2019, 2026)),
        "eu_import_trend": data_audit.eu_import_trend(range(2015, year + 1)),
        "source_comparison": data_audit.source_comparison(year),
        "emission_source_coverage": data_audit.coverage(year),
        "climate_trace_carried_forward": data_audit.climate_trace_carried_forward(),
        "goget_coverage": data_audit.goget_coverage(year),
        "goget_new_fields": data_audit.goget_new_fields(),
        "lng_capacity_crosscheck": data_audit.lng_capacity_crosscheck(),
        "hormuz_lng_share": data_audit.hormuz_lng_share(),
        "dataset_quality_notes": data_audit.dataset_notes(),
    }
    for name, table in tables.items():
        table.to_csv(config.TABLES / f"{name}.csv", index=False)
    visualization.plot_source_comparison(
        tables["source_comparison"], config.FIGURES / "source_comparison"
    )


def run_intensity(year: int, eu_suppliers: list[str]) -> pd.DataFrame:
    """Compute upstream intensities by source, their summary and rank agreement."""
    members = intensity.source_members(year, iea=data_processing.iea_methane())
    members.to_csv(config.TABLES / "upstream_intensity_members.csv", index=False)
    intensity.summary(members).to_csv(config.TABLES / "upstream_intensity_summary.csv", index=False)
    intensity.rank_agreement(members, eu_suppliers).to_csv(
        config.TABLES / "rank_agreement.csv", index=False
    )
    return members


def transport_parameters() -> pd.DataFrame | None:
    """Return the transport parameters, or None (with a status table) if any are missing."""
    params = transport.load_parameters()
    missing = transport.missing_parameters(params)
    status = pd.DataFrame({"missing_parameter": missing})
    status.to_csv(config.TABLES / "transport_missing_parameters.csv", index=False)
    if missing:
        print(f"  transport parameters pending ({len(missing)} missing): upstream-only results")
        return None
    return params


def run_supplier_intensity(
    year: int, members: pd.DataFrame, params: pd.DataFrame | None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Supplier intensity (delivered if parameters exist, else upstream) with 5-95% bands."""
    suppliers = data_processing.eu_supplier_shares(year)[["iso3", "mode"]]
    draws = transport.delivered_draws(suppliers, members, params, intensity.ENSEMBLE)
    top = transport.headline(suppliers, intensity.headline_upstream(members), params)
    summary = transport.summarise(draws, top)
    summary.insert(2, "basis", "delivered" if params is not None else "upstream")
    names = data_processing.countries().set_index("iso3")["name"]
    summary.insert(1, "name", summary["iso3"].map(names))
    summary.to_csv(config.TABLES / "supplier_intensity.csv", index=False)
    if params is not None:
        transport.lca_benchmark_check(params, summary).to_csv(
            config.TABLES / "lca_benchmark_check.csv", index=False
        )
        routes.distance_checks().to_csv(config.TABLES / "sea_distance_checks.csv", index=False)
    return summary, draws


def us_import_shares(year: int) -> pd.DataFrame:
    """Return US imports by origin for one year, with energy from EIA heat content."""
    imports = data_processing.us_imports()
    rows = imports[imports["year"].eq(year)].groupby("iso3", as_index=False)["bcm"].sum()
    eia = data_processing.eia_international()
    canada = eia[eia["iso3"].eq("CAN") & eia["year"].eq(year)].iloc[0]
    rows["pj"] = rows["bcm"] * canada["gas_production_pj"] / canada["gas_production_bcm"]
    rows["share"] = rows["pj"] / rows["pj"].sum()
    return rows


def run_portfolio(year: int, members: pd.DataFrame, params: pd.DataFrame | None) -> pd.DataFrame:
    """Portfolio intensity and footprint for the EU (annual and monthly) and the US."""
    upstream = intensity.headline_upstream(members)
    basis = "delivered" if params is not None else "upstream"
    by_mode = {
        f"EU {year} annual": data_processing.eu_supplier_shares(year),
        f"EU {year} annual, undisclosed to Russia": data_processing.eu_supplier_shares(year, True),
    }
    by_origin = {
        f"EU {year} annual, by origin": data_processing.eu_origin_volumes_annual(year),
        f"EU {year} monthly, by origin": data_processing.eu_origin_volumes_monthly(year),
        f"EU {year + 1} monthly, by origin": data_processing.eu_origin_volumes_monthly(year + 1),
        f"EU {year + 2} Jan-Sep monthly, by origin": data_processing.eu_origin_volumes_monthly(
            year + 2, 9
        ),
        f"US {year + 1}": us_import_shares(year + 1),
    }
    rows, share_tables = [], []
    for label, shares in by_mode.items():
        draws = transport.delivered_draws(shares, members, params, intensity.ENSEMBLE)
        top = transport.headline(shares, upstream, params)
        rows.append(portfolio.summarise(label, basis, shares, draws, top))
        share_tables.append(shares.assign(portfolio=label))
    for label, shares in by_origin.items():
        shares = shares.assign(mode="any")
        draws = transport.delivered_draws(shares, members, None, intensity.ENSEMBLE)
        top = transport.headline(shares, upstream, None)
        rows.append(portfolio.summarise(label, "upstream", shares, draws, top))
        share_tables.append(shares.assign(portfolio=label))
    pd.concat(share_tables).to_csv(config.TABLES / "portfolio_shares.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(config.TABLES / "portfolio_intensity.csv", index=False)
    return table


def entered_decline_rate() -> float | None:
    """Return the IEA post-peak gas decline rate (fraction) once entered, else None."""
    params = transport.load_parameters()
    value = params["central"].get("decline_rate_post_peak_gas")
    return None if pd.isna(value) else value / 100


def run_projection(year: int) -> pd.DataFrame:
    """Back-test production models, then project EU pipeline supply to 2030 and 2035.

    The proposal's fixed-decline model (existing fields only) joins the back-test once the
    IEA decline rate has been entered.
    """
    eia = data_processing.eia_international()
    producers = eia[eia["year"].eq(2011) & eia["gas_production_bcm"].ge(10)]
    countries = [c for c in producers["iso3"] if c != "WLD"]
    rate = entered_decline_rate()
    models = supply_projection.TREND_MODELS + (("decline",) if rate is not None else ())
    early = supply_projection.backtest(countries, supply_projection.EARLY, models, rate)
    late = supply_projection.backtest(countries, supply_projection.LATE, models, rate)
    metrics = supply_projection.evaluate(late, supply_projection.error_quantiles(early))
    metrics.to_csv(config.TABLES / "backtest_metrics.csv", index=False)
    late.to_csv(config.TABLES / "backtest_forecasts.csv", index=False)
    chosen = supply_projection.select_model(metrics)
    quantiles = supply_projection.error_quantiles(pd.concat([early, late]))
    quantiles.to_csv(config.TABLES / "forecast_error_quantiles.csv", index=False)
    shares = data_processing.eu_supplier_shares(year)
    pipeline = shares[shares["mode"].eq("pipeline") & ~shares["iso3"].eq("RUS")]
    flows = pipeline.set_index("iso3")["bcm"]
    last = int(eia["year"].max())
    projections = pd.concat(
        supply_projection.project(
            iso3,
            chosen,
            range(last - 9, last + 1),
            list(config.PROJECTION_YEARS),
            quantiles,
            column,
        )
        for iso3 in flows.index
        for column in ("gas_production_bcm", "gas_consumption_bcm")
    )
    projections.to_csv(config.TABLES / "production_projections.csv", index=False)
    cap = data_processing.eu_historical_max("pipeline", range(2015, year + 1))
    availability = supply_projection.pipeline_availability(flows, cap, projections, year)
    availability.to_csv(config.TABLES / "pipeline_availability.csv", index=False)
    print(f"  selected production model: {chosen}")
    return availability


def run_scenarios(
    year: int, members: pd.DataFrame, params: pd.DataFrame | None, pipeline: pd.DataFrame
) -> dict:
    """Scenario grid (headline and Monte Carlo), share-cap frontier and sensitivities."""
    eu_base = data_processing.eu_supplier_shares(year)
    universe = scenario_analysis.supplier_universe(eu_base)
    components = transport.headline(universe, intensity.headline_upstream(members), params)
    grid, mixes = scenario_analysis.headline_grid(eu_base, pipeline, components)
    grid.to_csv(config.TABLES / "scenario_results.csv", index=False)
    mixes.to_csv(config.TABLES / "scenario_min_mix.csv", index=False)
    n_draws = 300
    draws = transport.delivered_draws(universe, members, params, intensity.ENSEMBLE, n=n_draws)
    mc = scenario_analysis.monte_carlo_grid(eu_base, pipeline, draws, n_draws)
    mc.to_csv(config.TABLES / "scenario_monte_carlo_draws.csv", index=False)
    scenario_analysis.summarise_monte_carlo(mc).to_csv(
        config.TABLES / "scenario_monte_carlo.csv", index=False
    )
    frontier = scenario_analysis.frontier(
        eu_base, pipeline, components, scenarios.SCENARIOS[1], 2030
    )
    frontier.to_csv(config.TABLES / "share_cap_frontier.csv", index=False)
    sensitivity = scenario_analysis.sensitivities(eu_base, pipeline, components, 2030)
    sensitivity.to_csv(config.TABLES / "scenario_sensitivities.csv", index=False)
    return {
        "grid": grid,
        "mc": mc,
        "sensitivity": sensitivity,
        "eu_base": eu_base,
        "components": components,
        "frontier": frontier,
    }


def run_uncertainty(
    members, params, pipeline, supplier_summary, supplier_draws, results: dict
) -> None:
    """Rank stability, single-source cases, tornado, uncertainty split and key figures."""
    basis = "delivered" if params is not None else "upstream only"
    uncertainty.rank_stability(supplier_draws).to_csv(
        config.TABLES / "rank_stability.csv", index=False
    )
    sources = uncertainty.single_source_cases(members, params, results["eu_base"], pipeline)
    sources.to_csv(config.TABLES / "single_source_cases.csv", index=False)
    tornado = uncertainty.tornado(results["sensitivity"], sources)
    tornado.to_csv(config.TABLES / "tornado_s2_2030.csv", index=False)
    split = uncertainty.uncertainty_split(results["grid"], results["mc"])
    split.to_csv(config.TABLES / "uncertainty_split.csv", index=False)
    results["split"] = split
    visualization.plot_supplier_intensity(
        supplier_summary, config.FIGURES / "supplier_intensity", basis
    )
    visualization.plot_scenarios(results["grid"], results["mc"], config.FIGURES / "scenarios")
    central = results["sensitivity"].query("case == 'central'")["min_intensity"].item()
    visualization.plot_tornado(tornado, central, config.FIGURES / "tornado_s2_2030")


def run_levers(pipeline: pd.DataFrame, results: dict) -> None:
    """Size each decarbonisation lever in Mt CO2e per year and write the footprint table."""
    for gwp in ("gwp100", "gwp20"):
        table = levers.lever_table(
            results["eu_base"],
            pipeline,
            results["components"],
            results["grid"],
            results["split"],
            gwp=gwp,
        )
        table.to_csv(config.TABLES / f"levers_{gwp}.csv", index=False)
    abatement = levers.no_net_cost_abatement()
    if abatement is not None:
        abatement.to_csv(config.TABLES / "iea_no_net_cost_abatement.csv", index=False)
    levers.footprint_table(results["grid"], results["eu_base"]).to_csv(
        config.TABLES / "import_footprints.csv", index=False
    )


def main() -> None:
    """Run each analysis stage in order."""
    args = parse_args()
    for folder in (config.FIGURES, config.TABLES):
        folder.mkdir(parents=True, exist_ok=True)
    if args.refresh:
        print("Downloading open datasets")
        data_download.run_all()
    if args.manual_folder is not None:
        print("Importing hand-downloaded files")
        for item in data_download.import_manual(args.manual_folder):
            print(f"  missing manual file: {item}")
        data_processing.write_derived()
    print("Auditing data")
    run_audit(config.BASE_YEAR)
    print("Computing upstream intensities")
    eu_suppliers = data_processing.eu_supplier_shares(config.BASE_YEAR)["iso3"].unique().tolist()
    members = run_intensity(config.BASE_YEAR, eu_suppliers + ["CAN"])
    print("Computing delivered intensities")
    params = transport_parameters()
    supplier_summary, supplier_draws = run_supplier_intensity(config.BASE_YEAR, members, params)
    print("Computing portfolio intensities")
    run_portfolio(config.BASE_YEAR, members, params)
    print("Projecting supply")
    pipeline = run_projection(config.BASE_YEAR)
    print("Running scenarios")
    results = run_scenarios(config.BASE_YEAR, members, params, pipeline)
    print("Testing robustness")
    run_uncertainty(members, params, pipeline, supplier_summary, supplier_draws, results)
    print("Sizing levers")
    run_levers(pipeline, results)
    print("Writing numbers and figures for the paper and slides")
    reporting.write((config.REPO_ROOT / "paper", config.REPO_ROOT / "slides"))
    print(f"Done. Tables in {config.TABLES}, figures in {config.FIGURES}")


if __name__ == "__main__":
    main()
