"""Write the numbers and tables used in the paper and slides, straight from outputs/tables.

Every number quoted in the LaTeX sources comes from numbers.tex, so the documents always
match the latest run of main.py.
"""

import shutil
from pathlib import Path

import pandas as pd

import config
import scenarios as sc

S2 = sc.SCENARIOS[1].name
FIGURES_FOR_DOCUMENTS = ("supplier_intensity", "scenarios", "tornado_s2_2030", "source_comparison")


def table(name: str) -> pd.DataFrame:
    """Read one output table."""
    return pd.read_csv(config.TABLES / f"{name}.csv")


def fmt(value: float, digits: int = 1) -> str:
    """Format a number for LaTeX (thousands separator, minus sign)."""
    if pd.isna(value):
        return "n/a"
    text = f"{value:,.{digits}f}".replace(",", "{,}")
    return text.replace("-", "$-$") if text.startswith("-") else text


def pct(value: float, digits: int = 0) -> str:
    """Format a fraction as a LaTeX percentage."""
    return fmt(100 * value, digits) + r"\%"


def collect() -> dict[str, str]:
    """Gather the headline numbers by macro name."""
    n = {}
    rec = table("eu_import_reconciliation").set_index("partner_type")["bcm"]
    n["EUReportedImports"] = fmt(rec.sum())
    n["EUNamedImports"] = fmt(rec["origin"])
    n["EUIntraImports"] = fmt(rec["intra_eu"])
    n["EUUnspecifiedImports"] = fmt(rec["unspecified"])
    trend = table("eu_import_trend").set_index("year")["named_imports_bcm"]
    n["ImportsPeakYear"] = str(trend.idxmax())
    n["ImportsFallSincePeak"] = pct(1 - trend.iloc[-1] / trend.max())
    shares = table("portfolio_shares")
    annual = shares[shares["portfolio"].eq(f"EU {config.BASE_YEAR} annual")]
    by_country = annual.groupby("iso3")["bcm"].sum() / annual["bcm"].sum()
    for iso3, key in (
        ("NOR", "Norway"),
        ("USA", "US"),
        ("DZA", "Algeria"),
        ("RUS", "Russia"),
        ("QAT", "Qatar"),
        ("AZE", "Azerbaijan"),
    ):
        n[f"Share{key}"] = pct(by_country.get(iso3, 0.0), 1)
    lng = annual[annual["mode"].eq("lng")]
    n["ShareUSofLNG"] = pct(lng.loc[lng["iso3"].eq("USA"), "bcm"].sum() / lng["bcm"].sum())
    us = shares[shares["portfolio"].eq(f"US {config.BASE_YEAR + 1}")]
    n["USShareCanada"] = pct(us.loc[us["iso3"].eq("CAN"), "share"].sum(), 1)
    n["USImports"] = fmt(us["bcm"].sum())
    variant = shares[shares["portfolio"].str.contains("undisclosed")]
    n["ShareRussiaUndisclosed"] = pct(
        variant.loc[variant["iso3"].eq("RUS"), "bcm"].sum() / variant["bcm"].sum(), 1
    )

    summary = table("upstream_intensity_summary").set_index("iso3")
    for iso3, key in (
        ("NOR", "Norway"),
        ("USA", "US"),
        ("QAT", "Qatar"),
        ("RUS", "Russia"),
        ("DZA", "Algeria"),
        ("NGA", "Nigeria"),
        ("AZE", "Azerbaijan"),
    ):
        n[f"LR{key}"] = fmt(summary.loc[iso3, "lr_headline_pct"], 2) + r"\%"
        n[f"LR{key}Min"] = fmt(summary.loc[iso3, "lr_min_pct"], 2) + r"\%"
        n[f"LR{key}Max"] = fmt(summary.loc[iso3, "lr_max_pct"], 2) + r"\%"
    tau = table("rank_agreement").set_index(["source_a", "source_b"])["tau"]
    n["TauEdgarTrace"] = fmt(tau.get(("climate_trace", "edgar"), float("nan")), 2)
    n["TauEdgarSatellite"] = fmt(tau.get(("edgar", "satellite_2019"), float("nan")), 2)

    port = table("portfolio_intensity").set_index("portfolio")
    base = port.loc[f"EU {config.BASE_YEAR} annual"]
    n["PortfolioBasis"] = base["basis"]
    n["BaselineIntensity"] = fmt(base["intensity_gwp100"], 2)
    n["BaselineIntensityLow"] = fmt(base["intensity_gwp100_p05"], 2)
    n["BaselineIntensityHigh"] = fmt(base["intensity_gwp100_p95"], 2)
    n["BaselineIntensityTwenty"] = fmt(base["intensity_gwp20"], 2)
    n["BaselineFootprint"] = fmt(base["footprint_gwp100_mt"])
    monthly_24 = port.loc[f"EU {config.BASE_YEAR} monthly, by origin", "intensity_gwp100"]
    monthly_26 = port.loc[
        f"EU {config.BASE_YEAR + 2} Jan-Sep monthly, by origin", "intensity_gwp100"
    ]
    n["ObservedChangeTwentySix"] = fmt(monthly_26 - monthly_24, 2)
    upstream_only = port.loc[f"EU {config.BASE_YEAR} annual, by origin", "intensity_gwp100"]
    n["ChainShareBaseline"] = pct(1 - upstream_only / base["intensity_gwp100"])
    n["USIntensity"] = fmt(port.loc[f"US {config.BASE_YEAR + 1}", "intensity_gwp100"], 2)

    bt = table("backtest_metrics").set_index("model")
    n["BacktestAPE"] = pct(bt.loc["persistence", "median_ape_h5plus"])
    n["BacktestModelCoverageEighty"] = pct(bt.loc["persistence", "model_coverage_80"])
    n["BacktestCalCoverageEighty"] = pct(bt.loc["persistence", "calibrated_coverage_80"])
    n["BacktestCalCoverageNinetyFive"] = pct(bt.loc["persistence", "calibrated_coverage_95"])
    n["BacktestTrendCoverageEighty"] = pct(
        bt.loc[["linear", "loglinear"], "model_coverage_80"].mean()
    )
    n["BacktestCountries"] = str(int(bt["n_countries"].max()))

    grid = table("scenario_results")
    pick = grid[grid["scenario"].eq(S2) & grid["year"].eq(2030) & grid["pathway"].eq("bau")]
    s2 = pick.set_index("gwp")
    n["STwoMin"] = fmt(s2.loc["gwp100", "min_intensity"], 2)
    n["STwoMax"] = fmt(s2.loc["gwp100", "max_intensity"], 2)
    n["STwoBaseline"] = fmt(s2.loc["gwp100", "baseline_2024"], 2)
    n["STwoMinTwenty"] = fmt(s2.loc["gwp20", "min_intensity"], 2)
    n["STwoMaxTwenty"] = fmt(s2.loc["gwp20", "max_intensity"], 2)
    n["STwoBaselineTwenty"] = fmt(s2.loc["gwp20", "baseline_2024"], 2)
    n["AllFeasible"] = "all" if grid["feasible"].all() else "not all"
    mc = table("scenario_monte_carlo")
    n["ShareBelowBaselineMin"] = pct(mc["share_below_baseline"].min())
    sens = table("scenario_sensitivities").set_index("case")
    n["LowSupplyShortfall"] = fmt(sens.loc["pipeline supply low (80% band)", "shortfall_bcm"])
    n["NoMozambiqueMin"] = fmt(sens.loc["no Mozambique expansion", "min_intensity"], 2)
    n["FlatDemandMin"] = fmt(sens.loc["demand flat at 2024", "min_intensity"], 2)
    split = table("uncertainty_split").set_index(["year", "gwp"])
    row = split.loc[(2030, "gwp100")]
    n["EpistemicWidth"] = fmt(row["epistemic_width_mean"], 1)
    n["ScenarioRange"] = fmt(row["scenario_range"], 1)
    n["ProcurementRange"] = fmt(row["procurement_range_s2"], 1)
    n["PathwayRangeThirty"] = fmt(row["pathway_range_s2"], 1)
    n["PathwayRangeThirtyFive"] = fmt(split.loc[(2035, "gwp100"), "pathway_range_s2"], 1)
    sources = table("single_source_cases")
    gaps = sources["min_intensity"] - sources["baseline_2024"]
    n["SourceGapLow"] = fmt(gaps.min(), 1)
    n["SourceGapHigh"] = fmt(gaps.max(), 1)
    ranks = table("rank_stability").set_index(["iso3", "mode"])
    n["NorwayTopThree"] = pct(ranks.loc[("NOR", "pipeline"), "prob_top3"])

    n["BacktestDeclineAPE"] = pct(bt.loc["decline", "median_ape_h5plus"])
    n["CapThirtyMin"] = fmt(sens.loc["share cap 0.30", "min_intensity"], 2)
    tau_all = table("rank_agreement").set_index(["source_a", "source_b"])["tau"]
    n["TauIeaTrace"] = fmt(tau_all[("climate_trace", "iea")], 2)
    n["TauIeaShareTrace"] = fmt(tau_all[("climate_trace", "iea_energy_share")], 2)

    di = table("supplier_intensity").set_index(["iso3", "mode"])["di_gwp100_headline"]
    for (iso3, mode), key in {
        ("NOR", "pipeline"): "NorwayPipe",
        ("GBR", "pipeline"): "UKPipe",
        ("DZA", "pipeline"): "AlgeriaPipe",
        ("RUS", "pipeline"): "RussiaPipe",
        ("USA", "lng"): "USLNG",
        ("QAT", "lng"): "QatarLNG",
        ("NOR", "lng"): "NorwayLNG",
        ("NGA", "lng"): "NigeriaLNG",
        ("IDN", "lng"): "IndonesiaLNG",
    }.items():
        n[f"DI{key}"] = fmt(di[(iso3, mode)], 1)

    hormuz = table("hormuz_lng_share").set_index("year")
    n["QatarLNGShare"] = pct(hormuz.loc[2025, "qatar_share"])
    n["HormuzLNGShare"] = pct(hormuz.loc[2025, "qatar_uae_share"])
    goget = table("goget_coverage")
    big = goget[goget["eia_production_bcm"].ge(10)].set_index("iso3")["coverage"]
    names = table("upstream_intensity_summary").set_index("iso3")["name"]
    n["GogetCoverageMin"] = pct(big.min())
    n["GogetCoverageMinName"] = names[big.idxmin()]
    n["GogetCoverageMax"] = pct(big.max())
    n["GogetCoverageMaxName"] = names[big.idxmax()]
    new_fields = table("goget_new_fields")
    n["GogetNewStartYear"] = pct(new_fields["share_with_start_year"].max())
    n["GogetNewOutput"] = pct(new_fields["share_with_production_estimate"].max())
    checks = table("lca_benchmark_check")
    n["LCALiquefactionModel"] = fmt(checks.loc[0, "model"], 2)
    n["LCALiquefactionJEC"] = fmt(checks.loc[0, "published"], 2)
    n["LCAChainRatio"] = fmt(checks.loc[1, "model_over_published"], 2)
    routes = pd.read_csv(config.TABLES / "sea_distance_checks.csv")
    n["RouteCheckError"] = pct((routes["computed_over_reference"] - 1).abs().max(), 1)
    abatable = table("iea_no_net_cost_abatement").set_index("iso3")["share"]
    suppliers = annual.groupby("iso3")["bcm"].sum()
    others = abatable.reindex(suppliers[suppliers.gt(1)].index.drop("USA")).dropna()
    n["NoNetCostShareUS"] = pct(abatable["USA"])
    n["NoNetCostShareMin"] = pct(others.min())
    n["NoNetCostShareMax"] = pct(others.max())

    lev = table("levers_gwp100").set_index("lever")["mt_co2e_per_year"]
    keys = (
        "Procurement",
        "WorstMix",
        "Pledge",
        "NoNetCost",
        "EUMR",
        "USRules",
        "Diversification",
        "MRV",
        "NoNetCostBase",
        "PledgeBase",
        "NoNetCostProrata",
        "PledgeProrata",
    )
    for key, value in zip(keys, lev.to_numpy(), strict=True):
        n[f"Lever{key}"] = fmt(abs(value), 0)
    eur = table("levers_gwp100").set_index("lever")["eur_m_at_80"]
    for key, value in zip(keys, eur.to_numpy(), strict=True):
        n[f"Lever{key}EurEighty"] = fmt(abs(value) / 1000, 1)
    lev20 = table("levers_gwp20").set_index("lever")["mt_co2e_per_year"]
    n["LeverProcurementTwenty"] = fmt(abs(lev20.iloc[0]), 0)
    return n


def supplier_table(top: int = 12) -> str:
    """LaTeX rows for the supplier table: share, loss-rate range and intensity band."""
    shares = table("portfolio_shares")
    annual = shares[shares["portfolio"].eq(f"EU {config.BASE_YEAR} annual")]
    total = annual["bcm"].sum()
    di = table("supplier_intensity")
    ranks = table("rank_stability")
    summary = table("upstream_intensity_summary").set_index("iso3")
    data = annual.merge(di, on=["iso3", "mode"]).merge(ranks, on=["iso3", "mode"])
    data = data.sort_values("bcm", ascending=False).head(top)
    rows = []
    for row in data.itertuples(index=False):
        lr = summary.loc[row.iso3]
        mode = "LNG" if row.mode == "lng" else "pipe"
        rows.append(
            f"{row.name} ({mode}) & {pct(row.bcm / total, 1)} & "
            f"{fmt(lr['lr_min_pct'], 2)}--{fmt(lr['lr_max_pct'], 2)} & "
            f"{fmt(row.di_gwp100_headline, 1)} "
            f"[{fmt(row.di_gwp100_p05, 1)}, {fmt(row.di_gwp100_p95, 1)}] & "
            f"{fmt(row.di_gwp20_headline, 1)} & {fmt(row.rank_median, 0)} \\\\"
        )
    head = (
        "\\begin{tabular}{lrrrrr}\n\\toprule\n"
        "Supplier (mode) & Share & Loss rate (\\%) & GWP100 & GWP20 & Rank \\\\\n\\midrule\n"
    )
    return head + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"


def write(targets: tuple[Path, ...]) -> None:
    """Write numbers.tex, the supplier table and the figures into each document folder."""
    numbers = collect()
    body = "% Generated by reporting.py from outputs/tables. Do not edit by hand.\n"
    body += "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(numbers.items()))
    for folder in targets:
        (folder / "figures").mkdir(parents=True, exist_ok=True)
        (folder / "numbers.tex").write_text(body)
        (folder / "supplier_table.tex").write_text(supplier_table())
        for name in FIGURES_FOR_DOCUMENTS:
            shutil.copy2(config.FIGURES / f"{name}.pdf", folder / "figures" / f"{name}.pdf")
