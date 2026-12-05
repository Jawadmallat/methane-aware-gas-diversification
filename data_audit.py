"""Data-quality checks: reconciliation, cross-source consistency, coverage and disagreement."""

import pandas as pd

import data_processing as dp

EMISSION_SOURCES = ("iea", "edgar", "climate_trace", "shen_reported", "shen_satellite")


def eu_reconciliation(year: int) -> pd.DataFrame:
    """Split the reported EU import total by partner type, with shares of the total."""
    parts = dp.eu_import_reconciliation(year).rename("bcm").to_frame()
    parts["share_of_reported_total"] = parts["bcm"] / parts["bcm"].sum()
    return parts.reset_index()


def eu_import_trend(years: range) -> pd.DataFrame:
    """EU imports from named external origins by year (bcm), the context for the demand path."""
    rows = [{"year": y, "named_imports_bcm": dp.eu_supplier_shares(y)["bcm"].sum()} for y in years]
    return pd.DataFrame(rows)


def us_eu_lng_crosscheck(years: range) -> pd.DataFrame:
    """Compare Eurostat EU LNG imports from the US with EIA US LNG exports to the EU."""
    imports = dp.eurostat_imports("nrg_ti_gas")
    from_us = imports[imports["iso3"].eq("USA") & imports["mode"].eq("lng")]
    eurostat = from_us.groupby("period")["bcm"].sum()
    eurostat.index = eurostat.index.astype(int)
    eia = dp.us_lng_exports_to_eu()
    table = pd.DataFrame({"eurostat_imports_from_us_bcm": eurostat, "eia_exports_to_eu_bcm": eia})
    table = table.loc[table.index.isin(years)].dropna()
    table["eia_over_eurostat"] = (
        table["eia_exports_to_eu_bcm"] / table["eurostat_imports_from_us_bcm"]
    )
    return table.rename_axis("year").reset_index()


def emission_estimates(year: int) -> pd.DataFrame:
    """Return oil-and-gas CH4 (kt) by country from each source (Shen: 2019; IEA: 2025).

    IEA is upstream oil and gas, including satellite-detected large emitters.
    """
    edgar = dp.edgar_oil_gas_ch4()
    trace = dp.climate_trace_production()
    shen = dp.shen2023().dropna(subset=["iso3"]).set_index("iso3")
    iea = dp.iea_methane()
    iea_upstream = iea.set_index("iso3")["upstream_total_kt"] if iea is not None else None
    table = pd.DataFrame(
        {
            "iea": iea_upstream,
            "edgar": edgar[edgar["year"].eq(year)].set_index("iso3")["ch4_kt"],
            "climate_trace": trace[trace["year"].eq(year)].set_index("iso3")["ch4_kt"],
            "shen_reported": shen["oilgas_reported_kt"],
            "shen_satellite": shen["oilgas_satellite_kt"],
            "shen_satellite_lo": shen["oilgas_satellite_lo_kt"],
            "shen_satellite_hi": shen["oilgas_satellite_hi_kt"],
            "shen_kernel": shen["averaging_kernel"],
        }
    )
    return table.rename_axis("iso3")


def source_comparison(year: int) -> pd.DataFrame:
    """Compare emission estimates for every named EU supplier country in one year."""
    volumes = dp.eu_supplier_shares(year).groupby("iso3")["bcm"].sum().rename("eu_import_bcm")
    table = emission_estimates(year).join(volumes, how="right")
    points = table[list(EMISSION_SOURCES)]
    table["n_sources"] = points.notna().sum(axis=1)
    table["shen_name_present"] = table["shen_reported"].notna()
    table["max_over_min"] = points.max(axis=1) / points.min(axis=1)
    names = dp.countries().set_index("iso3")["name"]
    table.insert(0, "name", names.reindex(table.index))
    return table.sort_values("eu_import_bcm", ascending=False).reset_index()


def coverage(year: int) -> pd.DataFrame:
    """Share of named EU import volume whose supplier country has an estimate, per source."""
    table = source_comparison(year)
    total = table["eu_import_bcm"].sum()
    rows = []
    for source in EMISSION_SOURCES:
        covered = table[source].notna()
        rows.append(
            {
                "source": source,
                "countries_covered": int(covered.sum()),
                "countries_total": len(table),
                "import_volume_covered": table.loc[covered, "eu_import_bcm"].sum() / total,
            }
        )
    informative = table["shen_kernel"].ge(1)
    rows.append(
        {
            "source": "shen_satellite (kernel >= 1)",
            "countries_covered": int(informative.sum()),
            "countries_total": len(table),
            "import_volume_covered": table.loc[informative, "eu_import_bcm"].sum() / total,
        }
    )
    return pd.DataFrame(rows)


def climate_trace_carried_forward() -> pd.DataFrame:
    """List countries whose Climate TRACE 2025 CH4 equals 2024 exactly (no new estimate)."""
    trace = dp.climate_trace_production().pivot(index="iso3", columns="year", values="ch4_kt")
    same = trace[trace[2025].eq(trace[2024])]
    return same[[2024, 2025]].reset_index()


DATASET_NOTES = [
    (
        "Eurostat nrg_ti_gas",
        "2015-2024",
        "bcm, PJ (GCV)",
        "Imports by country of origin; intra-EU flows, re-exports and unspecified "
        "origins must be excluded",
    ),
    (
        "Eurostat nrg_ti_gasm",
        "2023-01 to 2026-10",
        "bcm, PJ (GCV)",
        "Partner is the consignment or border country (Tunisia, Albania, Turkiye for "
        "transit pipelines), not the origin; indicative only",
    ),
    (
        "EIA US trade",
        "1973-2025",
        "MMcf",
        "Clean country split; US LNG exports to the EU exceed Eurostat imports from the US "
        "by 7-28% in 2019-2024 (15% in 2024): timing, diversions and origin attribution",
    ),
    (
        "EIA International",
        "1980-2025",
        "bcm, quad Btu",
        "Full country coverage; dry marketed gas; 2025 oil data partial, so energy shares use 2024",
    ),
    (
        "EDGAR 2026",
        "1970-2025",
        "kt CH4",
        "IPCC 1.B.2 combines oil and gas and all segments (production to distribution): "
        "wider boundary than upstream; 2025 is a fast-track estimate",
    ),
    (
        "Climate TRACE v6",
        "2021-2025",
        "t CH4, t CO2",
        "Oil-and-gas production only (asset model); some 2025 values repeat 2024",
    ),
    (
        "Shen et al. 2023",
        "2019 (May 2018-Feb 2020)",
        "Gg CH4/yr",
        "TROPOMI inversion with 95% intervals; oil and gas combined; offshore and some "
        "Gulf producers missing or weakly constrained (averaging kernel < 1)",
    ),
    (
        "GEM GGIT summary",
        "October 2026",
        "mtpa",
        "Nameplate liquefaction capacity by status; not available or spare supply",
    ),
    (
        "IEA Methane Tracker 2026",
        "2025",
        "kt CH4",
        "Model estimates split by oil and gas, upstream and downstream, plus satellite-detected "
        "large emitters (not split by fuel); raw files not redistributed, country totals kept",
    ),
    (
        "IEA methane abatement 2025",
        "2025 (no year column in the file)",
        "kt CH4, USD/MBtu",
        "Marginal abatement cost steps by country and measure; repeated measures are cost "
        "steps; two fully repeated rows sit in the 'Other' aggregate (0.01 kt each)",
    ),
    (
        "GEM GGIT LNG terminals and pipelines",
        "October 2026; November 2025",
        "mtpa; km",
        "Unit-level status, capacity, planned start years and coordinates; pipeline lengths "
        "known or estimated from route geometry",
    ),
    (
        "GEM GOGET",
        "March 2026",
        "million m3/y, million bbl/y",
        "Field-level output covers national production unevenly and new fields rarely state a "
        "start year or output (see goget_coverage, goget_new_fields): not used for projections",
    ),
    (
        "Energy Institute Statistical Review 2026",
        "2000-2025",
        "bcm",
        "LNG exports by country (GIIGNL, S&P Global); used only to check Qatar's LNG share",
    ),
]


GOGET_GAS_UNIT = "million m³/y"


def goget_coverage(year: int) -> pd.DataFrame:
    """Compare GOGET field-level gas output with EIA national production for EU suppliers.

    Each field contributes its latest reported gas volume (the largest gas row in that
    year, to avoid counting gas and sales gas twice). Low coverage means GOGET cannot serve
    as a country production base.
    """
    _, production = dp.goget_fields()
    gas = production[
        production["Units (converted)"].eq(GOGET_GAS_UNIT)
        & production["Fuel description"].str.contains("gas", case=False, na=False)
        & production["Data Year"].le(year)
    ]
    by_field = gas.groupby(["iso3", "Unit ID", "Data Year"])["Quantity (converted)"].max()
    by_field = by_field.reset_index().sort_values("Data Year").groupby("Unit ID").tail(1)
    eia = dp.eia_international()
    national = eia[eia["year"].eq(year)].set_index("iso3")["gas_production_bcm"]
    suppliers = dp.eu_supplier_shares(year)["iso3"].unique()
    rows = []
    for iso3 in suppliers:
        fields = by_field[by_field["iso3"].eq(iso3)]
        goget_bcm = fields["Quantity (converted)"].sum() / 1000
        rows.append(
            {
                "iso3": iso3,
                "fields_with_gas_data": len(fields),
                "median_data_year": fields["Data Year"].median(),
                "goget_gas_bcm": goget_bcm,
                "eia_production_bcm": national.get(iso3),
                "coverage": goget_bcm / national.get(iso3) if national.get(iso3) else None,
            }
        )
    return pd.DataFrame(rows).sort_values("eia_production_bcm", ascending=False)


def goget_new_fields() -> pd.DataFrame:
    """Share of GOGET fields not yet producing that state a start year or an output estimate."""
    main, production = dp.goget_fields()
    new = main[main["Status"].isin(["in-development", "discovered"])]
    with_output = set(production["Unit ID"])
    rows = []
    for status, group in new.groupby("Status"):
        rows.append(
            {
                "status": status,
                "fields": len(group),
                "share_with_start_year": group["Production start year"].notna().mean(),
                "share_with_production_estimate": group["Unit ID"].isin(with_output).mean(),
            }
        )
    return pd.DataFrame(rows)


def lng_capacity_crosscheck() -> pd.DataFrame:
    """Compare LNG export capacity from the full GGIT file with GEM's public summary (mtpa)."""
    full = dp.lng_export_capacity().set_index("iso3")
    summary = dp.gem_lng_capacity_summary().dropna(subset=["iso3"]).set_index("iso3")
    table = pd.DataFrame(
        {
            "operating_file": full["operating"],
            "operating_summary": summary["Operating"],
            "construction_file": full["construction"],
            "construction_summary": summary["Construction"],
        }
    ).dropna(how="all")
    return table.rename_axis("iso3").reset_index()


def hormuz_lng_share() -> pd.DataFrame:
    """Qatar's and the UAE's share of world LNG exports (Energy Institute), by year."""
    ei = dp.ei_lng_exports()
    if ei is None:
        return pd.DataFrame()
    wide = ei.pivot(index="year", columns="iso3", values="bcm")
    out = pd.DataFrame(
        {
            "world_lng_exports_bcm": wide["WLD"],
            "qatar_share": wide["QAT"] / wide["WLD"],
            "qatar_uae_share": (wide["QAT"] + wide["ARE"]) / wide["WLD"],
        }
    )
    return out.reset_index()


def dataset_notes() -> pd.DataFrame:
    """Return the qualitative data-quality assessment of each dataset."""
    return pd.DataFrame(DATASET_NOTES, columns=["dataset", "years", "units", "quality_notes"])
