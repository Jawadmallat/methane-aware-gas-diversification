"""Data-quality checks: reconciliation, cross-source consistency, coverage and disagreement."""

import pandas as pd

import data_processing as dp

EMISSION_SOURCES = ("edgar", "climate_trace", "shen_reported", "shen_satellite")


def eu_reconciliation(year: int) -> pd.DataFrame:
    """Split the reported EU import total by partner type, with shares of the total."""
    parts = dp.eu_import_reconciliation(year).rename("bcm").to_frame()
    parts["share_of_reported_total"] = parts["bcm"] / parts["bcm"].sum()
    return parts.reset_index()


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
    """Return oil-and-gas CH4 (kt) by country from each source for one year (Shen: 2019)."""
    edgar = dp.edgar_oil_gas_ch4()
    trace = dp.climate_trace_production()
    shen = dp.shen2023().dropna(subset=["iso3"]).set_index("iso3")
    table = pd.DataFrame(
        {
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
]


def dataset_notes() -> pd.DataFrame:
    """Return the qualitative data-quality assessment of each dataset."""
    return pd.DataFrame(DATASET_NOTES, columns=["dataset", "years", "units", "quality_notes"])
