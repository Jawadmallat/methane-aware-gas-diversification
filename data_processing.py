"""Turn the raw snapshots into tidy tables with ISO3 codes and common units.

Units used throughout: gas volumes in bcm, energy in PJ, methane in kt CH4.
"""

import io
import itertools
import json
import re
import subprocess
import zipfile
from functools import cache
from pathlib import Path

import pandas as pd

import config

EU27 = {
    "AT",
    "BE",
    "BG",
    "CY",
    "CZ",
    "DE",
    "DK",
    "EE",
    "EL",
    "ES",
    "FI",
    "FR",
    "HR",
    "HU",
    "IE",
    "IT",
    "LT",
    "LU",
    "LV",
    "MT",
    "NL",
    "PL",
    "PT",
    "RO",
    "SE",
    "SI",
    "SK",
}
# Countries with a physical pipeline connection to the EU (directly or via transit).
PIPELINE_ORIGINS = {"NOR", "DZA", "RUS", "AZE", "GBR", "LBY"}
UNSPECIFIED = {"NSP", "EUR_OTH", "ASI_NME_OTH", "AFR_OTH", "AME_OTH", "EX_SU_OTH", "OTH"}
MMCF_TO_BCM = config.BCF_TO_BCM / 1000
QBTU_TO_PJ = 1055.056


@cache
def countries() -> pd.DataFrame:
    """Return the country reference table."""
    table = pd.read_csv(config.REPO_ROOT / "data/reference/countries.csv", dtype=str)
    if table["iso3"].duplicated().any():
        raise ValueError("Duplicate ISO3 codes in countries.csv")
    return table


def read_jsonstat(path: Path) -> pd.DataFrame:
    """Flatten a Eurostat JSON-stat 2.0 file into one row per non-missing value."""
    data = json.loads(path.read_text())
    dims = data["id"]
    categories = []
    for dim in dims:
        index = data["dimension"][dim]["category"]["index"]
        categories.append(sorted(index, key=index.get))
    rows = []
    for position, combo in enumerate(itertools.product(*categories)):
        value = data["value"].get(str(position))
        if value is not None:
            rows.append((*combo, value))
    return pd.DataFrame(rows, columns=[*dims, "value"])


def classify_partner(code: str) -> str:
    """Label a Eurostat partner code as origin, intra-EU, transit or unspecified."""
    if code in EU27:
        return "intra_eu"
    if code in UNSPECIFIED:
        return "unspecified"
    roles = countries().set_index("eurostat")["role"].dropna()
    if roles.get(code) == "transit":
        return "transit"
    if code in roles.index:
        return "origin"
    return "unspecified"


def eurostat_imports(table: str = "nrg_ti_gas") -> pd.DataFrame:
    """Return EU27 imports by partner, period and mode (pipeline or LNG) in bcm and PJ."""
    raw = read_jsonstat(config.DATA_RAW / f"eurostat/{table}_eu27.json")
    raw = raw[raw["partner"].ne("TOTAL")]
    wide = raw.pivot_table(
        index=["time", "partner"], columns=["siec", "unit"], values="value", aggfunc="sum"
    ).fillna(0.0)
    out = pd.DataFrame(index=wide.index)
    out["total_bcm"] = wide[("G3000", "MIO_M3")] / 1000
    out["lng_bcm"] = wide[("G3200", "MIO_M3")] / 1000
    out["total_pj"] = wide[("G3000", "TJ_GCV")] / 1000
    out["lng_pj"] = wide[("G3200", "TJ_GCV")] / 1000
    out = out.reset_index().rename(columns={"time": "period", "partner": "eurostat"})
    rows = []
    for mode, other in (("lng", None), ("pipeline", "lng")):
        part = out[["period", "eurostat"]].copy()
        part["mode"] = mode
        if other is None:
            part["bcm"], part["pj"] = out["lng_bcm"], out["lng_pj"]
        else:
            part["bcm"] = (out["total_bcm"] - out["lng_bcm"]).clip(lower=0)
            part["pj"] = (out["total_pj"] - out["lng_pj"]).clip(lower=0)
        rows.append(part)
    tidy = pd.concat(rows, ignore_index=True)
    tidy = tidy[tidy["bcm"].gt(0)]
    tidy["partner_type"] = tidy["eurostat"].map(classify_partner)
    iso = countries().dropna(subset=["eurostat"]).set_index("eurostat")["iso3"]
    tidy["iso3"] = tidy["eurostat"].map(iso)
    return tidy.reset_index(drop=True)


def undisclosed_pipeline_gas(year: int) -> tuple[float, float]:
    """Return unspecified-origin pipeline imports (bcm, PJ) of Austria, Slovakia and Hungary.

    These states received Russian gas via Ukraine until 2024 but report part of it as
    'not specified'; the volume is used to test attributing it to Russia.
    """
    raw = read_jsonstat(config.DATA_RAW / "eurostat/nrg_ti_gas_nsp_at_sk_hu.json")
    rows = raw[raw["time"].eq(str(year))]
    total = rows.groupby(["siec", "unit"])["value"].sum()
    bcm = (total.get(("G3000", "MIO_M3"), 0.0) - total.get(("G3200", "MIO_M3"), 0.0)) / 1000
    pj = (total.get(("G3000", "TJ_GCV"), 0.0) - total.get(("G3200", "TJ_GCV"), 0.0)) / 1000
    return max(bcm, 0.0), max(pj, 0.0)


def eu_supplier_shares(year: int, undisclosed_to_russia: bool = False) -> pd.DataFrame:
    """Return named-origin EU import volumes and shares by supplier and mode for one year.

    Intra-EU, transit and unspecified partners are excluded and shares are renormalised
    over named origins (equivalent to allocating them in proportion). Non-LNG volumes from
    countries without a pipeline link to the EU are counted as LNG. With
    undisclosed_to_russia, unspecified pipeline gas reported by Austria, Slovakia and
    Hungary is attributed to Russia (sensitivity).
    """
    imports = eurostat_imports("nrg_ti_gas")
    year_rows = imports[imports["period"].eq(str(year))]
    if year_rows.empty:
        raise ValueError(f"No annual Eurostat data for {year}")
    named = year_rows[year_rows["partner_type"].eq("origin")].copy()
    overseas = named["mode"].eq("pipeline") & ~named["iso3"].isin(PIPELINE_ORIGINS)
    named.loc[overseas, "mode"] = "lng"
    if undisclosed_to_russia:
        bcm, pj = undisclosed_pipeline_gas(year)
        extra = {"iso3": "RUS", "mode": "pipeline", "bcm": bcm, "pj": pj}
        named = pd.concat([named, pd.DataFrame([extra])], ignore_index=True)
    shares = named.groupby(["iso3", "mode"], as_index=False)[["bcm", "pj"]].sum()
    shares["share"] = shares["bcm"] / shares["bcm"].sum()
    shares["gcv_mj_per_m3"] = shares["pj"] / shares["bcm"]
    return shares.sort_values("bcm", ascending=False).reset_index(drop=True)


# Monthly partners are consignment or border countries; map transit routes to origins.
# Turkiye carries TurkStream (Russian) and TANAP (Azerbaijani) gas: Russia is the central
# assumption and Azerbaijan the alternative.
TRANSIT_ORIGIN = {
    "TUN": "DZA",
    "ALB": "AZE",
    "SRB": "RUS",
    "UKR": "RUS",
    "BLR": "RUS",
    "TUR": "RUS",
}


def eu_origin_volumes_monthly(
    year: int, last_month: int = 12, transit_origin: dict | None = None
) -> pd.DataFrame:
    """Return EU27 imports by origin country (all modes) from monthly data for one year.

    Transit partners are mapped to origins; intra-EU, Switzerland (re-exports) and
    unspecified partners are excluded.
    """
    transit_origin = TRANSIT_ORIGIN if transit_origin is None else transit_origin
    imports = eurostat_imports("nrg_ti_gasm")
    month = imports["period"].str[5:7].astype(int)
    rows = imports[imports["period"].str.startswith(str(year)) & month.le(last_month)].copy()
    months = rows["period"].nunique()
    if months < last_month:
        raise ValueError(f"Only {months} months of {year} available, {last_month} requested")
    rows["iso3"] = rows["iso3"].replace(transit_origin)
    keep = rows["partner_type"].eq("origin") | (
        rows["partner_type"].eq("transit") & rows["iso3"].isin(set(transit_origin.values()))
    )
    out = rows[keep].groupby("iso3", as_index=False)[["bcm", "pj"]].sum()
    out["share"] = out["pj"] / out["pj"].sum()
    return out.sort_values("bcm", ascending=False).reset_index(drop=True)


def eu_origin_volumes_annual(year: int) -> pd.DataFrame:
    """Return EU27 imports by origin country (all modes) from the annual data."""
    out = eu_supplier_shares(year).groupby("iso3", as_index=False)[["bcm", "pj"]].sum()
    out["share"] = out["pj"] / out["pj"].sum()
    return out.sort_values("bcm", ascending=False).reset_index(drop=True)


def eu_historical_max(mode: str, years: range) -> pd.Series:
    """Return the largest annual EU import by origin for one mode over the given years (bcm)."""
    imports = eurostat_imports("nrg_ti_gas")
    rows = imports[imports["mode"].eq(mode) & imports["period"].astype(int).isin(years)]
    rows = rows[rows["partner_type"].eq("origin")]
    return rows.groupby(["iso3", "period"])["bcm"].sum().groupby("iso3").max()


def eu_import_reconciliation(year: int) -> pd.Series:
    """Split the reported EU import total into named origins and excluded partner types."""
    imports = eurostat_imports("nrg_ti_gas")
    year_rows = imports[imports["period"].eq(str(year))]
    return year_rows.groupby("partner_type")["bcm"].sum()


def read_eia_xls(name: str) -> pd.DataFrame:
    """Read the 'Data 1' sheet of an EIA natural gas workbook."""
    path = config.DATA_RAW / f"eia/{name}.xls"
    return pd.read_excel(path, sheet_name="Data 1", header=2, engine="calamine")


def parse_us_import_column(name: str) -> tuple[str, str] | None:
    """Return (mode, origin name) for a country-level EIA import column, else None."""
    match = re.search(r"(Pipeline|Liquefied|Compressed).*?(?:From|from) (?:The )?(.+?) \(", name)
    if not match:
        return None
    origin = match.group(2).strip()
    if origin in {"All Countries", "Other Countries"}:
        return None
    mode = {"Pipeline": "pipeline", "Liquefied": "lng", "Compressed": "pipeline"}[match.group(1)]
    return mode, origin


def us_imports() -> pd.DataFrame:
    """Return US natural gas imports by year, origin and mode in bcm (EIA)."""
    raw = read_eia_xls("NG_MOVE_IMPC_S1_A")
    raw["year"] = pd.to_datetime(raw["Date"]).dt.year
    names = countries().set_index("name")["iso3"]
    rows = []
    for column in raw.columns:
        parsed = parse_us_import_column(column)
        if parsed is None:
            continue
        mode, origin = parsed
        values = pd.to_numeric(raw[column], errors="coerce").fillna(0.0) * MMCF_TO_BCM
        for year, bcm in zip(raw["year"], values, strict=True):
            if bcm > 0:
                rows.append((year, names.get(origin, origin), origin, mode, bcm))
    tidy = pd.DataFrame(rows, columns=["year", "iso3", "origin", "mode", "bcm"])
    return tidy.groupby(["year", "iso3", "origin", "mode"], as_index=False)["bcm"].sum()


def us_import_total() -> pd.Series:
    """Return total US natural gas imports by year in bcm (EIA aggregate column)."""
    raw = read_eia_xls("NG_MOVE_IMPC_S1_A")
    years = pd.to_datetime(raw["Date"]).dt.year
    return pd.Series(raw["U.S. Natural Gas Imports (MMcf)"].to_numpy() * MMCF_TO_BCM, years)


EIA_EU_DESTINATIONS = {
    "Belgium",
    "Croatia",
    "Finland",
    "France",
    "Germany",
    "Greece",
    "Italy",
    "Lithuania",
    "Malta",
    "Netherlands",
    "Poland",
    "Portugal",
    "Spain",
}


def us_lng_exports_to_eu() -> pd.Series:
    """Return US LNG exports by year to EU member states, in bcm (EIA, by destination)."""
    raw = read_eia_xls("NG_MOVE_EXPC_S1_A")
    years = pd.to_datetime(raw["Date"]).dt.year.to_numpy()
    total = pd.Series(0.0, index=years)
    for column in raw.columns:
        match = re.search(r"Exports by Vessels? to (.+?) \(", column)
        if match and match.group(1).strip() in EIA_EU_DESTINATIONS:
            values = pd.to_numeric(raw[column], errors="coerce").fillna(0.0).to_numpy()
            total += values * MMCF_TO_BCM
    return total


def eia_international() -> pd.DataFrame:
    """Return production, consumption and trade by country and year (EIA, 1980-2025).

    Columns: gas_production_bcm, gas_consumption_bcm, gas_exports_bcm, gas_imports_bcm,
    gas_production_pj, oil_production_pj (crude oil, lease condensate and NGPL).
    """
    gas = pd.read_csv(config.DATA_RAW / "eia/naturalgas_annual_filtered.csv")
    oil = pd.read_csv(config.DATA_RAW / "eia/petroleum_annual_filtered.csv")
    frames = []
    for table in (gas, oil):
        table = table.copy()
        table["year"] = pd.to_datetime(table["DATE"], format="%d-%b-%Y").dt.year
        table["value"] = pd.to_numeric(table["DATAVALUE_UNROUNDED"], errors="coerce")
        frames.append(table)
    gas, oil = frames
    out = {}
    for activity in ("production", "consumption", "exports", "imports"):
        rows = gas[gas["ACTIVITY"].eq(activity) & gas["UNIT"].eq("BCM")]
        out[f"gas_{activity}_bcm"] = rows.set_index(["FIPSCODE", "year"])["value"]
    gas_pj = gas[gas["ACTIVITY"].eq("production") & gas["UNIT"].eq("QBTU")]
    out["gas_production_pj"] = gas_pj.set_index(["FIPSCODE", "year"])["value"] * QBTU_TO_PJ
    oil_pj = oil[oil["ACTIVITY"].eq("production") & oil["UNIT"].eq("QBTU")]
    out["oil_production_pj"] = (
        oil_pj.groupby(["FIPSCODE", "year"])["value"].sum(min_count=1) * QBTU_TO_PJ
    )
    table = pd.DataFrame(out).reset_index().rename(columns={"FIPSCODE": "eia_fips"})
    fips = countries().dropna(subset=["eia_fips"]).set_index("eia_fips")["iso3"]
    table["iso3"] = table["eia_fips"].map(fips)
    table.loc[table["eia_fips"].eq("WW"), "iso3"] = "WLD"
    return table.dropna(subset=["iso3"]).drop(columns="eia_fips").reset_index(drop=True)


def gas_energy_share(year: int) -> pd.Series:
    """Return gas production energy / (gas + oil) production energy by country."""
    table = eia_international()
    rows = table[table["year"].eq(year)].set_index("iso3")
    oil = rows["oil_production_pj"].fillna(0.0)
    return rows["gas_production_pj"] / (rows["gas_production_pj"] + oil)


@cache
def _edgar_sheet() -> pd.DataFrame:
    """Read the EDGAR CH4 IPCC 2006 sheet from the stored zip."""
    with zipfile.ZipFile(config.DATA_RAW / "edgar/EDGAR_CH4_1970_2025.zip") as archive:
        content = archive.read("EDGAR_CH4_1970_2025.xlsx")
    return pd.read_excel(io.BytesIO(content), sheet_name="IPCC 2006", header=9, engine="calamine")


def edgar_oil_gas_ch4() -> pd.DataFrame:
    """Return EDGAR 2026 CH4 from IPCC 1.B.2 (all oil and gas fugitive) in kt by year."""
    sheet = _edgar_sheet()
    rows = sheet[sheet["ipcc_code_2006_for_standard_report"].eq("1.B.2")]
    year_columns = [c for c in rows.columns if str(c).startswith("Y_")]
    long = rows.melt(
        id_vars="Country_code_A3", value_vars=year_columns, var_name="year", value_name="ch4_kt"
    )
    long["year"] = long["year"].str[2:].astype(int)
    long = long.groupby(["Country_code_A3", "year"], as_index=False)["ch4_kt"].sum()
    return long.rename(columns={"Country_code_A3": "iso3"})


def climate_trace_production() -> pd.DataFrame:
    """Return Climate TRACE oil-and-gas production CH4 and CO2 in kt by country and year."""
    raw = pd.read_csv(config.DATA_RAW / "climate_trace/oil_gas_production_by_country.csv")
    out = raw.rename(columns={"country": "iso3"})[["iso3", "year", "ch4", "co2"]]
    out = out.assign(ch4_kt=out["ch4"] / 1000, co2_kt=out["co2"] / 1000)
    return out.drop(columns=["ch4", "co2"])


SHEN_VALUE = r"<?\d+(?:\.\d+)?"
SHEN_FIELD = re.compile(rf"({SHEN_VALUE})(?:\s+\((\d+)-(\d+)\))?")


def _shen_number(text: str) -> float:
    """Convert a Shen table entry such as '<1' or '160' to a float (upper bound for '<')."""
    return float(text.lstrip("<")) / (2 if text.startswith("<") else 1)


def parse_shen_table(text: str) -> pd.DataFrame:
    """Parse Supplementary Table 4 of Shen et al. (2023) from pdftotext -layout output.

    Rows split over three lines (a posterior and its interval printed above and below
    the country line) are reassembled by column position.
    """
    start = text.index("Supplementary Table 4.")
    end = text.find("Supplementary Table 5.", start)
    end = len(text) if end < 0 else end
    lines = text[start:end].splitlines()
    fragments = []
    for i, line in enumerate(lines):
        head = re.match(r"^(\s*)(\d+) \((\d+)-\s*$", line)
        if head:
            tail = next(
                (
                    re.match(r"^\s*(\d+)\)\s*$", lines[j])
                    for j in range(i + 1, i + 4)
                    if re.match(r"^\s*(\d+)\)\s*$", lines[j])
                ),
                None,
            )
            if tail:
                fragments.append(
                    (i, len(head.group(1)), head.group(2), head.group(3), tail.group(1))
                )
    rows = []
    row_pattern = re.compile(r"^\s*([A-Z][A-Za-z' .\-]*[a-z])\s{2,}(.*)$")
    for i, line in enumerate(lines):
        match = row_pattern.match(line)
        if not match:
            continue
        offset = match.start(2)
        fields = [
            (offset + m.start(), m.group(1), m.group(2), m.group(3))
            for m in SHEN_FIELD.finditer(match.group(2))
        ]
        if len(fields) == 4:
            near = [f for f in fragments if abs(f[0] - i) <= 2]
            if len(near) != 1:
                continue
            _, column, value, low, high = near[0]
            fields.append((column, value, low, high))
            fields.sort(key=lambda f: f[0])
        if len(fields) != 5 or fields[1][2] is None or fields[3][2] is None:
            continue
        rows.append(
            {
                "shen_name": match.group(1).strip(),
                "oilgas_reported_kt": _shen_number(fields[0][1]),
                "oilgas_satellite_kt": _shen_number(fields[1][1]),
                "oilgas_satellite_lo_kt": float(fields[1][2]),
                "oilgas_satellite_hi_kt": float(fields[1][3]),
                "coal_reported_kt": _shen_number(fields[2][1]),
                "coal_satellite_kt": _shen_number(fields[3][1]),
                "averaging_kernel": _shen_number(fields[4][1]),
            }
        )
    return pd.DataFrame(rows)


def shen2023() -> pd.DataFrame:
    """Return Shen et al. (2023) national oil-gas emissions: reported vs TROPOMI (2019)."""
    pdf = config.DATA_RAW / "shen2023/41467_2023_40671_MOESM1_ESM.pdf"
    result = subprocess.run(
        ["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True
    )
    table = parse_shen_table(result.stdout)
    names = countries().dropna(subset=["shen_name"]).set_index("shen_name")["iso3"]
    table["iso3"] = table["shen_name"].map(names)
    return table


def gem_lng_capacity_summary() -> pd.DataFrame:
    """Return GEM GGIT LNG export capacity (mtpa) by country and status (public summary)."""
    raw = pd.read_csv(config.DATA_RAW / "gem/ggit_lng_export_capacity_summary.csv", skiprows=7)
    raw = raw.rename(columns={"Country/Area": "country"})
    raw = raw[raw["country"].notna() & raw["country"].ne("Total")]
    names = countries().set_index("name")["iso3"]
    raw["iso3"] = raw["country"].map(names)
    status = [c for c in raw.columns if c not in {"country", "iso3"}]
    raw[status] = raw[status].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return raw


# --- Hand-downloaded files ------------------------------------------------------------------
# GEM files are stored in data/raw/manual/. IEA and Energy Institute files are kept in
# data/raw/restricted/ (not committed); write_derived() turns them into the small country
# tables in data/derived/, which the analysis reads.

IEA_NAMES = {"Congo": "Republic of the Congo"}
IEA_UPSTREAM_SECTORS = {"Conventional", "Offshore", "Unconventional"}


def _latest(folder: Path, pattern: str) -> Path | None:
    """Return the last file matching a pattern in a folder, or None."""
    matches = sorted(folder.glob(pattern))
    return matches[-1] if matches else None


def iso3_from_iea_names(names: pd.Series) -> pd.Series:
    """Map IEA country names to ISO3 codes; regions and aggregates give NaN."""
    lookup = countries().set_index("name")["iso3"]
    return names.replace(IEA_NAMES).map(lookup)


def _iea_fuel_segment(hydrocarbon: str, sector: str) -> str:
    """Label an IEA emissions row as fuel_segment, e.g. gas_upstream or satellite_downstream."""
    if sector.startswith("Satellite"):
        return "satellite_" + sector.split(" - ")[1]
    segment = "upstream" if sector in IEA_UPSTREAM_SECTORS else "downstream"
    return f"{hydrocarbon.lower()}_{segment}"


def derive_iea_methane(path: Path) -> pd.DataFrame:
    """Country methane (kt CH4) from the IEA oil and gas file, by fuel and segment.

    Upstream is conventional, offshore and unconventional production. Satellite-detected
    large emitters are not split by fuel in the IEA file, so they stay separate.
    """
    raw = pd.read_csv(path, sep=";")
    if set(raw["Unit"]) != {"Thousand tonnes"} or raw["Year"].nunique() != 1:
        raise ValueError("Expected one year of IEA methane data in thousand tonnes.")
    raw["iso3"] = iso3_from_iea_names(raw["Region"])
    raw = raw.dropna(subset=["iso3"])
    pairs = zip(raw["Hydrocarbon"], raw["Sector"], strict=True)
    raw["column"] = [_iea_fuel_segment(hydrocarbon, sector) for hydrocarbon, sector in pairs]
    table = raw.pivot_table(
        index=["iso3", "Year"], columns="column", values="Value", aggfunc="sum", fill_value=0.0
    )
    table.columns = [f"{name}_kt" for name in table.columns]
    return table.reset_index().rename(columns={"Year": "year"})


def derive_iea_abatement(path: Path) -> pd.DataFrame:
    """Country abatement potential (kt CH4) in total and at no net cost, by fuel and segment.

    The file has no year column; it is the IEA 2025 abatement assessment. Rows repeating
    the same measure are cost steps and are summed, not removed. Satellite-detected
    emitters are labelled separately, as in derive_iea_methane.
    """
    raw = pd.read_csv(path)
    raw["iso3"] = iso3_from_iea_names(raw["country"])
    raw = raw.dropna(subset=["iso3"])
    satellite = raw["source"].str.startswith("Satellite")
    raw["fuel"] = raw["type"].str.lower().where(~satellite, "satellite")
    raw["segment"] = raw["segment"].str.lower()
    raw["no_net_cost_kt"] = raw["savings (kt)"].where(raw["cost (USD/MBtu)"].le(0), 0.0)
    table = raw.groupby(["iso3", "segment", "fuel"], as_index=False).agg(
        total_kt=("savings (kt)", "sum"), no_net_cost_kt=("no_net_cost_kt", "sum")
    )
    return table


def derive_ei_lng_exports(path: Path) -> pd.DataFrame:
    """Return LNG exports (bcm) of Qatar, the UAE and the world, 2024-2025 (EI 2026)."""
    raw = pd.read_excel(path, sheet_name="Gas - LNG exports bcm", header=None, engine="calamine")
    header = raw.index[raw.iloc[:, 0].eq("Billion cubic metres")][0]
    years = raw.iloc[header, 1:]
    table = raw.iloc[header + 1 :].set_index(0)
    keep = {"Qatar": "QAT", "United Arab Emirates": "ARE", "Total LNG exports": "WLD"}
    # Each year label appears again over the growth-rate and share columns: keep the first.
    numeric = pd.to_numeric(years, errors="coerce").dropna()
    columns = {int(year): column for column, year in reversed(list(numeric.items()))}
    rows = [
        {"iso3": iso3, "year": year, "bcm": table.at[label, columns[year]]}
        for label, iso3 in keep.items()
        for year in (2024, 2025)
    ]
    return pd.DataFrame(rows)


DERIVED_TABLES = {
    "iea_methane_2025.csv": ("*ch4_emissions_by_production_source*.csv", derive_iea_methane),
    "iea_abatement_2025.csv": ("*methane-abatement*.csv", derive_iea_abatement),
    "ei_lng_exports.csv": ("EI-Stats-Review-ALL-data*.xlsx", derive_ei_lng_exports),
}


def write_derived() -> list[str]:
    """Write data/derived/ tables from the restricted raw files present; return those written."""
    config.DATA_DERIVED.mkdir(parents=True, exist_ok=True)
    written = []
    for name, (pattern, derive) in DERIVED_TABLES.items():
        source = _latest(config.DATA_RAW / "restricted", pattern)
        if source is not None:
            derive(source).round(4).to_csv(config.DATA_DERIVED / name, index=False)
            written.append(name)
    return written


def _derived(name: str) -> pd.DataFrame | None:
    """Read a derived table, or return None if it has not been created."""
    path = config.DATA_DERIVED / name
    return pd.read_csv(path) if path.exists() else None


def iea_methane() -> pd.DataFrame | None:
    """IEA methane by country (kt), with gas-attributed upstream emissions (ch4_kt).

    Satellite-detected upstream emitters are allocated to gas by the country's gas share of
    fuel-specific upstream emissions.
    """
    table = _derived("iea_methane_2025.csv")
    if table is None:
        return None
    fuel = table["gas_upstream_kt"] + table["oil_upstream_kt"]
    gas_share = (table["gas_upstream_kt"] / fuel).where(fuel.gt(0), 0.0)
    table["gas_share_upstream"] = gas_share
    table["ch4_kt"] = table["gas_upstream_kt"] + gas_share * table["satellite_upstream_kt"]
    table["upstream_total_kt"] = fuel + table["satellite_upstream_kt"]
    return table


def iea_abatement() -> pd.DataFrame | None:
    """IEA abatement potential by country, segment and fuel (kt CH4), or None."""
    return _derived("iea_abatement_2025.csv")


def ei_lng_exports() -> pd.DataFrame | None:
    """Energy Institute LNG exports (bcm) for Qatar, the UAE and the world, or None."""
    return _derived("ei_lng_exports.csv")


def _gem_manual(pattern: str) -> Path:
    """Return the stored GEM file matching a pattern, or raise if it has not been imported."""
    path = _latest(config.DATA_RAW / "manual", pattern)
    if path is None:
        raise FileNotFoundError(f"No GEM file matching {pattern}; run main.py --manual-folder.")
    return path


@cache
def ggit_lng_terminals() -> pd.DataFrame:
    """GEM GGIT LNG terminal units with ISO3 codes, capacity (mtpa) and start years."""
    path = _gem_manual("*GGIT*LNG*Terminals*.xlsx")
    raw = pd.read_excel(path, sheet_name="LNG Terminals", engine="calamine")
    names = countries().set_index("name")["iso3"]
    raw["iso3"] = raw["Country/Area"].map(names)
    for column in ("CapacityinMtpa", "LatestPlannedStartYear", "Latitude", "Longitude"):
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    return raw


def lng_export_capacity(year: int | None = None) -> pd.DataFrame:
    """Operating and under-construction LNG export capacity (mtpa) by country.

    With a year, construction units count only if their latest planned start is no later
    than that year (units with no planned start year are counted).
    """
    units = ggit_lng_terminals()
    units = units[units["FacilityType"].eq("export") & units["iso3"].notna()]
    building = units["Status"].eq("construction")
    if year is not None:
        building &= (
            units["LatestPlannedStartYear"].le(year) | units["LatestPlannedStartYear"].isna()
        )
    table = pd.DataFrame(
        {
            "operating": units[units["Status"].eq("operating")]
            .groupby("iso3")["CapacityinMtpa"]
            .sum(),
            "construction": units[building].groupby("iso3")["CapacityinMtpa"].sum(),
        }
    ).fillna(0.0)
    return table.rename_axis("iso3").reset_index()


@cache
def ggit_pipelines() -> pd.DataFrame:
    """GEM GGIT gas pipeline segments with known and estimated lengths (km)."""
    path = _gem_manual("*GGIT*Pipelines*.xlsx")
    raw = pd.read_excel(path, sheet_name="Pipelines", engine="calamine")
    for column in ("LengthKnownKm", "LengthEstimateKm", "LengthMergedKm", "CapacityBcm/y"):
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    return raw


@cache
def goget_fields() -> tuple[pd.DataFrame, pd.DataFrame]:
    """GEM GOGET field-level main data and production data."""
    path = _gem_manual("Global-Oil-and-Gas-Extraction-Tracker*.xlsx")
    main = pd.read_excel(path, sheet_name="Field-level main data", engine="calamine")
    production = pd.read_excel(path, sheet_name="Field-level production data", engine="calamine")
    names = countries().set_index("name")["iso3"]
    main["iso3"] = main["Country/Area"].map(names)
    production["iso3"] = production["Country/Area"].map(names)
    return main, production
