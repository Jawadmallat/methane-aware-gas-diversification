"""Download open datasets into data/raw and record their provenance in a manifest.

Run with `python main.py --refresh`. The normal run uses the stored snapshots, so results
stay reproducible when providers update their data.
"""

import hashlib
import io
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import requests

import config

EUROSTAT_API = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"
EIA_INTL = "https://www.eia.gov/international/data/csv"
EIA_DNAV = "https://www.eia.gov/dnav/ng/xls"
EDGAR_CH4 = (
    "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/EDGAR/datasets/"
    "EDGAR_2026_GHG/EDGAR_CH4_1970_2025.zip"
)
CLIMATE_TRACE_API = "https://api.climatetrace.org/v6/country/emissions"
SHEN2023_SI = (
    "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-023-40671-6/"
    "MediaObjects/41467_2023_40671_MOESM1_ESM.pdf"
)
GGIT_LNG_SUMMARY = (
    "https://docs.google.com/spreadsheets/d/1NbEpGt2K5nY0XTSB_vlOyw9Ug8ZmvvOaRPuO9TgISIw/"
    "export?format=csv&gid=1917500056"
)
TIMEOUT_S = 300
MANIFEST = config.DATA_RAW / "manifest.csv"

LICENCES = {
    "eurostat": "Eurostat reuse policy (CC BY 4.0), Commission Decision 2011/833/EU",
    "eia": "US public domain (EIA)",
    "edgar": "CC BY 4.0 (European Union, JRC)",
    "climate_trace": "CC BY 4.0 (Climate TRACE)",
    "shen2023": "CC BY 4.0 (Nature Communications open access)",
    "gem": "CC BY 4.0 (Global Energy Monitor)",
    "iea": "IEA Methane Tracker: CC BY 4.0 on the data page; IEA terms exclude data explorers",
    "ei": "Energy Institute Statistical Review: terms not verified",
}

# Files that must be downloaded by hand (form or login): pattern (searched in subfolders),
# licence and whether the raw file may be redistributed in this repository. Files that may
# not are kept in data/raw/restricted/ (git-ignored); only derived tables are committed.
MANUAL_FILES = {
    "gem_goget": ("Global-Oil-and-Gas-Extraction-Tracker*.xlsx", "gem", True),
    "gem_ggit_lng": ("*GGIT*LNG*Terminals*.xlsx", "gem", True),
    "gem_ggit_pipelines": ("*GGIT*Pipelines*.xlsx", "gem", True),
    "iea_oil_gas_methane": ("*ch4_emissions_by_production_source*.csv", "iea", False),
    "iea_abatement": ("*methane-abatement*.csv", "iea", False),
    "iea_gas_prices": ("*avg_gas_prices*.csv", "iea", False),
    "ei_statistical_review": ("EI-Stats-Review-ALL-data*.xlsx", "ei", False),
}


def now_utc() -> str:
    """Return the current UTC time as an ISO 8601 string."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_of(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, params: dict | None = None) -> bytes:
    """Download a URL and return its content, raising on any HTTP error."""
    response = requests.get(url, params=params, timeout=TIMEOUT_S)
    response.raise_for_status()
    if not response.content:
        raise ValueError(f"Empty response from {url}")
    return response.content


def save(content: bytes, relative_path: str) -> Path:
    """Write bytes under data/raw and return the full path."""
    path = config.DATA_RAW / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def manifest_row(dataset: str, path: Path, url: str, licence_key: str, note: str = "") -> dict:
    """Build one manifest entry for a stored file."""
    return {
        "dataset": dataset,
        "file": path.relative_to(config.DATA_RAW).as_posix(),
        "source_url": url,
        "accessed_utc": now_utc(),
        "sha256": sha256_of(path),
        "bytes": path.stat().st_size,
        "licence": LICENCES[licence_key],
        "note": note,
    }


def download_eurostat() -> list[dict]:
    """Download EU27 natural gas and LNG imports by partner (annual and monthly).

    Also downloads unspecified-origin imports reported by Austria, Slovakia and Hungary,
    used to test attributing undisclosed pipeline gas to Russia.
    """
    rows = []
    queries = {
        "eurostat/nrg_ti_gas_eu27.json": ("nrg_ti_gas", {"geo": "EU27_2020"}, "2015"),
        "eurostat/nrg_ti_gasm_eu27.json": ("nrg_ti_gasm", {"geo": "EU27_2020"}, "2023-01"),
        "eurostat/nrg_ti_gas_nsp_at_sk_hu.json": (
            "nrg_ti_gas",
            {"geo": ["AT", "SK", "HU"], "partner": "NSP"},
            "2015",
        ),
    }
    for relative_path, (table, extra, since) in queries.items():
        params = {
            **extra,
            "siec": ["G3000", "G3200"],
            "unit": ["MIO_M3", "TJ_GCV"],
            "sinceTimePeriod": since,
            "lang": "EN",
        }
        content = fetch(f"{EUROSTAT_API}/{table}", params)
        updated = json.loads(content).get("updated", "unknown")
        path = save(content, relative_path)
        url = f"{EUROSTAT_API}/{table}"
        rows.append(manifest_row(table, path, url, "eurostat", f"Eurostat updated {updated}"))
    return rows


def download_eia_us_trade() -> list[dict]:
    """Download US natural gas imports and exports by country (annual)."""
    rows = []
    for name in ("NG_MOVE_IMPC_S1_A", "NG_MOVE_EXPC_S1_A"):
        url = f"{EIA_DNAV}/{name}.xls"
        path = save(fetch(url), f"eia/{name}.xls")
        rows.append(manifest_row(name, path, url, "eia"))
    return rows


def filter_eia_international(content: bytes, products: dict[str, list[str]]) -> pd.DataFrame:
    """Keep production, trade and consumption rows for the listed products and units."""
    table = pd.read_csv(io.BytesIO(content), encoding="utf-8-sig", low_memory=False)
    keep = pd.Series(False, index=table.index)
    for product, units in products.items():
        keep |= table["PRODUCT"].eq(product) & table["UNIT"].isin(units)
    columns = ["FIPSCODE", "GEOGRAPHY", "PRODUCT", "ACTIVITY", "UNIT", "DATE"]
    filtered = table.loc[keep, columns + ["DATAVALUE_UNROUNDED"]]
    if filtered.empty:
        raise ValueError("EIA international filter kept no rows; check product names.")
    return filtered


def download_eia_international() -> list[dict]:
    """Download EIA international gas and oil data, storing a filtered snapshot."""
    rows = []
    files = {
        "naturalgas_annual": {"dry natural gas": ["BCM", "QBTU"]},
        "petroleum_annual": {
            "crude oil including lease condensate": ["MBPD", "QBTU"],
            "NGPL": ["MBPD", "QBTU"],
        },
    }
    for name, products in files.items():
        url = f"{EIA_INTL}/{name}.csv"
        content = fetch(url)
        full_sha = hashlib.sha256(content).hexdigest()
        filtered = filter_eia_international(content, products)
        path = config.DATA_RAW / f"eia/{name}_filtered.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        filtered.to_csv(path, index=False)
        note = f"Filtered to {sorted(products)}; full download sha256 {full_sha}"
        rows.append(manifest_row(name, path, url, "eia", note))
    return rows


def download_edgar() -> list[dict]:
    """Download EDGAR 2026 CH4 emissions by country and IPCC sector."""
    path = save(fetch(EDGAR_CH4), "edgar/EDGAR_CH4_1970_2025.zip")
    return [manifest_row("edgar_ch4_2026", path, EDGAR_CH4, "edgar", "EDGAR_2026_GHG")]


def download_climate_trace(years: range = range(2021, 2026)) -> list[dict]:
    """Download Climate TRACE oil-and-gas production emissions by country and year."""
    countries = pd.read_csv(config.REPO_ROOT / "data/reference/countries.csv")
    iso3 = ",".join(countries.loc[countries["role"].ne("transit"), "iso3"])
    records = []
    for year in years:
        params = {
            "since": year,
            "to": year,
            "subsectors": "oil-and-gas-production",
            "countries": iso3,
        }
        for entry in json.loads(fetch(CLIMATE_TRACE_API, params)):
            records.append({"year": year, "country": entry["country"], **entry["emissions"]})
    if not records:
        raise ValueError("Climate TRACE returned no records.")
    path = config.DATA_RAW / "climate_trace/oil_gas_production_by_country.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(path, index=False)
    note = "API v6, subsector oil-and-gas-production, tonnes per year"
    return [manifest_row("climate_trace", path, CLIMATE_TRACE_API, "climate_trace", note)]


def download_shen2023() -> list[dict]:
    """Download the Shen et al. (2023) supplementary information (Table S4)."""
    path = save(fetch(SHEN2023_SI), "shen2023/41467_2023_40671_MOESM1_ESM.pdf")
    return [manifest_row("shen2023_si", path, SHEN2023_SI, "shen2023", "Supplementary Table 4")]


def download_gem_lng_summary() -> list[dict]:
    """Download GEM's public LNG export capacity summary table (fallback for GGIT)."""
    path = save(fetch(GGIT_LNG_SUMMARY), "gem/ggit_lng_export_capacity_summary.csv")
    note = "GGIT public summary table, LNG export capacity by country and status (mtpa)"
    return [manifest_row("gem_ggit_lng_summary", path, GGIT_LNG_SUMMARY, "gem", note)]


def import_manual_files(folder: Path) -> tuple[list[dict], list[str]]:
    """Copy hand-downloaded files into data/raw and list any that are missing.

    Redistributable files go to data/raw/manual/, the others to data/raw/restricted/.
    The originals are not modified.
    """
    rows, missing = [], []
    for dataset, (pattern, licence_key, redistribute) in MANUAL_FILES.items():
        matches = sorted(folder.rglob(pattern)) if folder.is_dir() else []
        if not matches:
            missing.append(f"{dataset} ({pattern})")
            continue
        source = matches[-1]
        target = config.DATA_RAW / ("manual" if redistribute else "restricted") / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        note = source.name if redistribute else f"{source.name}; not redistributed"
        rows.append(manifest_row(dataset, target, "manual download", licence_key, note))
    return rows, missing


def write_manifest(rows: list[dict]) -> None:
    """Write the manifest, replacing entries for the same files."""
    new = pd.DataFrame(rows)
    if MANIFEST.exists():
        old = pd.read_csv(MANIFEST)
        new = pd.concat([old[~old["file"].isin(new["file"])], new], ignore_index=True)
    new.sort_values("file").to_csv(MANIFEST, index=False)


def run_all() -> None:
    """Download every open dataset and update the manifest."""
    rows = []
    for step in (
        download_eurostat,
        download_eia_us_trade,
        download_eia_international,
        download_edgar,
        download_climate_trace,
        download_shen2023,
        download_gem_lng_summary,
    ):
        print(f"  {step.__name__}")
        rows += step()
    write_manifest(rows)


def import_manual(folder: Path) -> list[str]:
    """Import hand-downloaded files, update the manifest and return the missing ones."""
    rows, missing = import_manual_files(folder)
    if rows:
        write_manifest(rows)
    return missing
