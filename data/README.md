# Data

`data/raw/` holds snapshots of every input, so `python main.py` reproduces the results
without network access. `python main.py --refresh` downloads the open datasets again and
rewrites `data/raw/manifest.csv` (source URL, access time, SHA-256, licence).

## Open datasets (downloaded by `data_download.py`)

| File | Provider and version | Use | Licence |
|---|---|---|---|
| `eurostat/nrg_ti_gas_eu27.json` | Eurostat `nrg_ti_gas`, annual imports by country of origin, 2015–2024 | EU import shares | Eurostat reuse policy (CC BY 4.0) |
| `eurostat/nrg_ti_gasm_eu27.json` | Eurostat `nrg_ti_gasm`, monthly imports by partner, 2023–latest | Indicative 2025–26 flows | Eurostat reuse policy (CC BY 4.0) |
| `eia/NG_MOVE_IMPC_S1_A.xls`, `eia/NG_MOVE_EXPC_S1_A.xls` | EIA, US natural gas imports and exports by country | US import shares; US–EU cross-check | US public domain |
| `eia/naturalgas_annual_filtered.csv` | EIA International Energy Statistics, dry natural gas (BCM, QBTU), 1980–2025 | Production, consumption and exports by country | US public domain |
| `eia/petroleum_annual_filtered.csv` | EIA International Energy Statistics, crude oil and NGPL production | Oil/gas energy shares | US public domain |
| `edgar/EDGAR_CH4_1970_2025.zip` | JRC EDGAR_2026_GHG, CH4 by country and IPCC sector | Emissions source 2 | CC BY 4.0 |
| `climate_trace/oil_gas_production_by_country.csv` | Climate TRACE API v6, oil-and-gas-production, 2021–2025 | Emissions source 3 (CH4, CO2) | CC BY 4.0 |
| `shen2023/41467_2023_40671_MOESM1_ESM.pdf` | Shen et al. (2023), Nat. Commun. 14:4948, Supplementary Table 4 | Satellite (TROPOMI) vs reported emissions | CC BY 4.0 |
| `gem/ggit_lng_export_capacity_summary.csv` | GEM Global Gas Infrastructure Tracker, public summary (October 2026) | LNG export capacity fallback | CC BY 4.0 |

The two EIA international files are filtered to the products and units listed above; the
manifest records the SHA-256 of the full download as well.

## Datasets downloaded by hand (form or login)

Place the files in a folder and run `python main.py --refresh --manual-folder <folder>`.
They are copied to `data/raw/manual/`.

| Dataset | Where | Licence |
|---|---|---|
| GEM Global Oil and Gas Extraction Tracker (March 2026) | globalenergymonitor.org, download form | CC BY 4.0 |
| GEM Global Gas Infrastructure Tracker: LNG Terminals (October 2026), Pipelines (November 2025) | globalenergymonitor.org, download form | CC BY 4.0 |
| GEM Global Methane Emitters Tracker (December 2025) | globalenergymonitor.org, download form | CC BY 4.0 (plume data excluded) |
| IEA Methane Tracker 2026: oil and gas methane emissions 2025, methane abatement 2025, average gas prices 2025 | iea.org, free account | CC BY-SA 4.0 |
