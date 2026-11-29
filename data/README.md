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

Place the files in a folder (subfolders are searched) and run
`python main.py --manual-folder <folder>`. The originals are not modified.

| Dataset | Where | Licence | Stored |
|---|---|---|---|
| GEM Global Oil and Gas Extraction Tracker (March 2026) | globalenergymonitor.org, download form | CC BY 4.0 | `raw/manual/` |
| GEM Global Gas Infrastructure Tracker: LNG Terminals (October 2026), Pipelines (November 2025) | globalenergymonitor.org, download form | CC BY 4.0 | `raw/manual/` |
| IEA Methane Tracker 2026: oil and gas methane emissions 2025, methane abatement 2025, average gas prices 2025 | iea.org, free account | CC BY 4.0 on the data page, but IEA's general terms exclude data explorers | not redistributed |
| Energy Institute Statistical Review of World Energy 2026, consolidated dataset | energyinst.org | terms not verified (the site blocks automated access) | not redistributed |

Raw IEA and Energy Institute files are copied to `raw/restricted/`, which git ignores; their
hashes are in the manifest. `data_processing.write_derived()` turns them into the small
country tables in `derived/`, which the analysis reads and which are committed:

| File | Content |
|---|---|
| `derived/iea_methane_2025.csv` | kt CH4 by country: gas and oil, upstream and downstream, and satellite-detected large emitters (not split by fuel in the IEA file). Based on IEA (2026) Methane Tracker data, aggregated by the authors |
| `derived/iea_abatement_2025.csv` | kt CH4 abatable by country, segment and fuel, in total and at no net cost (cost <= 0 USD/MBtu). Repeated measure rows are cost steps and are summed; the file's two fully repeated rows are 0.01 kt each in IEA's "Other" aggregate, which is not used |
| `derived/ei_lng_exports.csv` | LNG exports (bcm) of Qatar, the UAE and the world, 2024-2025 (EI 2026) |

The IEA gas price file is imported for provenance only: IEA's net abatement costs already
value recovered gas at its 2025 regional prices.
