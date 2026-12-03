# Methane-aware gas diversification

Which natural gas suppliers to the EU have the lowest methane intensity, and how can EU
buyers and regulators (and US regulators, as overseers of the EU's largest LNG supplier)
diversify away from Hormuz-disrupted and Russian gas without increasing the emissions
footprint of EU imports?

Group project for *Research and Emerging Topics in Data Science: Climate Risks* (AIDAMS S5),
role: Sustainability Consultant. Authors: Adem Ben Njima, Kenza Gueddas, Jawad Mallat,
Erdem Sanver.

## Quick start

The environment is managed with [Pixi](https://pixi.sh).

```bash
pixi install          # create the environment from pixi.lock
pixi run main         # run the whole analysis (about 30 seconds)
pixi run test         # unit and reconciliation tests
pixi run lint         # Ruff lint and format check
```

`python main.py` reads the stored data snapshots in `data/raw/`, so it needs no network
access and reproduces every table in `outputs/tables/`, every figure in `outputs/figures/`
and the numbers used by the paper and slides.

To download the open datasets again (the results then reflect the providers' latest data),
or to import the hand-downloaded GEM, IEA and Energy Institute files (see `data/README.md`):

```bash
pixi run python main.py --refresh
pixi run python main.py --manual-folder <folder with the downloads>
```

## Pipeline

| Stage | Module | Output (in `outputs/`) |
|---|---|---|
| Data download and provenance | `data_download.py` | `data/raw/manifest.csv` |
| Tidy tables (ISO3, bcm, PJ, kt) | `data_processing.py` | used by all stages |
| Data audit | `data_audit.py` | `eu_import_reconciliation`, `us_eu_lng_crosscheck`, `source_comparison`, `emission_source_coverage`, `goget_coverage`, `goget_new_fields`, `lng_capacity_crosscheck`, `hormuz_lng_share`, `dataset_quality_notes` |
| Route lengths (sea and pipeline) | `routes.py` | used by `transport.py` |
| Upstream methane and CO2e intensity by source | `intensity.py` | `upstream_intensity_members`, `upstream_intensity_summary`, `rank_agreement` |
| Transport chain and delivered intensity | `transport.py` | `supplier_intensity`, `lca_benchmark_check`, `transport_missing_parameters` |
| Import-portfolio intensity and footprint | `portfolio.py` | `portfolio_intensity`, `portfolio_shares` |
| Production back-test and supply projection | `supply_projection.py` | `backtest_metrics`, `production_projections`, `pipeline_availability` |
| Scenarios and import-mix optimisation | `scenarios.py`, `optimization.py`, `scenario_analysis.py` | `scenario_results`, `scenario_monte_carlo`, `share_cap_frontier`, `scenario_sensitivities` |
| Robustness | `uncertainty.py` | `rank_stability`, `single_source_cases`, `tornado_s2_2030`, `uncertainty_split` |
| Decarbonisation levers | `levers.py` | `levers_gwp100`, `levers_gwp20`, `iea_no_net_cost_abatement`, `import_footprints` |
| Figures | `visualization.py` | `supplier_intensity`, `scenarios`, `tornado_s2_2030`, `source_comparison` |
| Numbers for the documents | `reporting.py` | `paper/numbers.tex`, `slides/numbers.tex` |

Shared constants (GWP values, methane density, years, random seed) are in `config.py`.

## Method in brief

- **Metrics.** Upstream methane intensity (t CH4 per bcm of marketed gas), methane loss
  rate (% of methane produced), CO2e intensity under GWP100 = 29.8 and GWP20 = 82.5 (AR6,
  fossil methane), delivered intensity adding pipeline or LNG transport, and the
  energy-weighted intensity of the EU import portfolio.
- **Emission sources as an ensemble.** The IEA Global Methane Tracker (headline: its
  gas-specific upstream estimates), EDGAR 2026, Climate TRACE and a TROPOMI satellite
  inversion (Shen et al. 2023, used where the satellite is informative). Combined
  oil-and-gas emissions are allocated to gas by its share of production energy; the same
  rule applied to IEA, and EDGAR narrowed to IEA's upstream share, are sensitivity
  variants. Each Monte Carlo draw uses one source for all countries, so source error is
  not averaged away.
- **Transport chain.** JEC Well-to-Tank v5 inputs for liquefaction, shipping (scaled by
  route length), regasification and pipeline compression; IMO and ICCT methane slip;
  IPCC 2006 emission factors. Each value in `data/reference/transport_parameters.csv`
  cites a PDF page and a verbatim quote; `pixi run python verify_report_values.py`
  downloads the reports and checks every quote against its page. Route lengths come from
  GEM data (`routes.py`): sea routes are great-circle legs between GGIT terminals through
  named straits and canals (within 1.4% of two published port-to-port distances), and
  pipeline routes sum GGIT segment lengths. An LCA check compares the chain with JEC and
  NETL results (`lca_benchmark_check`).
- **Supply.** Country production and consumption are projected with the model that won a
  hold-out back-test (fit to 2018, test 2019-2025, 38 producers); intervals are empirical
  error quantiles calibrated on an earlier window. New LNG uses GEM unit-level capacity
  under construction with a planned start by the target year.
- **Scenarios** (no probabilities): S1 Russian gas phased out as legislated and Hormuz
  reopened; S2 Russian phase-out and Hormuz prolonged; S3 S2 with a tight LNG market.
  Intensity pathways: business as usual, pledge-level upstream cuts, and a stylised EU
  Methane Regulation cap from 2035.
- **Optimisation.** A linear programme finds the lowest and highest intensity import mix
  that meets demand within available supply and a country share cap (which also bounds
  the HHI).

## Data

All inputs are open data; `data/README.md` lists each file, its version, use and licence,
and `data/raw/manifest.csv` records source URLs, access times and SHA-256 hashes. Files
that need a form or a free login (GEM trackers, IEA Methane Tracker, Energy Institute) are
imported with `--manual-folder`. Raw IEA and Energy Institute files are not redistributed;
the repository keeps the country tables derived from them (`data/derived/`).

## Results status

Supplier, portfolio and scenario results use delivered intensity (upstream plus
transport). The monthly 2025-26 check stays upstream-only, because monthly partners are
transit countries rather than origins. The IEA headline needs
the derived tables in `data/derived/`, which are committed; without them the headline
falls back to the ensemble median.

## Paper and slides

`paper/` and `slides/` are self-contained LaTeX folders (upload either folder to Overleaf).
They read `numbers.tex` and `figures/`, which `main.py` writes, so every number matches
the latest run. To compile locally:

```bash
pixi run -e docs paper
pixi run -e docs slides
```

## Labs

`labs/` holds the course lab notebooks that use the project data (see `labs/README.md`).

## Licence

Code: MIT (see `LICENSE`). Data files keep their providers' licences (`data/README.md`).
