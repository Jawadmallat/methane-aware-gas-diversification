"""Run the full analysis and reproduce every table and figure in outputs/."""

import argparse
from pathlib import Path

import pandas as pd

import config
import data_audit
import data_download
import data_processing
import intensity
import transport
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
        help="Folder with hand-downloaded GEM and IEA files to import (used with --refresh).",
    )
    return parser.parse_args()


def run_audit(year: int) -> None:
    """Write the data-quality tables and the source-comparison figure."""
    tables = {
        "eu_import_reconciliation": data_audit.eu_reconciliation(year),
        "us_eu_lng_crosscheck": data_audit.us_eu_lng_crosscheck(range(2019, 2026)),
        "source_comparison": data_audit.source_comparison(year),
        "emission_source_coverage": data_audit.coverage(year),
        "climate_trace_carried_forward": data_audit.climate_trace_carried_forward(),
        "dataset_quality_notes": data_audit.dataset_notes(),
    }
    for name, table in tables.items():
        table.to_csv(config.TABLES / f"{name}.csv", index=False)
    visualization.plot_source_comparison(
        tables["source_comparison"], config.FIGURES / "source_comparison"
    )


def run_intensity(year: int, eu_suppliers: list[str]) -> pd.DataFrame:
    """Compute upstream intensities by source, their summary and rank agreement."""
    members = intensity.source_members(year)
    members.to_csv(config.TABLES / "upstream_intensity_members.csv", index=False)
    intensity.summary(members).to_csv(config.TABLES / "upstream_intensity_summary.csv", index=False)
    intensity.rank_agreement(members, eu_suppliers).to_csv(
        config.TABLES / "rank_agreement.csv", index=False
    )
    return members


def run_transport(year: int, members: pd.DataFrame) -> pd.DataFrame | None:
    """Compute delivered intensity by supplier and mode, or report missing parameters."""
    params = transport.load_parameters()
    missing = transport.missing_parameters(params)
    status = pd.DataFrame({"missing_parameter": missing})
    status.to_csv(config.TABLES / "transport_missing_parameters.csv", index=False)
    if missing:
        print(
            f"  transport parameters pending ({len(missing)} missing): delivered intensity skipped"
        )
        return None
    suppliers = data_processing.eu_supplier_shares(year)[["iso3", "mode"]]
    suppliers = pd.concat([suppliers, pd.DataFrame({"iso3": ["CAN"], "mode": ["pipeline"]})])
    draws = transport.delivered_draws(suppliers, members, params, intensity.ENSEMBLE)
    top = transport.headline(suppliers, intensity.headline_upstream(members), params)
    summary = transport.summarise(draws, top)
    summary.to_csv(config.TABLES / "delivered_intensity.csv", index=False)
    return summary


def main() -> None:
    """Run each analysis stage in order."""
    args = parse_args()
    for folder in (config.FIGURES, config.TABLES):
        folder.mkdir(parents=True, exist_ok=True)
    if args.refresh:
        print("Downloading open datasets")
        missing = data_download.run_all(args.manual_folder)
        for item in missing:
            print(f"  missing manual file: {item}")
    print("Auditing data")
    run_audit(config.BASE_YEAR)
    print("Computing upstream intensities")
    eu_suppliers = data_processing.eu_supplier_shares(config.BASE_YEAR)["iso3"].unique().tolist()
    members = run_intensity(config.BASE_YEAR, eu_suppliers + ["CAN"])
    print("Computing delivered intensities")
    run_transport(config.BASE_YEAR, members)


if __name__ == "__main__":
    main()
