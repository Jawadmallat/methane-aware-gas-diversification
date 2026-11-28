"""Run the full analysis and reproduce every table and figure in outputs/."""

import argparse
from pathlib import Path

import config
import data_audit
import data_download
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


if __name__ == "__main__":
    main()
