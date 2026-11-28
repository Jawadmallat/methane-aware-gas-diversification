"""Run the full analysis and reproduce every table and figure in outputs/."""

import argparse
from pathlib import Path

import config
import data_download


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


if __name__ == "__main__":
    main()
