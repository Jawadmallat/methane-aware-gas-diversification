"""Run the full analysis and reproduce every table and figure in outputs/."""

import argparse

import config


def parse_args() -> argparse.Namespace:
    """Read command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Download open datasets again instead of using the stored snapshots.",
    )
    return parser.parse_args()


def main() -> None:
    """Run each analysis stage in order."""
    args = parse_args()
    for folder in (config.FIGURES, config.TABLES):
        folder.mkdir(parents=True, exist_ok=True)
    print(f"Outputs folder: {config.OUTPUTS} (refresh={args.refresh})")


if __name__ == "__main__":
    main()
