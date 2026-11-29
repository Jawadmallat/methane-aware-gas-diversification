"""Check report values (transport parameters, LCA benchmarks) against their sources.

Not part of main.py (it needs network access). It downloads each cited report into a
cache folder, extracts the cited PDF pages with pdftotext, and checks that:
1. every value (low, central, high) appears in the row's quote; and
2. the quote appears on the cited page(s), ignoring line breaks and spacing.

Usage: pixi run python verify_report_values.py [cache_folder]
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import requests

import config

REFERENCE = config.REPO_ROOT / "data/reference"


def normalise(text: str) -> str:
    """Collapse whitespace, join digits split by a space ("56 100") and unify dashes."""
    text = re.sub(r"\s+", " ", text.replace("–", "-").replace("’", "'"))
    return re.sub(r"(?<=\d) (?=\d{3}\b)", "", text)


def cited_pages(location: str) -> list[int]:
    """PDF page numbers cited in a location string ("PDF p. 71", "PDF pp. 18-19")."""
    pages = []
    for first, last in re.findall(r"PDF pp?\. (\d+)(?:-(\d+))?", location):
        pages += range(int(first), int(last or first) + 1)
    return pages


def number_forms(value: float, unit: str) -> set[str]:
    """Ways a value may be printed: as entered, without trailing zeros, or as a percentage."""
    forms = {f"{value:g}", f"{value:.4f}".rstrip("0").rstrip(".")}
    if unit == "fraction":
        forms.add(f"{100 * value:g}%")
    return forms


def report_values() -> pd.DataFrame:
    """Sourced values in long form: id, value columns, unit, source, location and quote."""
    params = pd.read_csv(REFERENCE / "transport_parameters.csv")
    params = params[params["source_id"].ne("ASSUMPTION")].rename(columns={"parameter_id": "id"})
    bench = pd.read_csv(REFERENCE / "lca_benchmarks.csv").rename(
        columns={"benchmark_id": "id", "value": "central"}
    )
    bench["low"] = bench["high"] = float("nan")
    columns = ["id", "low", "central", "high", "unit", "source_id", "location", "quote"]
    return pd.concat([params[columns], bench[columns]], ignore_index=True)


def value_in_quote(row) -> list[str]:
    """Return the values of a row that do not appear in its quote."""
    quote = normalise(str(row.quote))
    missing = []
    for column in ("low", "central", "high"):
        value = getattr(row, column)
        if pd.notna(value) and not any(form in quote for form in number_forms(value, row.unit)):
            missing.append(f"{column}={value:g}")
    return missing


def page_text(pdf: Path, page: int) -> str:
    """Text of one PDF page in layout and reading order (table cells differ between them)."""
    texts = []
    for options in (["-layout"], []):
        out = subprocess.run(
            ["pdftotext", *options, "-f", str(page), "-l", str(page), str(pdf), "-"],
            capture_output=True,
            text=True,
            check=True,
        )
        texts.append(normalise(out.stdout))
    return " | ".join(texts)


def download(url: str, folder: Path) -> Path:
    """Download a report once into the cache folder."""
    path = folder / (re.sub(r"\W+", "_", url.split("/")[-1])[-60:] + ".pdf")
    if not path.exists():
        response = requests.get(url, timeout=300)
        response.raise_for_status()
        path.write_bytes(response.content)
    return path


def verify(cache: Path) -> pd.DataFrame:
    """Check every sourced value; return one row per value with the outcome."""
    sources = pd.read_csv(REFERENCE / "sources.csv").set_index("source_id")["url"]
    rows = []
    for row in report_values().itertuples():
        pages = cited_pages(row.location)
        pdf = download(sources[row.source_id], cache)
        text = " ".join(page_text(pdf, page) for page in pages)
        parts = [part.strip() for part in str(row.quote).split(";")]
        rows.append(
            {
                "id": row.id,
                "pages": pages,
                "values_in_quote": not value_in_quote(row),
                "quote_on_page": all(normalise(part) in text for part in parts),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
    folder.mkdir(parents=True, exist_ok=True)
    result = verify(folder)
    print(result.to_string(index=False))
    failed = result[~(result["values_in_quote"] & result["quote_on_page"])]
    sys.exit(1 if len(failed) else 0)
