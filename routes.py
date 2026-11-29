"""Route lengths for the transport chain, computed from open data where possible.

- Sea routes: great-circle legs from the GEM GGIT export terminal through named
  open-water waypoints (straits, canals, capes) to the GGIT import terminal at Rotterdam
  (Gate) or Barcelona. Waypoints are in data/reference/sea_waypoints.csv.
- Pipeline routes: sum of GEM GGIT segment lengths (data/reference/pipeline_segments.csv
  names each segment and the length field used).
- Routes with a length taken from a report (Russia, JEC): data/reference/transport_routes.csv.
"""

from functools import cache

import numpy as np
import pandas as pd

import config
import data_processing as dp

REFERENCE = config.REPO_ROOT / "data/reference"
EARTH_RADIUS_KM = 6371.0
KM_PER_NM = 1.852  # international nautical mile


def great_circle_km(points: list[tuple[float, float]]) -> float:
    """Length (km) of a path of (lat, lon) points joined by great-circle legs."""
    lat, lon = np.radians(np.array(points, dtype=float)).T
    dlat, dlon = np.diff(lat), np.diff(lon)
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(dlon / 2) ** 2
    return float(np.sum(2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))))


def waypoints() -> dict[str, tuple[float, float]]:
    """Named sea waypoints as (lat, lon)."""
    table = pd.read_csv(REFERENCE / "sea_waypoints.csv")
    return {row.waypoint: (row.lat, row.lon) for row in table.itertuples()}


def terminal_position(name: str) -> tuple[float, float]:
    """(lat, lon) of a GGIT LNG terminal: the mean over its units, which must agree."""
    units = dp.ggit_lng_terminals()
    rows = units[units["TerminalName"].eq(name)][["Latitude", "Longitude"]].dropna()
    if rows.empty or (rows.max() - rows.min()).max() > 0.5:
        raise ValueError(f"No single position for terminal {name!r}")
    return float(rows["Latitude"].mean()), float(rows["Longitude"].mean())


def path_km(start: tuple[float, float], via: str, end: tuple[float, float]) -> float:
    """Great-circle length of start -> waypoints (';'-separated names) -> end."""
    named = waypoints()
    middle = [named[name] for name in via.split(";") if name]
    return great_circle_km([start, *middle, end])


@cache
def sea_routes() -> pd.DataFrame:
    """LNG route lengths in nautical miles."""
    table = pd.read_csv(REFERENCE / "sea_routes.csv")
    table["distance"] = [
        path_km(
            terminal_position(row.origin_terminal),
            row.waypoints,
            terminal_position(row.destination_terminal),
        )
        / KM_PER_NM
        for row in table.itertuples()
    ]
    return table.assign(mode="lng", unit="nm", source="GGIT terminals + waypoints")


@cache
def pipeline_routes() -> pd.DataFrame:
    """Pipeline route lengths (km): the sum of the named GGIT segments."""
    segments = pd.read_csv(REFERENCE / "pipeline_segments.csv", keep_default_na=False)
    pipes = dp.ggit_pipelines()
    lengths = []
    for row in segments.itertuples():
        match = pipes[pipes["PipelineName"].eq(row.pipeline)]
        match = match[match["SegmentName"].fillna("").eq(row.segment)]
        if len(match) != 1:
            raise ValueError(f"Expected one GGIT segment for {row.pipeline} / {row.segment!r}")
        lengths.append(float(match[row.length_field].iloc[0]))
    segments["length_km"] = lengths
    table = segments.groupby(["route_id", "iso3"], as_index=False)["length_km"].sum()
    return table.rename(columns={"length_km": "distance"}).assign(
        mode="pipeline", unit="km", source="GGIT segment lengths"
    )


def report_routes() -> pd.DataFrame:
    """Routes whose length is taken from a report (with source and page)."""
    table = pd.read_csv(REFERENCE / "transport_routes.csv")
    return table.assign(source=table["source_id"])


def all_routes() -> pd.DataFrame:
    """Every route with iso3, mode, distance, unit and source."""
    columns = ["route_id", "iso3", "mode", "distance", "unit", "source"]
    parts = [sea_routes(), pipeline_routes(), report_routes()]
    table = pd.concat([part[columns] for part in parts], ignore_index=True)
    if not table["distance"].gt(0).all():
        raise ValueError("Route distances must be positive.")
    return table


def distance_checks() -> pd.DataFrame:
    """Compare computed sea distances with published port-to-port distances."""
    table = pd.read_csv(REFERENCE / "sea_distance_checks.csv")
    table["computed_km"] = [
        path_km(
            (row.origin_lat, row.origin_lon),
            row.waypoints,
            terminal_position(row.destination_terminal),
        )
        for row in table.itertuples()
    ]
    table["computed_over_reference"] = table["computed_km"] / table["reference_km"]
    return table[
        ["check_id", "reference_km", "computed_km", "computed_over_reference", "source_id"]
    ]
