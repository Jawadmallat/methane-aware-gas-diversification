"""Checks on route lengths: geometry, validation against published distances, GGIT segments."""

import math

import pandas as pd
import pytest

import routes


def test_great_circle_quarter_meridian():
    assert routes.great_circle_km([(0, 0), (90, 0)]) == pytest.approx(math.pi / 2 * 6371.0)


def test_path_through_waypoint_is_sum_of_legs():
    legs = routes.great_circle_km([(0, 0), (0, 10)]) + routes.great_circle_km([(0, 10), (10, 10)])
    assert routes.great_circle_km([(0, 0), (0, 10), (10, 10)]) == pytest.approx(legs)


def test_sea_routes_match_published_port_distances_within_five_percent():
    checks = routes.distance_checks()
    assert checks["computed_over_reference"].between(0.95, 1.05).all()


def test_sea_routes_are_never_shorter_than_the_direct_great_circle():
    table = pd.read_csv(routes.REFERENCE / "sea_routes.csv")
    computed = routes.sea_routes().set_index("route_id")["distance"] * routes.KM_PER_NM
    for row in table.itertuples():
        direct = routes.great_circle_km(
            [
                routes.terminal_position(row.origin_terminal),
                routes.terminal_position(row.destination_terminal),
            ]
        )
        assert computed[row.route_id] >= direct


def test_pipeline_routes_use_the_named_length_field():
    table = routes.pipeline_routes().set_index("route_id")["distance"]
    # Medgaz: onshore route estimate (about 471 km) + 120 km + 210 km offshore
    assert table["DZA_pipe_medgaz"] == pytest.approx(470.66 + 120 + 210, abs=0.5)
    assert table["AZE_pipe_sgc"] == pytest.approx(693 + 1811 + 878)
