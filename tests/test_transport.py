"""Formula checks for the transport chain, using synthetic test values (not data)."""

import numpy as np
import pandas as pd
import pytest

import transport

TEST_VALUES = {  # synthetic round numbers chosen to make the arithmetic easy to check
    "liq_electricity": 0.02,
    "liq_flared_ng": 0.01,
    "liq_ch4": 0.03,
    "ccgt_efficiency": 0.5,
    "loading_electricity": 0.0,
    "loading_ng": 0.0,
    "ship_reference_distance": 4000,
    "ship_boil_off_fuel": 0.02,
    "ship_hfo": 0.01,
    "unloading_ng": 0.0,
    "regas_heat_ng": 0.02,
    "regas_pump_ng": 0.0,
    "pipe_compression_energy": 0.36,
    "pipe_turbine_efficiency": 0.3,
    "pipe_ch4_reference": 0.1,
    "pipe_reference_distance": 4000,
    "pipe_loss_rate_per_1000km": 0.1,
    "ng_ncv": 48.0,
    "ng_co2_ef": 56100,
    "hfo_co2_ef": 77400,
    "ncv_below_gcv": 10,
    "slip_lng_diesel": 0.2,
    "slip_lng_otto_medium": 3.0,
    "slip_lpdf_measured": 6.0,
    "us_feedgas_pipeline": 0.0,
    "pipe_ch4_low_factor": 0.5,
    "feedgas_pipeline_other": 0.0,
}


@pytest.fixture
def params() -> pd.DataFrame:
    table = pd.DataFrame({"central": TEST_VALUES})
    table["low"], table["high"] = np.nan, np.nan
    return table


def test_pipeline_leg_matches_hand_calculation(params):
    d = transport.central_parameters(params)
    leg = transport.pipeline_leg(d, 4000)
    assert leg["fuel"].item() == pytest.approx(0.1)
    assert leg["co2"].item() == pytest.approx(5.61)
    assert leg["ch4"].item() == pytest.approx(0.1)


def test_lng_shipping_scales_with_distance(params):
    d = transport.central_parameters(params)
    short = transport.lng_chain(d, 4000, 0.0)
    long = transport.lng_chain(d, 8000, 0.0)
    ship_fuel = 0.02
    assert long["fuel"].item() - short["fuel"].item() == pytest.approx(ship_fuel)
    liquefaction_fuel = 0.02 / 0.5 + 0.01
    assert short["fuel"].item() == pytest.approx(liquefaction_fuel + ship_fuel + 0.02)


def test_delivered_equals_upstream_when_chain_is_zero():
    table = pd.DataFrame(
        {
            "up_ch4": [0.1],
            "up_co2": [2.0],
            "chain_fuel": [0.0],
            "chain_co2": [0.0],
            "chain_ch4": [0.0],
        }
    )
    out = transport.add_delivered(table)
    assert out["di_gwp100"].item() == pytest.approx(29.8 * 0.1 + 2.0)


def test_missing_parameters_lists_required_values_without_a_central_value(params):
    params.loc["liq_electricity", "central"] = np.nan
    assert transport.missing_parameters(params) == ["liq_electricity"]


def test_routes_give_shortest_and_longest_alternative():
    table = pd.DataFrame(
        {
            "iso3": ["QAT", "QAT", "NOR"],
            "mode": ["lng", "lng", "pipeline"],
            "unit": ["nm", "nm", "km"],
            "distance": [6000.0, 11000.0, 650.0],
        }
    )
    routes = transport.load_routes(table).set_index(["iso3", "mode"])
    assert tuple(routes.loc[("QAT", "lng"), ["low", "high"]]) == (6000, 11000)
