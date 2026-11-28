"""Checks on portfolio weighting, Monte Carlo aggregation and origin mapping."""

import numpy as np
import pandas as pd
import pytest

import data_processing as dp
import portfolio

SHARES = pd.DataFrame(
    {
        "iso3": ["A", "B", "C"],
        "mode": ["lng", "pipeline", "lng"],
        "bcm": [1, 3, 1],
        "pj": [1.0, 3.0, 1.0],
    }
)


def test_weighted_intensity_uses_energy_weights_and_reports_coverage():
    values = pd.DataFrame({"iso3": ["A", "B"], "mode": ["lng", "pipeline"], "x": [10.0, 2.0]})
    value, coverage = portfolio.weighted_intensity(SHARES, values, "x")
    assert value == pytest.approx((10 * 1 + 2 * 3) / 4)
    assert coverage == pytest.approx(0.8)


def test_intensity_draws_aggregate_each_draw_separately():
    draws = pd.DataFrame(
        {
            "draw": [0, 0, 0, 1, 1, 1],
            "iso3": ["A", "B", "C"] * 2,
            "mode": ["lng", "pipeline", "lng"] * 2,
            "di": [1.0, 1.0, 1.0, 2.0, 4.0, 2.0],
        }
    )
    result = portfolio.intensity_draws(SHARES, draws, "di")
    np.testing.assert_allclose(result, [1.0, (2 + 12 + 2) / 5])


def test_monthly_origin_shares_sum_to_one_and_map_transit():
    table = dp.eu_origin_volumes_monthly(2025)
    assert table["share"].sum() == pytest.approx(1.0)
    assert not table["iso3"].isin(["TUN", "ALB", "SRB", "UKR", "BLR", "TUR"]).any()


def test_undisclosed_variant_only_adds_russian_pipeline_gas():
    base = dp.eu_supplier_shares(2024).set_index(["iso3", "mode"])["bcm"]
    variant = dp.eu_supplier_shares(2024, undisclosed_to_russia=True).set_index(["iso3", "mode"])[
        "bcm"
    ]
    added = (variant - base).fillna(0)
    assert added.drop(("RUS", "pipeline")).abs().max() == pytest.approx(0.0)
    assert added[("RUS", "pipeline")] == pytest.approx(dp.undisclosed_pipeline_gas(2024)[0])
