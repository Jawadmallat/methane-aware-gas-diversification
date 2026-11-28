"""Checks on projection models, empirical calibration and pipeline availability."""

import numpy as np
import pandas as pd
import pytest

import supply_projection as sp

YEARS = np.arange(2010, 2020)


def test_loglinear_recovers_constant_growth():
    values = 100 * 1.05 ** (YEARS - 2010)
    point, bounds = sp.fit_predict(YEARS, values, np.array([2025]), "loglinear")
    assert point[0] == pytest.approx(100 * 1.05**15, rel=1e-6)
    low, high = bounds[0.80]
    assert low[0] <= point[0] <= high[0]


def test_persistence_and_decline_forecasts():
    values = np.linspace(100, 109, 10)
    point, _ = sp.fit_predict(YEARS, values, np.array([2021, 2024]), "persistence")
    assert list(point) == [109, 109]
    point, bounds = sp.fit_predict(YEARS, values, np.array([2021]), "decline", decline_rate=0.1)
    assert point[0] == pytest.approx(109 * 0.9**2)
    assert bounds == {}


def test_fit_predict_validates_inputs():
    with pytest.raises(ValueError):
        sp.fit_predict(YEARS[:3], np.ones(3), np.array([2021]), "linear")
    with pytest.raises(ValueError):
        sp.fit_predict(YEARS, np.ones(10), np.array([2021]), "decline")


def test_calibrated_bounds_cover_by_construction():
    rng = np.random.default_rng(0)
    rows = [
        {"model": "m", "horizon": h, "log_error": e}
        for h in range(1, 8)
        for e in rng.normal(0, 0.05 * np.sqrt(h), 400)
    ]
    quantiles = sp.error_quantiles(pd.DataFrame(rows))
    low, high = sp.calibrated_bounds(np.array([1.0]), np.array([4]), quantiles, "m", 0.80)
    assert low[0] == pytest.approx(np.exp(-1.2816 * 0.1), abs=0.01)
    assert high[0] == pytest.approx(np.exp(1.2816 * 0.1), abs=0.01)


def test_pipeline_availability_is_capped(monkeypatch):
    history = {
        "gas_production_bcm": pd.Series({2024: 100.0}),
        "gas_consumption_bcm": pd.Series({2024: 20.0}),
    }
    monkeypatch.setattr(sp, "series", lambda iso3, column="gas_production_bcm": history[column])
    projections = pd.DataFrame(
        {
            "iso3": "X",
            "variable": ["gas_production_bcm", "gas_consumption_bcm"],
            "year": 2030,
            "central": [120.0, 20.0],
            "low80": [90.0, 15.0],
            "high80": [150.0, 25.0],
        }
    )
    out = sp.pipeline_availability(
        pd.Series({"X": 40.0}), pd.Series({"X": 45.0}), projections, 2024
    )
    row = out.iloc[0]
    assert row["central"] == pytest.approx(45.0)  # 40 * 100/80 = 50, capped at 45
    assert row["low80"] == pytest.approx(40 * 65 / 80)
