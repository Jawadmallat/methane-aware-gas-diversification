"""Checks on lever sizing."""

import pandas as pd
import pytest

import levers


def test_mt_conversion_uses_common_calorific_value():
    # 1 g/MJ over 100 bcm at 38.5 MJ/m3 = 3,850 PJ x 1 g/MJ = 3.85 Mt
    assert levers.mt_per_year(1.0, 100.0) == pytest.approx(3.85)


def test_prorata_mix_weights_by_availability(monkeypatch):
    supply = pd.DataFrame(
        {"iso3": ["A", "B"], "mode": ["lng", "lng"], "available_bcm": [30.0, 10.0]}
    )
    values = pd.DataFrame({"iso3": ["A", "B"], "mode": ["lng", "lng"], "di": [2.0, 6.0]})
    monkeypatch.setattr(levers.scenario_analysis, "with_intensity", lambda *a: values)
    assert levers.prorata_intensity(supply, None, "bau", 2030, "gwp100", 20.0) == pytest.approx(3.0)
    assert pd.isna(levers.prorata_intensity(supply, None, "bau", 2030, "gwp100", 50.0))


def test_us_rule_effect_is_zero_without_us_supply():
    components = pd.DataFrame({"iso3": ["NOR"], "mode": ["pipeline"]})
    mix = pd.DataFrame({"iso3": ["NOR"], "share": [1.0]})
    assert levers.us_rule_effect(mix, components, 2030, "gwp100") == 0.0
