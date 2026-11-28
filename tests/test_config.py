"""Checks on shared constants."""

import config


def test_methane_density_at_15_degrees():
    assert abs(config.CH4_DENSITY_KG_M3 - 0.6785) < 0.0005


def test_gwp_values_are_ar6_fossil():
    assert (config.GWP100_CH4, config.GWP20_CH4) == (29.8, 82.5)
