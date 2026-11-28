"""Checks on intensity conversions, attribution and summaries."""

import pandas as pd
import pytest

import config
import intensity


def test_loss_rate_of_one_percent():
    one_percent = 1e9 * config.CH4_DENSITY_KG_M3 * config.CH4_FRACTION_DEFAULT / 1000 / 100
    assert intensity.loss_rate(pd.Series([one_percent])).iloc[0] == pytest.approx(1.0)


def test_loss_rate_rejects_bad_fraction():
    with pytest.raises(ValueError):
        intensity.loss_rate(pd.Series([1.0]), ch4_fraction=1.5)


def test_gas_attribution_uses_energy_share_only_when_combined():
    prod = pd.DataFrame(
        {"gas_production_bcm": [10.0], "gas_production_pj": [390.0], "gas_energy_share": [0.4]},
        index=pd.Index(["AAA"], name="iso3"),
    )
    emissions = pd.DataFrame({"iso3": ["AAA"], "ch4_kt": [100.0]})
    combined = intensity.gas_attributed(emissions, prod, True, "x")
    gas_only = intensity.gas_attributed(emissions, prod, False, "y")
    assert combined["mi_t_per_bcm"].item() == pytest.approx(4000.0)
    assert gas_only["mi_t_per_bcm"].item() == pytest.approx(10000.0)


def test_summary_falls_back_to_median_without_headline_source():
    members = pd.DataFrame(
        {
            "iso3": ["NOR"] * 3,
            "source": ["edgar", "climate_trace", "satellite_2019"],
            "mi_t_per_bcm": [600.0, 1200.0, 900.0],
        }
    )
    table = intensity.summary(members, headline="iea")
    assert table["headline_source"].item() == "median"
    assert table["mi_headline"].item() == 900.0
    assert (table["mi_min"].item(), table["mi_max"].item()) == (600.0, 1200.0)


def test_real_members_cover_all_eu_suppliers():
    members = intensity.source_members(config.BASE_YEAR)
    for iso3 in ("NOR", "USA", "DZA", "RUS", "QAT", "AZE"):
        assert members.loc[members["iso3"].eq(iso3), "source"].nunique() >= 2
    assert members["gas_bcm"].ge(intensity.MIN_GAS_BCM).all()
    assert members["loss_rate_pct"].between(0, 20).all()
