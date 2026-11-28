"""Checks on the import-mix linear programme and the scenario rules."""

import pandas as pd
import pytest

import optimization
import scenarios as sc

SUPPLY = pd.DataFrame(
    {
        "iso3": ["A", "B", "C", "C"],
        "mode": ["pipeline", "lng", "lng", "pipeline"],
        "available_bcm": [50.0, 60.0, 40.0, 40.0],
        "di": [2.0, 6.0, 4.0, 3.0],
    }
)


def test_lp_fills_cleanest_supply_first_within_caps():
    result = optimization.solve(SUPPLY, "di", demand_bcm=100.0, share_cap=0.5)
    volumes = result["mix"].set_index(["iso3", "mode"])["bcm"]
    assert volumes[("A", "pipeline")] == pytest.approx(50.0)
    assert volumes[("C", "pipeline")] == pytest.approx(40.0)
    assert volumes[("C", "lng")] == pytest.approx(10.0)  # country C capped at 50
    assert result["intensity"] == pytest.approx((2 * 50 + 3 * 40 + 4 * 10) / 100)
    assert result["hhi"] <= 0.5 + 1e-9


def test_lp_maximum_is_not_below_minimum():
    low = optimization.solve(SUPPLY, "di", 100.0, 0.6)
    high = optimization.solve(SUPPLY, "di", 100.0, 0.6, maximise=True)
    assert high["intensity"] >= low["intensity"]


def test_lp_reports_shortfall_instead_of_relaxing():
    result = optimization.solve(SUPPLY, "di", demand_bcm=200.0, share_cap=0.4)
    assert not result["feasible"]
    assert result["shortfall_bcm"] == pytest.approx(200 - (50 + 60 + 80))


def test_hormuz_and_russia_rules_remove_supply():
    eu_base = pd.DataFrame(
        {
            "iso3": ["RUS", "QAT", "NOR"],
            "mode": ["pipeline", "lng", "pipeline"],
            "bcm": [30, 10, 80],
        }
    )
    pipeline = pd.DataFrame(
        {"iso3": ["NOR"], "mode": ["pipeline"], "year": [2030], "central": [75.0]}
    )
    closed = sc.availability(sc.SCENARIOS[1], 2030, eu_base, pipeline, "central")
    assert "RUS" not in set(closed["iso3"])
    assert not closed["iso3"].isin(sc.HORMUZ_EXPORTERS).any()
    opened = sc.availability(sc.SCENARIOS[0], 2030, eu_base, pipeline, "central")
    assert opened.set_index("iso3").loc["NOR", "available_bcm"] == 75.0
    assert opened.set_index("iso3").loc["QAT", "available_bcm"] > 0


def test_eu_mr_pathway_caps_only_from_2035():
    table = pd.DataFrame({"up_ch4": [0.5, 0.01]})
    assert sc.apply_pathway(table, "eu_mr", 2030)["up_ch4"].tolist() == [0.5, 0.01]
    capped = sc.apply_pathway(table, "eu_mr", 2035)["up_ch4"]
    assert capped.iloc[0] == pytest.approx(sc.mr_cap_ch4_g_per_mj(38.5))
    assert capped.iloc[1] == 0.01
    with pytest.raises(ValueError):
        sc.apply_pathway(table, "unknown", 2030)
