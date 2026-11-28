"""Checks on rank stability and the tornado table."""

import pandas as pd
import pytest

import uncertainty


def test_rank_stability_counts_top_positions():
    draws = pd.DataFrame(
        {
            "draw": [0, 0, 0, 1, 1, 1],
            "iso3": ["A", "B", "C"] * 2,
            "mode": ["lng"] * 6,
            "di_gwp100": [1.0, 2.0, 3.0, 2.5, 2.0, 3.0],
        }
    )
    table = uncertainty.rank_stability(draws, top_k=1).set_index("iso3")
    assert table.loc["A", "prob_top1"] == pytest.approx(0.5)
    assert table.loc["B", "prob_top1"] == pytest.approx(0.5)
    assert table.loc["C", "prob_top1"] == 0.0


def test_tornado_measures_change_from_central_case():
    sens = pd.DataFrame(
        {
            "case": ["central", "demand flat"],
            "min_intensity": [4.0, 5.0],
            "baseline_2024": [6.0, 6.0],
            "feasible": [True, True],
        }
    )
    sources = pd.DataFrame(
        {
            "case": ["emission source: EDGAR only"],
            "min_intensity": [3.5],
            "baseline_2024": [5.5],
            "feasible": [True],
        }
    )
    table = uncertainty.tornado(sens, sources).set_index("case")
    assert table.loc["demand flat", "delta_min"] == pytest.approx(1.0)
    assert table.loc["emission source: EDGAR only", "gap_to_baseline"] == pytest.approx(-2.0)
    assert list(table.index) == ["demand flat", "emission source: EDGAR only"]
