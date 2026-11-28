"""Checks on number formatting for the LaTeX documents."""

import reporting


def test_number_formatting():
    assert reporting.fmt(1234.567) == "1{,}234.6"
    assert reporting.fmt(-1.5, 2) == "$-$1.50"
    assert reporting.pct(0.4567, 1) == r"45.7\%"
    assert reporting.fmt(float("nan")) == "n/a"


def test_collect_returns_every_headline_number():
    numbers = reporting.collect()
    for key in ("BaselineIntensity", "STwoMin", "LeverProcurement", "BacktestAPE"):
        assert numbers[key] and numbers[key] != "n/a"
