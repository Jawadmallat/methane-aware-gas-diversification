"""Gas production projections with a hold-out back-test, and pipeline supply available to the EU.

Models (fitted per country on annual EIA production):
- persistence: future years equal the last observed year;
- linear: OLS trend in levels;
- loglinear: OLS trend in logs (constant growth or decline rate);
- decline: last year declining at a fixed rate d (existing fields only, as in the proposal's
  formula without new fields); used only when d has been entered.

Model-based intervals follow Lecture 4. Because they under-cover in the back-test, the
reported intervals are empirical: quantiles of past log forecast errors by horizon, learned
on an earlier window (fit to 2011, test 2012-2018) and checked on a later one (fit to 2018,
test 2019-2025).
"""

import numpy as np
import pandas as pd
from scipy import stats

import data_processing as dp

TREND_MODELS = ("persistence", "linear", "loglinear")
LEVELS = (0.80, 0.95)
EARLY = (range(2002, 2012), range(2012, 2019))
LATE = (range(2009, 2019), range(2019, 2026))


def fit_predict(years, values, target_years, model: str, decline_rate: float | None = None):
    """Return point forecasts and model-based interval bounds {level: (low, high)}."""
    years, values, target_years = (
        np.asarray(a, dtype=float) for a in (years, values, target_years)
    )
    if len(years) != len(values) or len(years) < 4:
        raise ValueError("Need at least 4 matching observations to fit a model.")
    horizon = target_years - years[-1]
    n = len(years)
    if model == "decline":
        if decline_rate is None or not 0 <= decline_rate < 1:
            raise ValueError("The decline model needs a rate in [0, 1).")
        return values[-1] * (1 - decline_rate) ** horizon, {}
    if model == "persistence":
        sigma = np.diff(np.log(values)).std(ddof=1)
        point = np.full(len(target_years), values[-1])
        bounds = {}
        for level in LEVELS:
            spread = stats.t.ppf(0.5 + level / 2, n - 2) * sigma * np.sqrt(horizon)
            bounds[level] = (values[-1] * np.exp(-spread), values[-1] * np.exp(spread))
        return point, bounds
    if model not in TREND_MODELS:
        raise ValueError(f"Unknown model {model}")
    y = np.log(values) if model == "loglinear" else values
    t = years - years.mean()
    slope, intercept = np.polyfit(t, y, 1)
    sigma = np.sqrt(((y - intercept - slope * t) ** 2).sum() / (n - 2))
    t0 = target_years - years.mean()
    centre = intercept + slope * t0
    scale = sigma * np.sqrt(1 + 1 / n + t0**2 / (t**2).sum())
    bounds = {}
    for level in LEVELS:
        q = stats.t.ppf(0.5 + level / 2, n - 2)
        low, high = centre - q * scale, centre + q * scale
        bounds[level] = (np.exp(low), np.exp(high)) if model == "loglinear" else (low, high)
    return (np.exp(centre) if model == "loglinear" else centre), bounds


def series(iso3: str, column: str = "gas_production_bcm") -> pd.Series:
    """Return a country's positive annual EIA series, indexed by year."""
    table = dp.eia_international()
    rows = table[table["iso3"].eq(iso3)].set_index("year")[column].dropna()
    return rows[rows.gt(0)]


def backtest(countries, window, models, decline_rate=None) -> pd.DataFrame:
    """Fit each model on the window's fit years and score forecasts of its test years."""
    fit_years, test_years = window
    rows = []
    for iso3 in countries:
        data = series(iso3)
        train, test = data.reindex(fit_years).dropna(), data.reindex(test_years).dropna()
        if len(train) < len(fit_years) or test.empty:
            continue
        for model in models:
            point, bounds = fit_predict(
                train.index, train.to_numpy(), test.index, model, decline_rate
            )
            for i, (year, actual) in enumerate(test.items()):
                row = {"iso3": iso3, "model": model, "year": year, "actual": actual}
                row.update(forecast=point[i], horizon=year - fit_years[-1])
                row["ape"] = abs(point[i] - actual) / actual
                row["log_error"] = np.log(actual / point[i])
                for level, (low, high) in bounds.items():
                    row[f"model_hit_{int(level * 100)}"] = bool(low[i] <= actual <= high[i])
                rows.append(row)
    return pd.DataFrame(rows)


def error_quantiles(scores: pd.DataFrame) -> pd.DataFrame:
    """Fit log-error quantiles as c * sqrt(h) per model and level (least squares on h)."""
    rows = []
    for model, group in scores.groupby("model"):
        h = group["horizon"].to_numpy(dtype=float)
        for level in LEVELS:
            entry = {"model": model, "level": level}
            for side, q in (("low", (1 - level) / 2), ("high", (1 + level) / 2)):
                per_h = group.groupby("horizon")["log_error"].quantile(q)
                root = np.sqrt(per_h.index.to_numpy(dtype=float))
                entry[f"c_{side}"] = (root * per_h.to_numpy()).sum() / (root**2).sum()
            entry["median_bias"] = np.median(group["log_error"] / np.sqrt(h))
            rows.append(entry)
    return pd.DataFrame(rows)


def calibrated_bounds(point, horizon, quantiles: pd.DataFrame, model: str, level: float):
    """Return empirical interval bounds around point forecasts for given horizons."""
    row = quantiles[(quantiles["model"] == model) & (quantiles["level"] == level)].iloc[0]
    root = np.sqrt(np.asarray(horizon, dtype=float))
    return point * np.exp(row["c_low"] * root), point * np.exp(row["c_high"] * root)


def evaluate(scores: pd.DataFrame, quantiles: pd.DataFrame) -> pd.DataFrame:
    """Error and interval coverage per model: model-based and empirically calibrated."""
    rows = []
    for model, group in scores.groupby("model"):
        row = {"model": model, "n_forecasts": len(group), "n_countries": group["iso3"].nunique()}
        row["median_ape"] = group["ape"].median()
        row["median_ape_h5plus"] = group.loc[group["horizon"].ge(5), "ape"].median()
        for level in LEVELS:
            pct = int(level * 100)
            if f"model_hit_{pct}" in group:
                row[f"model_coverage_{pct}"] = group[f"model_hit_{pct}"].mean()
            if model in set(quantiles["model"]):
                low, high = calibrated_bounds(
                    group["forecast"].to_numpy(), group["horizon"], quantiles, model, level
                )
                hit = (group["actual"].to_numpy() >= low) & (group["actual"].to_numpy() <= high)
                row[f"calibrated_coverage_{pct}"] = hit.mean()
        rows.append(row)
    return pd.DataFrame(rows)


def select_model(metrics: pd.DataFrame) -> str:
    """Pick the model with the lowest long-horizon error on the later (evaluation) window."""
    return metrics.sort_values("median_ape_h5plus").iloc[0]["model"]


def project(iso3, model, fit_years, target_years, quantiles, column, decline_rate=None):
    """Project one series with empirical 80% bounds."""
    data = series(iso3, column).reindex(fit_years).dropna()
    point, _ = fit_predict(data.index, data.to_numpy(), target_years, model, decline_rate)
    horizon = np.asarray(target_years) - fit_years[-1]
    low, high = calibrated_bounds(point, horizon, quantiles, model, 0.80)
    return pd.DataFrame(
        {
            "iso3": iso3,
            "variable": column,
            "year": target_years,
            "central": point,
            "low80": low,
            "high80": high,
        }
    )


def pipeline_availability(
    eu_flows: pd.Series, history_max: pd.Series, projections: pd.DataFrame, base_year: int
) -> pd.DataFrame:
    """Scale each pipeline exporter's EU flow by its exportable-gas index, capped by history.

    Exportable gas = production - consumption, relative to base_year. For net importers
    (exportable <= 0 in base_year, e.g. the UK) the production index is used instead. The
    cap is the largest annual EU import from that origin in the data (a capacity proxy).
    """
    rows = []
    for iso3, flow in eu_flows.items():
        proj = projections[projections["iso3"].eq(iso3)].set_index(["variable", "year"])
        prod_base = series(iso3).get(base_year)
        cons_base = series(iso3, "gas_consumption_bcm").get(base_year)
        exporter = prod_base - cons_base > 0
        for year in sorted(proj.index.get_level_values("year").unique()):
            p = proj.loc[("gas_production_bcm", year)]
            c = proj.loc[("gas_consumption_bcm", year)]
            if exporter:
                base = prod_base - cons_base
                values = (
                    p["low80"] - c["high80"],
                    p["central"] - c["central"],
                    p["high80"] - c["low80"],
                )
            else:
                base = prod_base
                values = (p["low80"], p["central"], p["high80"])
            cap = history_max.get(iso3, np.inf)
            low, central, high = (min(max(flow * v / base, 0.0), cap) for v in values)
            rows.append(
                {
                    "iso3": iso3,
                    "mode": "pipeline",
                    "year": year,
                    "index_basis": "exportable" if exporter else "production",
                    "low80": low,
                    "central": central,
                    "high80": high,
                }
            )
    return pd.DataFrame(rows)
