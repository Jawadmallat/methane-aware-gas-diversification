"""Transport-chain emissions (pipeline or LNG) and delivered intensity (DI) by supplier.

Chain parameters come from data/reference/transport_parameters.csv (value, page and quote
from the cited source) and route lengths from routes.py (GEM GGIT terminals and pipelines).
Chain emissions are computed per MJ of gas delivered (net calorific value, as in the
sources) and converted to gross calorific value to match the upstream intensities.
"""

import numpy as np
import pandas as pd

import config
import routes as route_data

PARAMETERS = config.REPO_ROOT / "data/reference/transport_parameters.csv"
# Small suppliers without their own route use the nearest comparable export route.
PROXY_ROUTE = {"GNQ": "NGA", "CMR": "NGA", "COG": "AGO", "SEN": "MRT", "MEX": "USA", "IDN": "QAT"}
REQUIRED = [
    "liq_electricity",
    "liq_flared_ng",
    "liq_ch4",
    "ccgt_efficiency",
    "loading_electricity",
    "loading_ng",
    "ship_reference_distance",
    "ship_boil_off_fuel",
    "ship_hfo",
    "unloading_ng",
    "regas_heat_ng",
    "regas_pump_ng",
    "pipe_compression_energy",
    "pipe_turbine_efficiency",
    "pipe_ch4_reference",
    "pipe_reference_distance",
    "pipe_loss_rate_per_1000km",
    "ng_ncv",
    "ng_co2_ef",
    "hfo_co2_ef",
    "ncv_below_gcv",
    "slip_lng_diesel",
    "slip_lng_otto_medium",
    "slip_lpdf_measured",
    "us_feedgas_pipeline",
    "pipe_ch4_low_factor",
    "feedgas_pipeline_other",
]


def load_parameters(path=None) -> pd.DataFrame:
    """Return parameters indexed by id with numeric low, central and high values."""
    table = pd.read_csv(path or PARAMETERS).set_index("parameter_id")
    for column in ("low", "central", "high"):
        table[column] = pd.to_numeric(table[column], errors="coerce")
    return table


def missing_parameters(params: pd.DataFrame) -> list[str]:
    """List required parameters that have no central value yet."""
    return [p for p in REQUIRED if p not in params.index or pd.isna(params.at[p, "central"])]


def load_routes(table: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return the shortest and longest route alternative per supplier and mode."""
    table = route_data.all_routes() if table is None else table
    if (table["distance"] <= 0).any():
        raise ValueError("Route distances must be positive.")
    return table.groupby(["iso3", "mode", "unit"], as_index=False)["distance"].agg(
        low="min", high="max"
    )


def _triangular(rng: np.random.Generator, low, mode, high, n: int) -> np.ndarray:
    """Draw from a triangular distribution, or return the mode if the range is empty."""
    values = sorted(v for v in (low, mode, high) if pd.notna(v))
    if len(values) < 3 or values[0] == values[2]:
        return np.full(n, mode)
    return rng.triangular(values[0], values[1], values[2], n)


def sample_parameters(params: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Draw n parameter sets: triangular where a range is given, otherwise fixed."""
    draws = {}
    for pid, row in params.iterrows():
        draws[pid] = _triangular(rng, row["low"], row["central"], row["high"], n)
    draws = pd.DataFrame(draws)
    p = params["central"]
    draws["slip_fraction"] = (
        rng.triangular(p["slip_lng_diesel"], p["slip_lng_otto_medium"], p["slip_lpdf_measured"], n)
        / 100
    )
    rate = params.loc["pipe_loss_rate_per_1000km"]
    high_factor = rate["high"] / rate["central"] if pd.notna(rate["high"]) else 1.0
    draws["pipe_leak_factor"] = rng.triangular(p["pipe_ch4_low_factor"], 1.0, high_factor, n)
    return draws


def central_parameters(params: pd.DataFrame) -> pd.DataFrame:
    """Return a single parameter set at the central values (for the headline result)."""
    draws = pd.DataFrame([params["central"].to_dict()])
    p = params["central"]
    draws["slip_fraction"] = p["slip_lng_otto_medium"] / 100
    draws["pipe_leak_factor"] = 1.0
    return draws


def pipeline_leg(d: pd.DataFrame, distance_km) -> dict:
    """Fuel use (MJ/MJ), CO2 and CH4 (g/MJ, NCV basis) of pipeline transport over a distance."""
    tonnes_per_mj = 1 / (d["ng_ncv"] * 1000)
    fuel = d["pipe_compression_energy"] * distance_km * tonnes_per_mj / d["pipe_turbine_efficiency"]
    leak_per_km = d["pipe_ch4_reference"] / d["pipe_reference_distance"] * d["pipe_leak_factor"]
    return {"fuel": fuel, "co2": fuel * d["ng_co2_ef"] / 1000, "ch4": leak_per_km * distance_km}


def lng_chain(d: pd.DataFrame, distance_nm, feedgas_km) -> dict:
    """Fuel use, CO2 and CH4 (NCV basis) of liquefaction, shipping and regasification."""
    liquefaction = (
        (d["liq_electricity"] + d["loading_electricity"]) / d["ccgt_efficiency"]
        + d["liq_flared_ng"]
        + d["loading_ng"]
    )
    scale = distance_nm / d["ship_reference_distance"]
    ship_gas = d["ship_boil_off_fuel"] * scale
    ship_hfo = d["ship_hfo"] * scale
    regas = d["unloading_ng"] + d["regas_heat_ng"] + d["regas_pump_ng"]
    feed = pipeline_leg(d, feedgas_km)
    fuel = liquefaction + ship_gas + regas + feed["fuel"]
    co2 = fuel * d["ng_co2_ef"] / 1000 + ship_hfo * d["hfo_co2_ef"] / 1000
    slip = d["slip_fraction"] * ship_gas * 1000 / d["ng_ncv"]
    return {"fuel": fuel, "co2": co2, "ch4": d["liq_ch4"] + slip + feed["ch4"]}


def chain_for_supplier(d: pd.DataFrame, iso3: str, mode: str, routes: pd.DataFrame, rng) -> dict:
    """Sample a route length and return chain fuel, CO2 and CH4 on the GCV basis."""
    key = iso3 if ((routes["iso3"] == iso3) & (routes["mode"] == mode)).any() else None
    key = key or PROXY_ROUTE.get(iso3)
    match = routes[(routes["iso3"] == key) & (routes["mode"] == mode)]
    if match.empty:
        nan = pd.Series(np.nan, index=d.index)
        return {"fuel": nan, "co2": nan, "ch4": nan}
    low, high = match[["low", "high"]].iloc[0]
    distance = rng.uniform(low, high, len(d)) if len(d) > 1 else np.array([(low + high) / 2])
    if mode == "pipeline":
        chain = pipeline_leg(d, distance)
    else:
        feed = d["us_feedgas_pipeline"] if iso3 == "USA" else d["feedgas_pipeline_other"]
        chain = lng_chain(d, distance, feed)
    to_gcv = 1 - d["ncv_below_gcv"] / 100
    return {"fuel": chain["fuel"], "co2": chain["co2"] * to_gcv, "ch4": chain["ch4"] * to_gcv}


def upstream_picks(
    members: pd.DataFrame, ensemble: tuple[str, ...], iso3: str, chosen: np.ndarray, rng
) -> np.ndarray:
    """Return (CH4, CO2) g/MJ per draw for one country, following the draw's chosen source.

    If the country lacks the chosen source, one of its available sources is used instead.
    """
    rows = members[members["source"].isin(ensemble) & members["iso3"].eq(iso3)]
    rows = rows.dropna(subset=["ch4_g_per_mj"]).set_index("source")
    values = rows[["ch4_g_per_mj", "co2_g_per_mj"]]
    fallback = values.to_numpy()[rng.integers(0, len(values), len(chosen))]
    picked = values.reindex(chosen).to_numpy()
    return np.where(np.isnan(picked), fallback, picked)


def delivered_draws(
    suppliers: pd.DataFrame,
    members: pd.DataFrame,
    params: pd.DataFrame | None,
    ensemble: tuple[str, ...],
    n: int = 5000,
    seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """Monte Carlo draws of delivered intensity for every supplier-mode pair.

    Each draw picks one emission source for all countries (so source errors stay
    correlated across a portfolio), samples the chain parameters and route lengths, and
    returns g CO2e per MJ (GCV) under both GWPs. With params=None the chain is set to zero
    (upstream-only intensity).
    """
    rng = np.random.default_rng(seed)
    available = [s for s in ensemble if s in set(members["source"])]
    chosen = rng.choice(available, n)
    draws = sample_parameters(params, n, rng) if params is not None else None
    routes = load_routes() if params is not None else None
    covered = set(members.loc[members["source"].isin(ensemble), "iso3"])
    frames = []
    for iso3, mode in suppliers[["iso3", "mode"]].drop_duplicates().itertuples(index=False):
        if iso3 not in covered:
            continue
        picks = upstream_picks(members, ensemble, iso3, chosen, rng)
        frame = pd.DataFrame({"draw": np.arange(n), "iso3": iso3, "mode": mode, "source": chosen})
        frame["up_ch4"], frame["up_co2"] = picks[:, 0], picks[:, 1]
        if draws is None:
            frame["chain_fuel"] = frame["chain_co2"] = frame["chain_ch4"] = 0.0
        else:
            chain = chain_for_supplier(draws, iso3, mode, routes, rng)
            frame["chain_fuel"] = chain["fuel"].to_numpy()
            frame["chain_co2"] = chain["co2"].to_numpy()
            frame["chain_ch4"] = chain["ch4"].to_numpy()
        frames.append(frame)
    return add_delivered(pd.concat(frames, ignore_index=True))


def add_delivered(table: pd.DataFrame) -> pd.DataFrame:
    """Add DI under both GWPs: upstream grossed up for fuel burned in the chain, plus chain."""
    table = table.copy()
    for name, gwp in (("gwp100", config.GWP100_CH4), ("gwp20", config.GWP20_CH4)):
        upstream = gwp * table["up_ch4"] + table["up_co2"]
        chain = gwp * table["chain_ch4"] + table["chain_co2"]
        table[f"upstream_{name}"] = upstream * (1 + table["chain_fuel"])
        table[f"chain_{name}"] = chain
        table[f"di_{name}"] = table[f"upstream_{name}"] + chain
    return table


def summarise(draws: pd.DataFrame, headline: pd.DataFrame) -> pd.DataFrame:
    """Per supplier-mode: headline DI plus 5th, 50th and 95th percentiles of the draws."""
    rows = []
    for (iso3, mode), group in draws.groupby(["iso3", "mode"]):
        row = {"iso3": iso3, "mode": mode}
        for name in ("gwp100", "gwp20"):
            values = group[f"di_{name}"].dropna()
            row[f"di_{name}_p05"], row[f"di_{name}_p50"], row[f"di_{name}_p95"] = (
                np.percentile(values, [5, 50, 95]) if len(values) else (np.nan,) * 3
            )
        rows.append(row)
    out = pd.DataFrame(rows).merge(headline, on=["iso3", "mode"], how="left")
    return out.sort_values("di_gwp100_headline").reset_index(drop=True)


def headline(
    suppliers: pd.DataFrame, upstream_headline: pd.DataFrame, params: pd.DataFrame | None
) -> pd.DataFrame:
    """Headline DI: headline upstream intensity, central parameters, mid-route length.

    `upstream_headline` has iso3, ch4_g_per_mj and co2_g_per_mj. With params=None the
    chain is set to zero (upstream-only intensity).
    """
    central = central_parameters(params) if params is not None else None
    routes = load_routes() if params is not None else None
    rng = np.random.default_rng(0)
    up = upstream_headline.set_index("iso3")
    rows = []
    for iso3, mode in suppliers[["iso3", "mode"]].drop_duplicates().itertuples(index=False):
        if iso3 not in up.index:
            continue
        zero = {"fuel": pd.Series([0.0]), "co2": pd.Series([0.0]), "ch4": pd.Series([0.0])}
        chain = (
            chain_for_supplier(central, iso3, mode, routes, rng) if central is not None else zero
        )
        rows.append(
            {
                "iso3": iso3,
                "mode": mode,
                "up_ch4": up.at[iso3, "ch4_g_per_mj"],
                "up_co2": up.at[iso3, "co2_g_per_mj"],
                "chain_fuel": chain["fuel"].iloc[0],
                "chain_co2": chain["co2"].iloc[0],
                "chain_ch4": chain["ch4"].iloc[0],
            }
        )
    table = add_delivered(pd.DataFrame(rows))
    renamed = {
        f"{part}_{name}": f"{part}_{name}_headline"
        for part in ("upstream", "chain", "di")
        for name in ("gwp100", "gwp20")
    }
    components = ["up_ch4", "up_co2", "chain_fuel", "chain_co2", "chain_ch4"]
    return table[["iso3", "mode", *components, *renamed]].rename(columns=renamed)


def lca_benchmark_check(params: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """Compare model components with published LCA results (data/reference/lca_benchmarks.csv).

    - Liquefaction plant CO2 against JEC Table 40 (same inputs, so a consistency check).
    - US LNG to Rotterdam against NETL's stage shares, as ratios to combustion CO2 (unit-free,
      so independent of power-plant efficiency). NETL counts the feed pipeline upstream.
    """
    bench = pd.read_csv(config.REPO_ROOT / "data/reference/lca_benchmarks.csv")
    ref = bench.set_index("benchmark_id")["value"]
    p = params["central"]
    combustion = p["ng_co2_ef"] / 1000 * (1 - p["ncv_below_gcv"] / 100)
    plant = (
        (p["liq_electricity"] / p["ccgt_efficiency"] + p["liq_flared_ng"]) * p["ng_co2_ef"] / 1000
    )
    us = summary.set_index(["iso3", "mode"]).loc[("USA", "lng")]
    feed = pipeline_leg(central_parameters(params), p["us_feedgas_pipeline"])
    feed_gwp100 = (feed["co2"] + config.GWP100_CH4 * feed["ch4"]).item() * (
        1 - p["ncv_below_gcv"] / 100
    )
    rows = [
        ("Liquefaction plant CO2 (g CO2/MJ LNG)", plant, ref["jec_liquefaction_co2"]),
        (
            "US LNG: liquefaction, shipping, regasification / combustion",
            (us["chain_gwp100_headline"] - feed_gwp100) / combustion,
            ref["netl_lng_chain_share"] / ref["netl_stack_share"],
        ),
        (
            "US LNG: upstream and chain / combustion",
            us["di_gwp100_headline"] / combustion,
            (ref["netl_upstream_share"] + ref["netl_lng_chain_share"]) / ref["netl_stack_share"],
        ),
    ]
    table = pd.DataFrame(rows, columns=["check", "model", "published"])
    table["model_over_published"] = table["model"] / table["published"]
    return table
