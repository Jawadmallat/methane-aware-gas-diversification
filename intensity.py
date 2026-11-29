"""Upstream methane intensity (MI), loss rate (LR) and CO2e intensity (CI) by supplier.

Every emission source is turned into gas-attributed upstream emissions, then divided by
marketed dry gas production (EIA) of the same year. Combined oil-and-gas sources are
allocated to gas by its share of hydrocarbon production energy.
"""

import pandas as pd
from scipy import stats

import config
import data_processing as dp

GWP = {"gwp100": config.GWP100_CH4, "gwp20": config.GWP20_CH4}
MIN_GAS_BCM = 1.0  # below this, intensity is dominated by noise in a tiny denominator


def production(year: int) -> pd.DataFrame:
    """Return gas production (bcm, PJ) and the gas energy share by country for one year."""
    table = dp.eia_international()
    rows = table[table["year"].eq(year)].set_index("iso3")
    out = rows[["gas_production_bcm", "gas_production_pj"]].copy()
    share_year = year if rows["oil_production_pj"].notna().sum() > 40 else year - 1
    out["gas_energy_share"] = dp.gas_energy_share(share_year)
    return out[out["gas_production_bcm"].ge(MIN_GAS_BCM)]


def loss_rate(mi_t_per_bcm: pd.Series, ch4_fraction: float = config.CH4_FRACTION_DEFAULT):
    """Convert intensity (t CH4 per bcm of marketed gas) to a methane loss rate in percent."""
    if not 0 < ch4_fraction <= 1:
        raise ValueError("ch4_fraction must be in (0, 1]")
    methane_t_per_bcm = 1e9 * config.CH4_DENSITY_KG_M3 * ch4_fraction / 1000
    return 100 * mi_t_per_bcm / methane_t_per_bcm


def gas_attributed(
    emissions: pd.DataFrame, prod: pd.DataFrame, combined: bool, source: str
) -> pd.DataFrame:
    """Attribute emissions to gas (energy share if combined) and compute MI per country.

    `emissions` has columns iso3 and ch4_kt (and optionally co2_kt).
    """
    table = emissions.set_index("iso3").join(prod, how="inner")
    share = table["gas_energy_share"] if combined else 1.0
    out = pd.DataFrame(index=table.index)
    out["source"] = source
    out["ch4_gas_kt"] = table["ch4_kt"] * share
    out["gas_bcm"] = table["gas_production_bcm"]
    out["gas_pj"] = table["gas_production_pj"]
    out["mi_t_per_bcm"] = 1000 * out["ch4_gas_kt"] / out["gas_bcm"]
    out["loss_rate_pct"] = loss_rate(out["mi_t_per_bcm"])
    return out.reset_index()


def upstream_co2_intensity(year: int) -> pd.Series:
    """Return gas-attributed upstream CO2 per MJ of gas (g/MJ) from Climate TRACE production."""
    trace = dp.climate_trace_production()
    rows = trace[trace["year"].eq(year)].set_index("iso3")
    prod = production(year)
    co2_gas_kt = rows["co2_kt"] * prod["gas_energy_share"]
    return (co2_gas_kt * 1e9 / (prod["gas_production_pj"] * 1e9)).dropna()


def add_co2e(table: pd.DataFrame, co2_g_per_mj: pd.Series) -> pd.DataFrame:
    """Add CO2e intensity (g CO2e per MJ of gas, gross calorific value) under both GWPs.

    The CO2 term (one source, Climate TRACE) is the same for every methane member.
    """
    table = table.copy()
    table["ch4_g_per_mj"] = table["ch4_gas_kt"] * 1e9 / (table["gas_pj"] * 1e9)
    table["co2_g_per_mj"] = table["iso3"].map(co2_g_per_mj)
    for name, gwp in GWP.items():
        table[f"ci_{name}"] = gwp * table["ch4_g_per_mj"] + table["co2_g_per_mj"]
    return table


def source_members(year: int, iea: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return intensities for every emission source (ensemble members), long format.

    Members: EDGAR (year), Climate TRACE (year), TROPOMI satellite and UNFCCC reported
    (2019, Shen et al. 2023; satellite kept only where averaging kernel >= 1) and, when
    supplied, IEA gas-attributed upstream emissions (its own year) with two sensitivity
    variants (see allocation_variants).
    """
    prod = production(year)
    edgar = dp.edgar_oil_gas_ch4()
    trace = dp.climate_trace_production()
    shen = dp.shen2023().dropna(subset=["iso3"])
    prod_2019 = production(2019)
    members = [
        gas_attributed(edgar[edgar["year"].eq(year)], prod, True, "edgar"),
        gas_attributed(trace[trace["year"].eq(year)], prod, True, "climate_trace"),
        gas_attributed(
            shen[shen["averaging_kernel"].ge(1)].rename(columns={"oilgas_satellite_kt": "ch4_kt"}),
            prod_2019,
            True,
            "satellite_2019",
        ),
        gas_attributed(
            shen.rename(columns={"oilgas_reported_kt": "ch4_kt"}),
            prod_2019,
            True,
            "reported_2019",
        ),
    ]
    if iea is not None:
        iea_year = int(iea["year"].iloc[0])
        members.append(gas_attributed(iea, production(iea_year), False, "iea"))
        members += allocation_variants(iea, edgar[edgar["year"].eq(year)], prod, iea_year)
    table = pd.concat(members, ignore_index=True)
    table = add_co2e(table, upstream_co2_intensity(year))
    names = dp.countries().set_index("iso3")["name"]
    table.insert(1, "name", table["iso3"].map(names))
    return table


def allocation_variants(iea, edgar, prod, iea_year) -> list[pd.DataFrame]:
    """Sensitivity members (not in the ensemble) that test allocation and boundary choices.

    iea_energy_share: all IEA upstream oil and gas methane allocated by energy share, the
    rule used for EDGAR and Climate TRACE. edgar_upstream: EDGAR scaled by IEA's upstream
    share of each country's oil and gas methane, to narrow EDGAR's wider boundary.
    """
    total = iea.set_index("iso3")
    combined = total["upstream_total_kt"].rename("ch4_kt").reset_index()
    downstream = total.filter(like="downstream_kt").sum(axis=1)
    upstream_share = total["upstream_total_kt"] / (total["upstream_total_kt"] + downstream)
    narrowed = edgar.set_index("iso3")["ch4_kt"] * upstream_share
    narrowed = narrowed.dropna().rename("ch4_kt").reset_index()
    return [
        gas_attributed(combined, production(iea_year), True, "iea_energy_share"),
        gas_attributed(narrowed, prod, True, "edgar_upstream"),
    ]


ENSEMBLE = ("iea", "edgar", "climate_trace", "satellite_2019")


def summary(members: pd.DataFrame, headline: str = "iea") -> pd.DataFrame:
    """Summarise members per supplier: headline value, ensemble min, median and max.

    The headline is IEA when available, otherwise the ensemble median.
    """
    ensemble = members[members["source"].isin(ENSEMBLE)]
    wide = ensemble.pivot_table(index="iso3", columns="source", values="mi_t_per_bcm")
    out = pd.DataFrame(index=wide.index)
    out["n_members"] = wide.notna().sum(axis=1)
    out["mi_min"] = wide.min(axis=1)
    out["mi_median"] = wide.median(axis=1)
    out["mi_max"] = wide.max(axis=1)
    has_headline = headline in wide.columns
    out["headline_source"] = headline if has_headline else "median"
    out["mi_headline"] = wide[headline] if has_headline else out["mi_median"]
    out["mi_headline"] = out["mi_headline"].fillna(out["mi_median"])
    for column in ("mi_headline", "mi_min", "mi_max"):
        out[column.replace("mi_", "lr_") + "_pct"] = loss_rate(out[column])
    names = dp.countries().set_index("iso3")["name"]
    out.insert(0, "name", names.reindex(out.index))
    return out.sort_values("mi_headline").reset_index()


def headline_upstream(members: pd.DataFrame, headline: str = "iea") -> pd.DataFrame:
    """Return headline upstream CH4 and CO2 (g/MJ) per country: IEA if present, else median."""
    ensemble = members[members["source"].isin(ENSEMBLE)]
    median = ensemble.groupby("iso3")[["ch4_g_per_mj", "co2_g_per_mj"]].median()
    chosen = ensemble[ensemble["source"].eq(headline)].set_index("iso3")
    out = median.copy()
    out.loc[chosen.index, "ch4_g_per_mj"] = chosen["ch4_g_per_mj"]
    return out.reset_index()


def rank_agreement(members: pd.DataFrame, countries: list[str]) -> pd.DataFrame:
    """Kendall's tau between every pair of sources over the countries both cover."""
    wide = members[members["iso3"].isin(countries)].pivot_table(
        index="iso3", columns="source", values="mi_t_per_bcm"
    )
    rows = []
    sources = list(wide.columns)
    for i, first in enumerate(sources):
        for second in sources[i + 1 :]:
            pair = wide[[first, second]].dropna()
            if len(pair) < 4:
                continue
            tau, p_value = stats.kendalltau(pair[first], pair[second])
            rows.append(
                {"source_a": first, "source_b": second, "n": len(pair), "tau": tau, "p": p_value}
            )
    return pd.DataFrame(rows)
