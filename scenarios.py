"""Scenario definitions: supply available to the EU, import demand and intensity pathways.

Scenarios carry no probability. All volumes are bcm per year.
- S1: Russian gas phased out as legislated; Hormuz reopened (Qatar minus damaged trains).
- S2: S1 with Hormuz disruption prolonged (no LNG from Qatar or the UAE).
- S3: S2 with a tight LNG market (lower EU capture share of new LNG).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

import config
import data_processing as dp

HORMUZ_EXPORTERS = {"QAT", "ARE"}
# LNG exporters on Atlantic or Suez routes to Europe (Pacific projects excluded).
EUROPE_ROUTE_LNG = {"USA", "QAT", "ARE", "OMN", "NGA", "MOZ"}
QATAR_DAMAGED_SHARE = 12.8 / 77.1  # trains 4 and 6 (12.8 mtpa) of 77.1 mtpa operating
DEMAND_FACTOR = {2030: 0.85, 2035: 0.70}  # assumed EU import demand vs 2024
PLEDGE_FACTOR = 0.70  # upstream methane cut of 30% (Global Methane Pledge level)
MR_LOSS_RATE_CAP = 0.2  # percent; stylised near-zero threshold (OGMP / OGCI level)


@dataclass(frozen=True)
class Scenario:
    """One supply scenario."""

    name: str
    hormuz_open: bool
    capture_share: float  # share of new Atlantic- or Suez-route LNG the EU can contract (kappa)


SCENARIOS = (
    Scenario("S1 Russia out, Hormuz reopened", True, 0.5),
    Scenario("S2 Russia out, Hormuz prolonged", False, 0.5),
    Scenario("S3 S2 + tight LNG market", False, 0.3),
)


def lng_growth(year: int) -> pd.Series:
    """Capacity growth ratio of Atlantic- or Suez-route LNG exporters by a year (GEM GGIT units).

    (operating + under construction with a planned start by that year) / operating.
    """
    gem = dp.lng_export_capacity(year).set_index("iso3")
    gem = gem.loc[gem.index.isin(EUROPE_ROUTE_LNG) & gem["operating"].gt(0)]
    return (gem["operating"] + gem["construction"]) / gem["operating"]


def lng_export_base(year: int) -> pd.Series:
    """LNG export volumes (bcm): EIA US LNG exports; EIA total gas exports for the others.

    Qatar's total includes pipeline exports (Dolphin), which overstates its LNG base.
    """
    eia = dp.eia_international()
    totals = eia[eia["year"].eq(year)].set_index("iso3")["gas_exports_bcm"]
    raw = dp.read_eia_xls("NG_MOVE_EXPC_S1_A")
    years = pd.to_datetime(raw["Date"]).dt.year
    us = raw.loc[years.eq(year), "Liquefied U.S. Natural Gas Exports (MMcf)"].item()
    totals.loc["USA"] = us * dp.MMCF_TO_BCM
    return totals.reindex(sorted(EUROPE_ROUTE_LNG))


def availability(
    scenario: Scenario, year: int, eu_base: pd.DataFrame, pipeline: pd.DataFrame, band: str
) -> pd.DataFrame:
    """Maximum supply to the EU by supplier and mode for one scenario and target year.

    eu_base: 2024 EU imports by iso3 and mode. pipeline: projected pipeline availability.
    band: 'central', 'low80' or 'high80' for the pipeline projection.
    """
    base = eu_base.set_index(["iso3", "mode"])["bcm"].astype(float)
    pipe = pipeline[pipeline["year"].eq(year)].set_index(["iso3", "mode"])[band]
    available = base.copy()
    available.loc[pipe.index] = pipe
    available = available.drop(index="RUS", level="iso3", errors="ignore")
    increment = (lng_growth(year) - 1) * lng_export_base(config.BASE_YEAR + 1)
    for iso3, extra in increment.dropna().items():
        key = (iso3, "lng")
        current = available.get(key, 0.0)
        if iso3 == "QAT":
            current *= 1 - QATAR_DAMAGED_SHARE
        available.loc[key] = current + scenario.capture_share * max(extra, 0.0)
    if not scenario.hormuz_open:
        hormuz = available.index.get_level_values("iso3").isin(HORMUZ_EXPORTERS)
        available.loc[hormuz] = 0.0
    out = available.rename("available_bcm").reset_index()
    return out[out["available_bcm"].gt(0)].reset_index(drop=True)


def demand(year: int, base_bcm: float, flat: bool = False) -> float:
    """EU import demand in bcm: 2024 named imports scaled by the assumed factor."""
    return base_bcm if flat else base_bcm * DEMAND_FACTOR[year]


def mr_cap_ch4_g_per_mj(gcv_mj_per_m3: float) -> float:
    """Upstream CH4 (g/MJ) at the stylised loss-rate cap, for a given gas GCV."""
    methane_kg_per_m3 = config.CH4_DENSITY_KG_M3 * config.CH4_FRACTION_DEFAULT
    return MR_LOSS_RATE_CAP / 100 * methane_kg_per_m3 * 1000 / gcv_mj_per_m3


def apply_pathway(table: pd.DataFrame, pathway: str, year: int, gcv: float = 38.5) -> pd.DataFrame:
    """Adjust upstream methane (up_ch4, g/MJ) for an intensity pathway; chain unchanged.

    BAU: unchanged. Pledge: -30%. EU-MR-style: capped at the stylised loss-rate threshold,
    from 2035 only (importer rules start 2029-30 and thresholds are not yet set).
    """
    table = table.copy()
    if pathway == "pledge":
        table["up_ch4"] = table["up_ch4"] * PLEDGE_FACTOR
    elif pathway == "eu_mr" and year >= 2035:
        table["up_ch4"] = np.minimum(table["up_ch4"], mr_cap_ch4_g_per_mj(gcv))
    elif pathway not in ("bau", "eu_mr", "pledge"):
        raise ValueError(f"Unknown pathway {pathway}")
    return table


PATHWAYS = ("bau", "pledge", "eu_mr")
