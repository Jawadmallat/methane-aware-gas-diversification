"""Import-portfolio intensity I_b = sum_c s_bc * DI_c (energy-weighted) and its footprint."""

import numpy as np
import pandas as pd

GWPS = ("gwp100", "gwp20")


def weighted_intensity(shares: pd.DataFrame, values: pd.DataFrame, column: str) -> tuple:
    """Return the energy-weighted intensity over covered suppliers and the covered share.

    `shares` has iso3, mode and pj; `values` has iso3, mode and the intensity column.
    """
    merged = shares.merge(values[["iso3", "mode", column]], on=["iso3", "mode"], how="left")
    covered = merged[column].notna()
    if not covered.any():
        return np.nan, 0.0
    weights = merged.loc[covered, "pj"]
    intensity = (weights * merged.loc[covered, column]).sum() / weights.sum()
    return intensity, weights.sum() / merged["pj"].sum()


def intensity_draws(shares: pd.DataFrame, draws: pd.DataFrame, column: str) -> np.ndarray:
    """Return the portfolio intensity for every Monte Carlo draw (covered suppliers only)."""
    merged = draws[["draw", "iso3", "mode", column]].merge(
        shares[["iso3", "mode", "pj"]], on=["iso3", "mode"]
    )
    merged = merged.dropna(subset=[column])
    merged["weighted"] = merged["pj"] * merged[column]
    sums = merged.groupby("draw")[["weighted", "pj"]].sum()
    return (sums["weighted"] / sums["pj"]).to_numpy()


def summarise(
    label: str, basis: str, shares: pd.DataFrame, draws: pd.DataFrame, headline: pd.DataFrame
) -> dict:
    """Headline and 5-95% range of portfolio intensity and footprint for one portfolio.

    Intensities are g CO2e/MJ (GCV); the footprint is Mt CO2e per year, applying the
    portfolio intensity to the whole imported energy.
    """
    total_pj = shares["pj"].sum()
    row = {
        "portfolio": label,
        "basis": basis,
        "volume_bcm": shares["bcm"].sum(),
        "energy_pj": total_pj,
    }
    for gwp in GWPS:
        value, coverage = weighted_intensity(shares, headline, f"di_{gwp}_headline")
        p05, p50, p95 = np.percentile(intensity_draws(shares, draws, f"di_{gwp}"), [5, 50, 95])
        row.update(
            {
                f"intensity_{gwp}": value,
                f"intensity_{gwp}_p05": p05,
                f"intensity_{gwp}_p50": p50,
                f"intensity_{gwp}_p95": p95,
                f"footprint_{gwp}_mt": value * total_pj / 1000,
                f"footprint_{gwp}_mt_p05": p05 * total_pj / 1000,
                f"footprint_{gwp}_mt_p95": p95 * total_pj / 1000,
            }
        )
    row["coverage"] = coverage
    return row
