"""Linear programme: the lowest (or highest) intensity import mix the EU could contract.

minimise  sum_i DI_i x_i   subject to   sum_i x_i = V,   0 <= x_i <= A_i,
          sum_{i in country c} x_i <= s_max V   for every country c.
Because HHI = sum s_c^2 <= max_c s_c, the country share cap s_max also bounds HHI.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linprog


def solve(
    supply: pd.DataFrame,
    intensity_column: str,
    demand_bcm: float,
    share_cap: float,
    maximise: bool = False,
) -> dict:
    """Solve for the min (or max) energy-weighted intensity mix; report infeasibility.

    supply has iso3, mode, available_bcm and the intensity column (g CO2e/MJ).
    """
    if not 0 < share_cap <= 1:
        raise ValueError("share_cap must be in (0, 1]")
    data = supply.dropna(subset=[intensity_column]).reset_index(drop=True)
    countries = sorted(data["iso3"].unique())
    capacity = sum(
        min(data.loc[data["iso3"].eq(c), "available_bcm"].sum(), share_cap * demand_bcm)
        for c in countries
    )
    result = {"demand_bcm": demand_bcm, "max_supply_bcm": capacity, "share_cap": share_cap}
    if capacity < demand_bcm - 1e-9:
        return {**result, "feasible": False, "shortfall_bcm": demand_bcm - capacity}
    cost = data[intensity_column].to_numpy() * (-1 if maximise else 1)
    country_rows = np.array([data["iso3"].eq(c).to_numpy(dtype=float) for c in countries])
    solution = linprog(
        cost,
        A_ub=country_rows,
        b_ub=np.full(len(countries), share_cap * demand_bcm),
        A_eq=np.ones((1, len(data))),
        b_eq=[demand_bcm],
        bounds=list(zip(np.zeros(len(data)), data["available_bcm"], strict=True)),
        method="highs",
    )
    if not solution.success:
        return {**result, "feasible": False, "shortfall_bcm": np.nan}
    volumes = solution.x
    country_share = pd.Series(volumes, index=data["iso3"]).groupby(level=0).sum() / demand_bcm
    intensity = float(data[intensity_column].to_numpy() @ volumes / demand_bcm)
    mix = data[["iso3", "mode"]].assign(bcm=volumes, share=volumes / demand_bcm)
    return {
        **result,
        "feasible": True,
        "shortfall_bcm": 0.0,
        "intensity": intensity,
        "hhi": float((country_share**2).sum()),
        "mix": mix[mix["bcm"].gt(1e-6)],
    }
