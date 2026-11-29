"""Paths and physical constants shared by all modules."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_MANUAL = REPO_ROOT / "data" / "manual"
DATA_PROCESSED = REPO_ROOT / "data" / "processed"
# Tables derived from raw files that are not redistributed (IEA, Energy Institute).
DATA_DERIVED = REPO_ROOT / "data" / "derived"
OUTPUTS = REPO_ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"

# IPCC AR6 WG1 Table 7.15, fossil methane (includes oxidation to CO2).
GWP100_CH4 = 29.8
GWP20_CH4 = 82.5

# Unit conversions.
BCF_TO_BCM = 0.0283168
KG_PER_KT = 1e6

# Methane density at 15 degC and 101.325 kPa (ideal gas): M / (R T / p).
CH4_MOLAR_MASS_KG = 0.016043
GAS_CONSTANT = 8.314462
REF_TEMP_K = 288.15
REF_PRESSURE_PA = 101325.0
CH4_DENSITY_KG_M3 = CH4_MOLAR_MASS_KG * REF_PRESSURE_PA / (GAS_CONSTANT * REF_TEMP_K)

# Default methane mole fraction of marketed gas (sensitivity range in uncertainty.py).
CH4_FRACTION_DEFAULT = 0.90

BASE_YEAR = 2024
PROJECTION_YEARS = (2030, 2035)
RANDOM_SEED = 20261206
