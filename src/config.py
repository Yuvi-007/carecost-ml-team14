"""Paths, column names and the settings every script and notebook shares."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
MODELS = ROOT / "models"

SEED = 42
N_SPLITS = 5
N_JOBS = 8

REG_TARGET = "annual_claim_k"
CLF_TARGET = "hospitalised"
ID = "id"

# A BMI under 12 is not plausible for a living adult, so it is treated as missing.
MIN_PLAUSIBLE_BMI = 12
