"""Project-wide configuration: paths, schema, constants, seeds.

Single source of truth for anything used in more than one module.
"""
from __future__ import annotations

from pathlib import Path

# --- Paths --------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
RUNS_DIR = ROOT / "runs"
FIGURES_DIR = ROOT / "writeup" / "figures"

for _d in (RAW_DIR, INTERIM_DIR, PROCESSED_DIR, RUNS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Reproducibility ----------------------------------------------------------

SEED = 17
TEST_SIZE = 0.20
N_SPLITS = 5

# --- Target -------------------------------------------------------------------

TARGET = "IMMEDR"
ACUITY_LABELS = {
    1: "Immediate",
    2: "Emergent",
    3: "Urgent",
    4: "Semi-urgent",
    5: "Nonurgent",
}
N_CLASSES = 5
ACUITY_LEVELS = sorted(ACUITY_LABELS.keys())

# --- NHAMCS schema ------------------------------------------------------------

# NHAMCS encodes missing values with negative sentinels.
NHAMCS_MISSING_SENTINELS = {-9, -8, -7}

# Variables we keep. Anything pulled into modeling must be listed here.
VITALS = ["TEMPF", "PULSE", "RESPR", "BPSYS", "BPDIAS", "POPCT", "PAIN"]
DEMOGRAPHICS = ["AGE", "AGER", "SEX", "RACERETH", "PAYTYPER"]
ARRIVAL = ["ARREMS"]
RFV_COLS = ["RFV1", "RFV2", "RFV3", "RFV4", "RFV5"]
TEMPORAL = ["VMONTH", "VDAYR", "ARRTIME"]
ID_COLS = ["YEAR"]

FEATURE_COLS = DEMOGRAPHICS + ARRIVAL + VITALS + RFV_COLS + TEMPORAL + ID_COLS

# --- Subgroup definitions for the fairness audit ------------------------------
#
# Each subgroup is a function that maps a row to a label (or None to exclude).
# Defined in code (not config) so the logic is auditable: see eval/fairness.py.

SUBGROUP_VARS = {
    "sex": "SEX",
    "age_band": "AGER",
    "race_ethnicity": "RACERETH",
    "payer": "PAYTYPER",
}

# --- Vital sign sanity bounds (clip outliers to NaN, not to bounds) -----------
#
# Anything outside these ranges is almost certainly an entry error, not a real
# physiologic value. We treat them as missing rather than clipping, so the
# imputer can handle them transparently.

VITAL_BOUNDS = {
    "TEMPF":  (90.0, 110.0),    # Fahrenheit
    "PULSE":  (20, 250),         # beats per minute
    "RESPR":  (4, 80),           # breaths per minute
    "BPSYS":  (40, 260),         # mmHg
    "BPDIAS": (20, 200),         # mmHg
    "POPCT":  (40, 100),         # SpO2 percent
    "PAIN":   (0, 10),
}

# --- Modeling defaults --------------------------------------------------------

LGBM_DEFAULTS = dict(
    objective="multiclass",
    num_class=N_CLASSES,
    learning_rate=0.05,
    num_leaves=63,
    max_depth=-1,
    min_data_in_leaf=50,
    feature_fraction=0.9,
    bagging_fraction=0.9,
    bagging_freq=5,
    lambda_l2=1.0,
    verbose=-1,
    seed=SEED,
)