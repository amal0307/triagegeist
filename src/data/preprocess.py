"""Cleaning: missingness sentinels, vital-sign bounds, target filtering, splits."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.utils import setup_logging

log = setup_logging()


def clean_nhamcs(df: pd.DataFrame) -> pd.DataFrame:
    """Apply NHAMCS missing-value sentinels + physiologic bounds; drop unusable rows."""
    df = df.copy()

    # Replace NHAMCS negative sentinels with NaN across all numeric columns.
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].mask(df[num_cols].isin(config.NHAMCS_MISSING_SENTINELS))

    # Some NHAMCS years store TEMPF as tenths of a degree (986 = 98.6°F).
    # Detect by magnitude and rescale to actual Fahrenheit.
    if "TEMPF" in df.columns:
        tempf_valid = df["TEMPF"].dropna()
        if len(tempf_valid) > 0 and tempf_valid.max() > 200:
            df["TEMPF"] = df["TEMPF"] / 10.0
            log.info("Rescaled TEMPF from tenths to degrees F")

    # Clip biologically implausible vitals to NaN (not to bounds).
    for col, (lo, hi) in config.VITAL_BOUNDS.items():
        if col not in df.columns:
            continue
        mask = (df[col] < lo) | (df[col] > hi)
        n_bad = int(mask.sum())
        if n_bad:
            log.info("Out-of-bounds %s: %d -> NaN", col, n_bad)
        df.loc[mask, col] = np.nan

    # Drop rows with missing target. We *keep* rows with missing features —
    # missingness in vitals carries information at triage and we let the model
    # learn it (LightGBM handles NaN natively; the linear baselines impute).
    before = len(df)
    df = df.dropna(subset=[config.TARGET])
    df = df[df[config.TARGET].isin(config.ACUITY_LEVELS)]
    log.info("Filtered to valid target: %d -> %d rows", before, len(df))

    df[config.TARGET] = df[config.TARGET].astype(int)
    return df.reset_index(drop=True)


def train_test_split_stratified(
    df: pd.DataFrame,
    target: str = config.TARGET,
    test_size: float = config.TEST_SIZE,
    seed: int = config.SEED,
):
    """Visit-level stratified split on target acuity."""
    train, test = train_test_split(
        df,
        test_size=test_size,
        stratify=df[target],
        random_state=seed,
    )
    log.info("Split: train=%d  test=%d", len(train), len(test))
    return train.reset_index(drop=True), test.reset_index(drop=True)