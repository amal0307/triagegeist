"""Reason-for-visit (RFV) handling.

NHAMCS's RFV1..RFV5 are coded patient-reported reasons-for-visit. They are
the closest analog to free-text triage notes in the public NHAMCS files.
This module exposes helpers used by features.py and the writeup.
"""
from __future__ import annotations

from collections import Counter

import pandas as pd

from src import config


def rfv_top_codes(df: pd.DataFrame, k: int = 30) -> list[str]:
    """Top-K most frequent RFV codes across RFV1..RFV5 (for ablations and EDA)."""
    counter: Counter = Counter()
    for col in config.RFV_COLS:
        if col not in df.columns:
            continue
        counter.update(df[col].dropna().astype(int).astype(str).tolist())
    return [code for code, _ in counter.most_common(k)]