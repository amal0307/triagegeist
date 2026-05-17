import numpy as np
import pandas as pd
import pytest

from src import config
from src.data.preprocess import clean_nhamcs


def _toy():
    return pd.DataFrame({
        config.TARGET: [1, 2, 3, -9, 5, 4, 7],   # one missing sentinel, one out-of-range
        "AGE": [55, 30, -9, 70, 25, 80, 45],
        "SEX": [1, 2, 1, -8, 2, 1, 2],
        "TEMPF": [98.6, 200.0, 99.0, 97.5, 98.0, 98.2, 99.1],  # 200F is impossible
        "PULSE": [80, 90, 78, 85, 300, 95, 88],                # 300 bpm impossible
        "RESPR": [16, 18, 17, 14, 20, 22, 19],
        "BPSYS": [120, 130, 110, 140, 125, 135, 115],
        "BPDIAS": [80, 85, 70, 90, 75, 88, 78],
        "POPCT": [98, 97, 99, 96, 95, 98, 97],
        "PAIN":  [0, 4, 7, 2, 11, 1, 3],                       # 11 out of range
        "RACERETH": [1, 2, 3, 4, 1, 2, 3],
        "PAYTYPER": [1, 2, 3, 5, 7, 2, 1],
        "ARREMS": [2, 1, 2, 2, 1, 2, 2],
        "AGER": [4, 3, 3, 5, 3, 6, 3],
        "RFV1": [10000, 10500, 11000, np.nan, 11500, 12000, 12500],
        "RFV2": [np.nan]*7,
        "RFV3": [np.nan]*7,
        "RFV4": [np.nan]*7,
        "RFV5": [np.nan]*7,
        "VMONTH": [3, 4, 5, 6, 7, 8, 9],
        "VDAYR": [1, 2, 3, 4, 5, 6, 7],
        "ARRTIME": [800, 1230, 1545, 1800, 2100, 1015, 1330],
        "YEAR": [2022]*7,
    })


def test_sentinels_become_nan():
    df = clean_nhamcs(_toy())
    # AGE row at index 2 had sentinel -9 → should now be NaN.
    # The row with IMMEDR=-9 is at index 3 (different row), which gets dropped
    # because target is missing — but that doesn't affect AGE's NaN at index 2.
    assert df["AGE"].isna().any()


def test_out_of_range_vitals_become_nan():
    df = clean_nhamcs(_toy())
    assert df["TEMPF"].isna().any()  # 200F was nulled
    assert df["PULSE"].isna().any()  # 300 bpm was nulled


def test_invalid_target_filtered():
    df = clean_nhamcs(_toy())
    assert df[config.TARGET].isin(config.ACUITY_LEVELS).all()
    # input had target values [1,2,3,-9,5,4,7] -> keep [1,2,3,5,4] -> 5 rows
    assert len(df) == 5


def test_pain_out_of_range_nulled():
    df = clean_nhamcs(_toy())
    assert df["PAIN"].isna().any()