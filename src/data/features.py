"""Feature engineering.

Inputs are cleaned NHAMCS rows (negative sentinels already replaced with NaN
and target filtered). Outputs are a numeric feature matrix X and labels y.

We keep two encoders:
  * ``build_feature_matrix(..., for_tree=True)`` — LightGBM-ready, leaves NaNs
    intact, treats categoricals as integer codes.
  * ``build_feature_matrix(..., for_tree=False)`` — linear-baseline-ready,
    median-imputes numerics, one-hot encodes categoricals.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from src import config


CATEGORICAL_BASE = ["SEX", "RACERETH", "PAYTYPER", "ARREMS", "AGER", "VMONTH", "VDAYR", "YEAR"]
NUMERIC_BASE = ["AGE", "TEMPF", "PULSE", "RESPR", "BPSYS", "BPDIAS", "POPCT", "PAIN"]


@dataclass
class FeatureBundle:
    """Holds fitted preprocessing artifacts so test-time uses identical transforms."""
    numeric_imputer: Optional[SimpleImputer] = None
    onehot: Optional[OneHotEncoder] = None
    rfv_vocab: Optional[list] = None
    feature_names: Optional[list] = None
    for_tree: bool = True


def _rfv_multihot(df: pd.DataFrame, vocab: Optional[list] = None) -> tuple[pd.DataFrame, list]:
    """RFV1..RFV5 are coded reason-for-visit categories. We multi-hot encode
    the union of codes seen in training, treating absence as zero."""
    rfv_long = df[config.RFV_COLS].stack().dropna().astype(int).astype(str)
    if vocab is None:
        vocab = sorted(rfv_long.unique().tolist())
    out = pd.DataFrame(0, index=df.index, columns=[f"rfv__{c}" for c in vocab], dtype=np.int8)
    for col in config.RFV_COLS:
        vals = df[col].dropna().astype(int).astype(str)
        for code in vocab:
            out.loc[vals.index[vals == code], f"rfv__{code}"] = 1
    return out, vocab


def _hour_from_arrtime(s: pd.Series) -> pd.Series:
    """ARRTIME is HHMM as int. Convert to hour-of-day (0-23)."""
    s = s.copy()
    valid = s.notna()
    hour = pd.Series(np.nan, index=s.index, dtype=float)
    hour[valid] = (s[valid].astype(int) // 100).clip(0, 23)
    return hour


def build_feature_matrix(
    df: pd.DataFrame,
    *,
    for_tree: bool = True,
    bundle: Optional[FeatureBundle] = None,
) -> tuple[pd.DataFrame, pd.Series, FeatureBundle]:
    """Return (X, y, bundle). Pass the returned bundle when transforming test data."""
    y = df[config.TARGET].astype(int)

    base = df.copy()
    if "ARRTIME" in base.columns:
        base["arr_hour"] = _hour_from_arrtime(base["ARRTIME"])
    base = base.drop(columns=[c for c in ("ARRTIME",) if c in base.columns])

    numeric = [c for c in NUMERIC_BASE if c in base.columns] + (["arr_hour"] if "arr_hour" in base.columns else [])
    categorical = [c for c in CATEGORICAL_BASE if c in base.columns]

    rfv_vocab = bundle.rfv_vocab if bundle else None
    rfv_df, rfv_vocab = _rfv_multihot(base, vocab=rfv_vocab)

    is_train = bundle is None
    out_bundle = bundle or FeatureBundle(for_tree=for_tree, rfv_vocab=rfv_vocab)

    if for_tree:
        # LightGBM handles NaN + integer-coded categoricals natively.
        cat_codes = base[categorical].apply(
            lambda s: pd.Categorical(s).codes if s.dtype != "float" else pd.Categorical(s.astype("Int64")).codes
        )
        cat_codes = cat_codes.replace(-1, np.nan)
        X = pd.concat([base[numeric].astype(float), cat_codes, rfv_df.astype(np.int8)], axis=1)
        out_bundle.feature_names = X.columns.tolist()
        return X, y, out_bundle

    # Linear path: median-impute numeric, one-hot encode categorical.
    if is_train:
        num_imp = SimpleImputer(strategy="median")
        num_arr = num_imp.fit_transform(base[numeric])
        oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=0.01)
        cat_arr = oh.fit_transform(base[categorical].astype("string").fillna("MISSING"))
        out_bundle.numeric_imputer = num_imp
        out_bundle.onehot = oh
    else:
        num_arr = out_bundle.numeric_imputer.transform(base[numeric])
        cat_arr = out_bundle.onehot.transform(base[categorical].astype("string").fillna("MISSING"))

    num_df = pd.DataFrame(num_arr, index=base.index, columns=numeric)
    cat_cols = out_bundle.onehot.get_feature_names_out(categorical)
    cat_df = pd.DataFrame(cat_arr, index=base.index, columns=cat_cols)
    X = pd.concat([num_df, cat_df, rfv_df.astype(np.int8)], axis=1)
    out_bundle.feature_names = X.columns.tolist()
    return X, y, out_bundle