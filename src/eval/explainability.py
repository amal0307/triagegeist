"""SHAP wrappers for the LightGBM model.

Used both for the writeup's global feature-importance figures and for the
Streamlit demo's per-patient explanation panel.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap


def shap_global(booster, X: pd.DataFrame, max_samples: int = 5000):
    """Mean |SHAP| per feature, multiclass-aware."""
    sample = X if len(X) <= max_samples else X.sample(max_samples, random_state=0)
    explainer = shap.TreeExplainer(booster)
    sv = explainer.shap_values(sample)
    if isinstance(sv, list):
        # multiclass: list of (n, n_features) arrays — average across classes
        mean_abs = np.mean([np.abs(s).mean(axis=0) for s in sv], axis=0)
    else:
        mean_abs = np.abs(sv).mean(axis=0)
        if mean_abs.ndim > 1:
            mean_abs = mean_abs.mean(axis=-1)
    out = pd.DataFrame({"feature": sample.columns, "mean_abs_shap": mean_abs})
    return out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True), explainer


def shap_local(explainer, x_row: pd.DataFrame, top_k: int = 8, class_idx: int | None = None):
    """SHAP contribution for a single patient row. For the demo UI."""
    sv = explainer.shap_values(x_row)
    if isinstance(sv, list):
        if class_idx is None:
            class_idx = 0
        contrib = sv[class_idx][0]
    else:
        contrib = sv[0]
        if contrib.ndim > 1 and class_idx is not None:
            contrib = contrib[:, class_idx]
    df = pd.DataFrame({"feature": x_row.columns, "contribution": contrib})
    df["abs_contribution"] = df["contribution"].abs()
    return df.sort_values("abs_contribution", ascending=False).head(top_k).drop(columns="abs_contribution").reset_index(drop=True)