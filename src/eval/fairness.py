"""Fairness audit — the clinical centerpiece of this submission."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from src import config
from src.eval.metrics import (
    classification_summary,
    severe_undertriage_rate,
    undertriage_rate,
)


@dataclass
class SubgroupResult:
    subgroup_var: str
    subgroup_value: object
    n: int
    metrics: dict


def _label_value(var, raw):
    if pd.isna(raw):
        return "Unknown"
    raw = int(raw) if isinstance(raw, (int, float, np.integer, np.floating)) else raw
    mappings = {
        "SEX": {1: "Female", 2: "Male"},
        "RACERETH": {1: "Non-Hispanic White", 2: "Non-Hispanic Black", 3: "Hispanic", 4: "Non-Hispanic Other"},
        "PAYTYPER": {1: "Private", 2: "Medicare", 3: "Medicaid/CHIP/state", 4: "Workers comp", 5: "Self-pay", 6: "No charge / charity", 7: "Other"},
        "AGER": {1: "Under 15", 2: "15-24", 3: "25-44", 4: "45-64", 5: "65-74", 6: "75+"},
    }
    return mappings.get(var, {}).get(raw, str(raw))


def subgroup_audit(df_test, y_true, y_pred, y_proba=None, subgroup_vars=None, classes=None):
    subgroup_vars = subgroup_vars or config.SUBGROUP_VARS
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    results = []
    for sg_name, sg_col in subgroup_vars.items():
        if sg_col not in df_test.columns:
            continue
        values = df_test[sg_col].fillna(-1)
        for raw_v in sorted(values.dropna().unique()):
            mask = (df_test[sg_col] == raw_v).to_numpy()
            if mask.sum() < 50:
                continue
            label = _label_value(sg_col, raw_v)
            m = classification_summary(y_true[mask], y_pred[mask])
            m["severe_undertriage_rate"] = severe_undertriage_rate(y_true[mask], y_pred[mask])
            if y_proba is not None:
                from src.eval.calibration import expected_calibration_error
                m["ece"] = expected_calibration_error(y_true[mask], y_proba[mask], classes=classes)
            results.append(SubgroupResult(subgroup_var=sg_name, subgroup_value=label, n=int(mask.sum()), metrics=m))
    return results


def audit_to_dataframe(results):
    rows = []
    for r in results:
        rows.append({
            "subgroup_var": r.subgroup_var,
            "subgroup_value": r.subgroup_value,
            "n": r.n,
            "accuracy": r.metrics["accuracy"],
            "qwk": r.metrics["qwk"],
            "undertriage_rate": r.metrics["undertriage_rate"],
            "overtriage_rate": r.metrics["overtriage_rate"],
            "severe_undertriage_rate": r.metrics.get("severe_undertriage_rate", float("nan")),
            "macro_f1": r.metrics["macro_f1"],
            "ece": r.metrics.get("ece", float("nan")),
        })
    return pd.DataFrame(rows)


def summarize_disparities(audit_df, metric="undertriage_rate"):
    rows = []
    for var, grp in audit_df.groupby("subgroup_var"):
        worst = grp.loc[grp[metric].idxmax()]
        best = grp.loc[grp[metric].idxmin()]
        rows.append({
            "subgroup_var": var,
            "metric": metric,
            "worst_value": worst["subgroup_value"],
            "worst_score": worst[metric],
            "best_value": best["subgroup_value"],
            "best_score": best[metric],
            "disparity": float(worst[metric] - best[metric]),
        })
    return pd.DataFrame(rows).sort_values("disparity", ascending=False).reset_index(drop=True)


def bootstrap_disparity_ci(df_test, y_true, y_pred, subgroup_col, metric_fn=undertriage_rate, n_boot=1000, seed=config.SEED):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    levels = sorted(df_test[subgroup_col].dropna().unique())
    rows = []
    for lv in levels:
        mask = (df_test[subgroup_col] == lv).to_numpy()
        if mask.sum() < 50:
            continue
        boots = []
        idx_pool = np.where(mask)[0]
        for _ in range(n_boot):
            idx = rng.choice(idx_pool, size=len(idx_pool), replace=True)
            boots.append(metric_fn(y_true[idx], y_pred[idx]))
        boots = np.array(boots)
        rows.append({
            "subgroup_value": _label_value(subgroup_col, lv),
            "point": float(metric_fn(y_true[mask], y_pred[mask])),
            "lo": float(np.quantile(boots, 0.025)),
            "hi": float(np.quantile(boots, 0.975)),
            "n": int(mask.sum()),
        })
    return pd.DataFrame(rows)
