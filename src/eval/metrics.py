"""Classification + ordinal metrics.

The two clinically-meaningful metrics are:

* ``undertriage_rate``: P(predicted less urgent than true). This is the rate
  at which the model would *delay* care relative to the human reference.
* ``overtriage_rate``: P(predicted more urgent than true). Resource cost,
  not safety cost — but still operationally meaningful.

Quadratic-weighted kappa rewards ordinal closeness: misclassifying a 1 as a
2 hurts much less than misclassifying a 1 as a 5.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    classification_report,
)


def undertriage_rate(y_true, y_pred) -> float:
    """Fraction of cases where the model assigned a *less urgent* level than the human.

    In NHAMCS/ESI conventions, *lower number = more urgent*, so undertriage
    means ``y_pred > y_true``.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_pred > y_true))


def overtriage_rate(y_true, y_pred) -> float:
    """Fraction of cases assigned a *more urgent* level than the human (``y_pred < y_true``)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_pred < y_true))


def quadratic_weighted_kappa(y_true, y_pred) -> float:
    return float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))


def confusion_matrix_df(y_true, y_pred, labels=None) -> pd.DataFrame:
    if labels is None:
        labels = sorted(set(list(y_true)) | set(list(y_pred)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(cm, index=[f"true_{l}" for l in labels], columns=[f"pred_{l}" for l in labels])


def severe_undertriage_rate(y_true, y_pred, threshold: int = 2) -> float:
    """Severe undertriage: a truly emergent patient (true <= threshold) is sent to a
    non-urgent track (pred >= 4). Operationally the most dangerous error class."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mask = y_true <= threshold
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(y_pred[mask] >= 4))


def classification_summary(y_true, y_pred, labels=None) -> dict:
    """One-shot summary suitable for serializing into run artifacts."""
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "qwk": quadratic_weighted_kappa(y_true, y_pred),
        "undertriage_rate": undertriage_rate(y_true, y_pred),
        "overtriage_rate": overtriage_rate(y_true, y_pred),
        "severe_undertriage_rate": severe_undertriage_rate(y_true, y_pred),
        "per_class": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
    }