"""Probability calibration and reliability metrics.

Calibrated probabilities matter for decision-support UX: a model that says
"30% chance this is ESI-2" should be right 30% of the time among similar
forecasts. Uncalibrated outputs make clinician trust fragile.
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression


def calibrate_isotonic(proba_uncal: np.ndarray, y_true: np.ndarray) -> list[IsotonicRegression]:
    """Fit one-vs-rest isotonic calibrators on validation probabilities.

    Returns a list of fitted ``IsotonicRegression`` — one per class column of
    ``proba_uncal``. Apply with ``apply_isotonic`` to produce calibrated probas.
    """
    n_classes = proba_uncal.shape[1]
    classes = sorted(np.unique(y_true).tolist())
    assert len(classes) == n_classes, "class count mismatch between proba and y_true"
    calibrators = []
    for k, c in enumerate(classes):
        iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1 - 1e-6)
        iso.fit(proba_uncal[:, k], (y_true == c).astype(int))
        calibrators.append(iso)
    return calibrators


def apply_isotonic(proba_uncal: np.ndarray, calibrators) -> np.ndarray:
    cols = [iso.transform(proba_uncal[:, k]) for k, iso in enumerate(calibrators)]
    cal = np.column_stack(cols)
    cal = cal / cal.sum(axis=1, keepdims=True).clip(min=1e-12)
    return cal


def _resolve_classes(y_true: np.ndarray, classes) -> list:
    if classes is None:
        return sorted(np.unique(y_true).tolist())
    return list(classes)


def reliability_curve_data(y_true, y_proba, n_bins: int = 10, classes=None):
    """Top-label reliability curve. Returns (bin_centers, fraction_correct, mean_confidence).

    ``classes`` must give the label order used to build ``y_proba`` columns
    (typically from training). If omitted, the canonical order is inferred
    from ``y_true`` — only safe when y_true contains every class.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(y_proba)
    pred_idx = np.argmax(proba, axis=1)
    conf = np.max(proba, axis=1)

    cls = _resolve_classes(y_true, classes)
    label_to_idx = {c: i for i, c in enumerate(cls)}
    true_idx = np.array([label_to_idx.get(int(y), -1) for y in y_true])
    correct = (true_idx == pred_idx).astype(int)

    bins = np.linspace(0, 1, n_bins + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])
    frac = np.full(n_bins, np.nan)
    mean_conf = np.full(n_bins, np.nan)
    for i in range(n_bins):
        m = (conf >= bins[i]) & (conf < bins[i + 1] if i < n_bins - 1 else conf <= bins[i + 1])
        if m.sum() == 0:
            continue
        frac[i] = correct[m].mean()
        mean_conf[i] = conf[m].mean()
    return centers, frac, mean_conf


def expected_calibration_error(y_true, y_proba, n_bins: int = 15, classes=None) -> float:
    """Weighted average gap between confidence and accuracy across bins.

    ``classes`` should be the canonical label order of ``y_proba`` columns.
    Robust when y_true is a subset (subgroup audits).
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(y_proba)
    pred_idx = np.argmax(proba, axis=1)
    conf = np.max(proba, axis=1)

    cls = _resolve_classes(y_true, classes)
    label_to_idx = {c: i for i, c in enumerate(cls)}
    true_idx = np.array([label_to_idx.get(int(y), -1) for y in y_true])
    correct = (true_idx == pred_idx).astype(int)

    bins = np.linspace(0, 1, n_bins + 1)
    n = len(y_true)
    ece = 0.0
    for i in range(n_bins):
        m = (conf >= bins[i]) & (conf < bins[i + 1] if i < n_bins - 1 else conf <= bins[i + 1])
        if m.sum() == 0:
            continue
        gap = abs(correct[m].mean() - conf[m].mean())
        ece += (m.sum() / n) * gap
    return float(ece)