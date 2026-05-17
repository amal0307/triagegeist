"""Mitigation experiment: does pediatric upweighting shrink the age-band severe-undertriage gap?

Trains two LightGBM models on identical features:
  1. Baseline — class-balanced weights only.
  2. Mitigated — class-balanced weights × `multiplier` for emergent (IMMEDR <= 2) pediatric (AGER == 1) cases.

Compares per-age-band severe undertriage rate, overall accuracy / QWK,
and writes a comparison table + figure.

Usage:
    py scripts/mitigation.py --multiplier 3.0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.data import stack_years, clean_nhamcs, train_test_split_stratified, build_feature_matrix  # noqa: E402
from src.models.gbm import fit_lgbm, predict_lgbm  # noqa: E402
from src.eval.metrics import classification_summary, severe_undertriage_rate  # noqa: E402
from src.eval.calibration import calibrate_isotonic, apply_isotonic  # noqa: E402
from src.utils import setup_logging, seed_everything, new_run_dir, save_json  # noqa: E402

log = setup_logging()


def pediatric_extra_weights(df_train, multiplier):
    """Per-row weight: multiplier for emergent pediatric (AGER=1, IMMEDR<=2), 1.0 elsewhere."""
    w = np.ones(len(df_train), dtype=float)
    mask = (df_train["AGER"] == 1) & (df_train[config.TARGET].isin([1, 2]))
    w[mask.to_numpy()] = multiplier
    log.info("Mitigation: upweighting %d rows (of %d) by ×%g", int(mask.sum()), len(df_train), multiplier)
    return w


def find_raw_files(years):
    files = []
    for y in years:
        cands = list(config.RAW_DIR.glob(f"ed{y}*.dta")) + list(config.RAW_DIR.glob(f"ED{y}*.dta"))
        if not cands:
            raise FileNotFoundError(f"No NHAMCS file for {y}")
        files.append(cands[0])
    return files


def severe_undertriage_by_age(df, y_true, y_pred):
    rows = []
    for raw_v in sorted(df["AGER"].dropna().unique()):
        mask = (df["AGER"] == raw_v).to_numpy()
        if mask.sum() < 50:
            continue
        rows.append({
            "age_band": {1: "Under 15", 2: "15-24", 3: "25-44", 4: "45-64", 5: "65-74", 6: "75+"}.get(int(raw_v), str(raw_v)),
            "n": int(mask.sum()),
            "severe_undertriage": severe_undertriage_rate(y_true[mask], y_pred[mask]),
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, default=[2019, 2020, 2021, 2022])
    ap.add_argument("--multiplier", type=float, default=3.0)
    args = ap.parse_args()

    seed_everything(config.SEED)
    run_dir = new_run_dir(config.RUNS_DIR, tag=f"mitigation-x{int(args.multiplier)}")
    log.info("Run dir: %s", run_dir)

    # Load + clean (same as train.py)
    files = find_raw_files(args.years)
    raw = stack_years(files)
    clean = clean_nhamcs(raw)
    train_df, test_df = train_test_split_stratified(clean)

    X_train, y_train, bundle = build_feature_matrix(train_df, for_tree=True)
    X_test, y_test, _ = build_feature_matrix(test_df, for_tree=True, bundle=bundle)

    from sklearn.model_selection import train_test_split
    train_idx, val_idx = train_test_split(
        np.arange(len(X_train)), test_size=0.15, stratify=y_train, random_state=config.SEED
    )
    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
    train_df_sub = train_df.iloc[train_idx].reset_index(drop=True)

    # --- Baseline ---
    log.info("=== Training BASELINE ===")
    booster_b, classes = fit_lgbm(X_tr, y_tr, X_val, y_val)
    _, proba_val_b = predict_lgbm(booster_b, classes, X_val)
    _, proba_test_b = predict_lgbm(booster_b, classes, X_test)
    cals_b = calibrate_isotonic(proba_val_b, np.asarray(y_val))
    proba_test_b_cal = apply_isotonic(proba_test_b, cals_b)
    y_pred_b = classes[np.argmax(proba_test_b_cal, axis=1)]

    # --- Mitigated ---
    log.info("=== Training MITIGATED (multiplier=%g) ===", args.multiplier)
    extra_w = pediatric_extra_weights(train_df_sub, args.multiplier)
    booster_m, classes_m = fit_lgbm(X_tr, y_tr, X_val, y_val, extra_weights=extra_w)
    _, proba_val_m = predict_lgbm(booster_m, classes_m, X_val)
    _, proba_test_m = predict_lgbm(booster_m, classes_m, X_test)
    cals_m = calibrate_isotonic(proba_val_m, np.asarray(y_val))
    proba_test_m_cal = apply_isotonic(proba_test_m, cals_m)
    y_pred_m = classes_m[np.argmax(proba_test_m_cal, axis=1)]

    # --- Compare ---
    yt = np.asarray(y_test)
    summary = {
        "baseline":  classification_summary(yt, y_pred_b),
        "mitigated": classification_summary(yt, y_pred_m),
        "multiplier": args.multiplier,
    }
    sub_b = severe_undertriage_by_age(test_df, yt, y_pred_b)
    sub_m = severe_undertriage_by_age(test_df, yt, y_pred_m)
    cmp = sub_b.rename(columns={"severe_undertriage": "baseline"}).merge(
        sub_m.rename(columns={"severe_undertriage": "mitigated", "n": "n2"})[["age_band", "mitigated"]],
        on="age_band"
    )
    cmp["delta"] = cmp["mitigated"] - cmp["baseline"]
    cmp.to_csv(run_dir / "age_band_comparison.csv", index=False)
    save_json(summary, run_dir / "summary.json")

    log.info("\n%s", cmp.to_string(index=False))
    log.info("Overall — baseline acc=%.3f QWK=%.3f sev=%.3f | mitigated acc=%.3f QWK=%.3f sev=%.3f",
             summary["baseline"]["accuracy"], summary["baseline"]["qwk"], summary["baseline"]["severe_undertriage_rate"],
             summary["mitigated"]["accuracy"], summary["mitigated"]["qwk"], summary["mitigated"]["severe_undertriage_rate"])

    # Figure: side-by-side bars per age band
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.4
    idx = np.arange(len(cmp))
    ax.barh(idx + width/2, cmp["baseline"], width, label="Baseline", color="firebrick")
    ax.barh(idx - width/2, cmp["mitigated"], width, label=f"Mitigated (×{args.multiplier:.0f})", color="steelblue")
    ax.set_yticks(idx)
    ax.set_yticklabels(cmp["age_band"])
    ax.set_xlabel("Severe undertriage rate")
    ax.set_title("Mitigation effect on severe undertriage by age band")
    ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "mitigation_age_band.png", dpi=150, bbox_inches="tight")
    log.info("Wrote figure -> %s", run_dir / "mitigation_age_band.png")


if __name__ == "__main__":
    main()