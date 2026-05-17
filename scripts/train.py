"""End-to-end training: load NHAMCS -> clean -> features -> train -> save artifacts.

Usage:
    python scripts/train.py --years 2019 2020 2021 2022 --model lgbm

Produces a timestamped run directory under ``runs/`` containing:
    - model.lgb              LightGBM booster
    - classes.npy            class order for proba columns
    - calibrators.joblib     isotonic calibrators (per-class)
    - feature_bundle.joblib  fitted preprocessing artifacts
    - feature_names.json
    - test_predictions.parquet
    - metrics.json
    - params.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.data import stack_years, clean_nhamcs, train_test_split_stratified, build_feature_matrix  # noqa: E402
from src.models import fit_logistic, fit_lgbm, predict_lgbm  # noqa: E402
from src.eval import classification_summary  # noqa: E402
from src.eval.calibration import calibrate_isotonic, apply_isotonic  # noqa: E402
from src.utils import setup_logging, seed_everything, new_run_dir, save_json  # noqa: E402

log = setup_logging()


def find_raw_files(years: list[int]) -> list[Path]:
    files = []
    for y in years:
        cands = list(config.RAW_DIR.glob(f"ed{y}*.dta")) + list(config.RAW_DIR.glob(f"ED{y}*.dta"))
        if not cands:
            raise FileNotFoundError(f"No NHAMCS file for {y} in {config.RAW_DIR}. Run scripts/download_data.py first.")
        files.append(cands[0])
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, default=[2019, 2020, 2021, 2022])
    ap.add_argument("--model", choices=["lgbm", "logreg"], default="lgbm")
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()

    seed_everything(config.SEED)
    run_dir = new_run_dir(config.RUNS_DIR, tag=args.tag)
    log.info("Run dir: %s", run_dir)
    save_json(vars(args), run_dir / "params.json")

    # 1. Load + clean
    files = find_raw_files(args.years)
    raw = stack_years(files)
    clean = clean_nhamcs(raw)
    clean.to_parquet(config.INTERIM_DIR / "nhamcs_clean.parquet", index=False)

    # 2. Train/test split
    train_df, test_df = train_test_split_stratified(clean)

    # 3. Feature engineering
    for_tree = (args.model == "lgbm")
    X_train, y_train, bundle = build_feature_matrix(train_df, for_tree=for_tree)
    X_test, y_test, _ = build_feature_matrix(test_df, for_tree=for_tree, bundle=bundle)
    log.info("Features: %d cols", X_train.shape[1])

    # Carve a validation slice off training for early stopping + calibration.
    from sklearn.model_selection import train_test_split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.15, stratify=y_train, random_state=config.SEED
    )

    # 4. Fit
    if args.model == "lgbm":
        booster, classes = fit_lgbm(X_tr, y_tr, X_val, y_val)
        y_pred_val, proba_val = predict_lgbm(booster, classes, X_val)
        y_pred_test, proba_test = predict_lgbm(booster, classes, X_test)
        booster.save_model(str(run_dir / "model.lgb"))
        np.save(run_dir / "classes.npy", classes)
    else:
        clf = fit_logistic(X_tr, y_tr)
        classes = clf.classes_
        proba_val = clf.predict_proba(X_val)
        y_pred_val = clf.predict(X_val)
        proba_test = clf.predict_proba(X_test)
        y_pred_test = clf.predict(X_test)
        joblib.dump(clf, run_dir / "model.joblib")
        np.save(run_dir / "classes.npy", classes)

    # 5. Calibrate on validation, apply to test
    calibrators = calibrate_isotonic(proba_val, np.asarray(y_val))
    proba_test_cal = apply_isotonic(proba_test, calibrators)
    y_pred_test_cal = classes[np.argmax(proba_test_cal, axis=1)]
    joblib.dump(calibrators, run_dir / "calibrators.joblib")

    # 6. Persist features + predictions
    joblib.dump(bundle, run_dir / "feature_bundle.joblib")
    with open(run_dir / "feature_names.json", "w", encoding="utf-8") as f:
        json.dump(bundle.feature_names, f)

    test_out = test_df.copy()
    test_out["y_true"] = np.asarray(y_test)
    test_out["y_pred"] = y_pred_test
    test_out["y_pred_cal"] = y_pred_test_cal
    for i, c in enumerate(classes):
        test_out[f"proba_{c}"] = proba_test[:, i]
        test_out[f"proba_cal_{c}"] = proba_test_cal[:, i]
    test_out.to_parquet(run_dir / "test_predictions.parquet", index=False)

    # 7. Metrics
    summary = {
        "uncalibrated": classification_summary(np.asarray(y_test), y_pred_test),
        "calibrated":   classification_summary(np.asarray(y_test), y_pred_test_cal),
        "n_train": int(len(X_tr)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_test)),
        "n_features": int(X_train.shape[1]),
    }
    save_json(summary, run_dir / "metrics.json")
    log.info("Test accuracy=%.3f  QWK=%.3f  undertriage=%.3f  severe-undertriage=%.3f",
             summary["calibrated"]["accuracy"],
             summary["calibrated"]["qwk"],
             summary["calibrated"]["undertriage_rate"],
             summary["calibrated"].get("severe_undertriage_rate", float("nan")) or float("nan"))

    # Convenience symlink-ish: write a 'latest' pointer file
    (config.RUNS_DIR / "latest.txt").write_text(str(run_dir.name), encoding="utf-8")
    log.info("Done. Pointer at %s", config.RUNS_DIR / "latest.txt")


if __name__ == "__main__":
    main()