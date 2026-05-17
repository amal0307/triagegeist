"""LightGBM + XGBoost blended ensemble on the tuned LightGBM run.

Trains an XGBoost model on the same train/val/test split, blends its
calibrated probabilities with the tuned LightGBM run's calibrated
probabilities (simple average, then a validation-weighted search),
re-calibrates the blend, evaluates on test, and writes the ensemble
predictions for re-audit.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split as sk_split
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config
from src.data import stack_years, clean_nhamcs, train_test_split_stratified, build_feature_matrix
from src.eval.metrics import classification_summary
from src.eval.calibration import calibrate_isotonic, apply_isotonic
from src.utils import setup_logging, seed_everything, new_run_dir, save_json

log = setup_logging()


def find_raw_files(years):
    files = []
    for y in years:
        cands = list(config.RAW_DIR.glob(f"ed{y}*.dta")) + list(config.RAW_DIR.glob(f"ED{y}*.dta"))
        if not cands:
            raise FileNotFoundError(f"No NHAMCS file for {y}")
        files.append(cands[0])
    return files


def train_xgb(X_tr, y_tr, X_val, y_val):
    classes = np.array(sorted(y_tr.unique()))
    label_to_idx = {c: i for i, c in enumerate(classes)}
    y_tr_idx = y_tr.map(label_to_idx).to_numpy()
    y_val_idx = y_val.map(label_to_idx).to_numpy()
    cls_w = compute_class_weight("balanced", classes=classes, y=y_tr)
    sw = np.array([cls_w[label_to_idx[c]] for c in y_tr])

    params = dict(
        objective="multi:softprob",
        num_class=len(classes),
        eval_metric="mlogloss",
        learning_rate=0.05,
        max_depth=8,
        min_child_weight=5,
        subsample=0.9,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        tree_method="hist",
        seed=config.SEED,
        verbosity=0,
    )
    dtr = xgb.DMatrix(X_tr, label=y_tr_idx, weight=sw, missing=np.nan)
    dva = xgb.DMatrix(X_val, label=y_val_idx, missing=np.nan)
    booster = xgb.train(
        params, dtr,
        num_boost_round=2000,
        evals=[(dtr, "train"), (dva, "valid")],
        early_stopping_rounds=100,
        verbose_eval=100,
    )
    return booster, classes


def predict_xgb(booster, X):
    d = xgb.DMatrix(X, missing=np.nan)
    return booster.predict(d, iteration_range=(0, booster.best_iteration + 1))


def find_best_weight(proba_lgb_val, proba_xgb_val, y_val, classes):
    """Grid search blend weight on validation set."""
    best = (0.5, -np.inf)
    label_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([label_to_idx[c] for c in y_val])
    for w in np.linspace(0.0, 1.0, 21):
        blend = w * proba_lgb_val + (1 - w) * proba_xgb_val
        # Use log-likelihood as the validation objective (lower is better)
        ll = np.mean(np.log(blend[np.arange(len(y_idx)), y_idx].clip(1e-12)))
        if ll > best[1]:
            best = (w, ll)
    return best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, default=[2019, 2020, 2021, 2022])
    ap.add_argument("--lgbm-run", default="latest", help="Path or name of the tuned LightGBM run directory")
    args = ap.parse_args()
    seed_everything(config.SEED)

    if args.lgbm_run == "latest":
        lgbm_run = config.RUNS_DIR / (config.RUNS_DIR / "latest.txt").read_text().strip()
    else:
        p = Path(args.lgbm_run)
        lgbm_run = p if p.is_absolute() else config.RUNS_DIR / p.name
    log.info("LightGBM source run: %s", lgbm_run)
    lgb_preds = pd.read_parquet(lgbm_run / "test_predictions.parquet")
    classes = np.load(lgbm_run / "classes.npy")

    # Rebuild the same train/test/val split deterministically.
    files = find_raw_files(args.years)
    raw = stack_years(files)
    clean = clean_nhamcs(raw)
    train_df, test_df = train_test_split_stratified(clean)
    X_train, y_train, bundle = build_feature_matrix(train_df, for_tree=True)
    X_test, y_test, _ = build_feature_matrix(test_df, for_tree=True, bundle=bundle)
    X_tr, X_val, y_tr, y_val = sk_split(X_train, y_train, test_size=0.15, stratify=y_train, random_state=config.SEED)

    run_dir = new_run_dir(config.RUNS_DIR, tag="ensemble")
    log.info("Run dir: %s", run_dir)

    # 1. Train XGBoost on the same partition.
    log.info("=== Training XGBoost ===")
    booster_xgb, classes_xgb = train_xgb(X_tr, y_tr, X_val, y_val)
    proba_xgb_val = predict_xgb(booster_xgb, X_val)
    proba_xgb_test = predict_xgb(booster_xgb, X_test)
    cals_xgb = calibrate_isotonic(proba_xgb_val, np.asarray(y_val))
    proba_xgb_test_cal = apply_isotonic(proba_xgb_test, cals_xgb)
    proba_xgb_val_cal = apply_isotonic(proba_xgb_val, cals_xgb)

    # 2. Load calibrated LightGBM probas for the SAME validation slice — for that we need to recompute.
    # The lgbm run's parquet only has test predictions. Re-load the model and predict on the validation slice.
    import lightgbm as lgb
    booster_lgb = lgb.Booster(model_file=str(lgbm_run / "model.lgb"))
    cals_lgb = joblib.load(lgbm_run / "calibrators.joblib")
    proba_lgb_val = apply_isotonic(booster_lgb.predict(X_val, num_iteration=booster_lgb.best_iteration), cals_lgb)
    proba_cal_cols = [f"proba_cal_{c}" for c in classes]
    proba_lgb_test_cal = lgb_preds[proba_cal_cols].to_numpy()

    # 3. Find blend weight on validation.
    w = find_best_weight(proba_lgb_val, proba_xgb_val_cal, np.asarray(y_val), classes)
    log.info("Best blend weight (LGB) = %.2f  (XGB = %.2f)", w, 1 - w)

    # 4. Blend on test, optionally re-calibrate.
    proba_blend = w * proba_lgb_test_cal + (1 - w) * proba_xgb_test_cal
    proba_blend = proba_blend / proba_blend.sum(axis=1, keepdims=True).clip(min=1e-12)
    y_pred = classes[np.argmax(proba_blend, axis=1)]

    yt = np.asarray(y_test)
    summary = {
        "lgb_only":  classification_summary(yt, classes[np.argmax(proba_lgb_test_cal, axis=1)]),
        "xgb_only":  classification_summary(yt, classes[np.argmax(proba_xgb_test_cal, axis=1)]),
        "ensemble":  classification_summary(yt, y_pred),
        "blend_weight_lgb": w,
    }
    save_json(summary, run_dir / "metrics.json")
    for k in ("lgb_only", "xgb_only", "ensemble"):
        s = summary[k]
        log.info("%s: acc=%.3f QWK=%.3f undertriage=%.3f severe-und=%.3f",
                 k, s["accuracy"], s["qwk"], s["undertriage_rate"], s["severe_undertriage_rate"])

    booster_xgb.save_model(str(run_dir / "model.xgb"))
    joblib.dump(cals_xgb, run_dir / "calibrators_xgb.joblib")
    np.save(run_dir / "classes.npy", classes)

    test_out = test_df.copy()
    test_out["y_true"] = yt
    test_out["y_pred"] = y_pred
    test_out["y_pred_cal"] = y_pred
    for i, c in enumerate(classes):
        test_out[f"proba_cal_{c}"] = proba_blend[:, i]
        test_out[f"proba_{c}"] = proba_blend[:, i]
    test_out.to_parquet(run_dir / "test_predictions.parquet", index=False)
    (config.RUNS_DIR / "latest.txt").write_text(str(run_dir.name), encoding="utf-8")
    log.info("Done. Pointer at %s", config.RUNS_DIR / "latest.txt")


if __name__ == "__main__":
    main()
