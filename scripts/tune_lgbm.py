"""Optuna HPO + 5-fold CV + final retrain + test evaluation."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split as sk_split
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config
from src.data import stack_years, clean_nhamcs, train_test_split_stratified, build_feature_matrix
from src.models.gbm import _categorical_feature_idx, predict_lgbm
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


def cv_logloss(X, y, params, cat_idx, n_splits=5):
    classes = np.array(sorted(y.unique()))
    label_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = y.map(label_to_idx).to_numpy()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.SEED)
    losses = []
    for tr, va in skf.split(X, y_idx):
        Xt, Xv = X.iloc[tr], X.iloc[va]
        yt, yv = y_idx[tr], y_idx[va]
        cls_w = compute_class_weight("balanced", classes=np.arange(len(classes)), y=yt)
        sw = cls_w[yt]
        dtr = lgb.Dataset(Xt, label=yt, weight=sw, categorical_feature=cat_idx, free_raw_data=False)
        dva = lgb.Dataset(Xv, label=yv, categorical_feature=cat_idx, reference=dtr, free_raw_data=False)
        p = dict(params); p["num_class"] = len(classes); p["objective"] = "multiclass"; p["verbose"] = -1; p["seed"] = config.SEED
        booster = lgb.train(p, dtr, num_boost_round=2000, valid_sets=[dva], valid_names=["va"],
                            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)])
        losses.append(booster.best_score["va"]["multi_logloss"])
    return float(np.mean(losses))


def make_objective(X, y, cat_idx):
    def objective(trial):
        params = {
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "num_leaves":       trial.suggest_int("num_leaves", 31, 255),
            "max_depth":        trial.suggest_int("max_depth", -1, 12),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 200),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
            "bagging_freq":     trial.suggest_int("bagging_freq", 0, 10),
            "lambda_l1":        trial.suggest_float("lambda_l1", 1e-3, 10.0, log=True),
            "lambda_l2":        trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
        }
        return cv_logloss(X, y, params, cat_idx, n_splits=5)
    return objective


def train_final(X_train, y_train, X_test, y_test, best_params, cat_idx):
    X_tr, X_val, y_tr, y_val = sk_split(X_train, y_train, test_size=0.15, stratify=y_train, random_state=config.SEED)
    classes = np.array(sorted(y_train.unique()))
    label_to_idx = {c: i for i, c in enumerate(classes)}
    y_tr_idx = y_tr.map(label_to_idx).to_numpy()
    y_val_idx = y_val.map(label_to_idx).to_numpy()
    cls_w = compute_class_weight("balanced", classes=classes, y=y_tr)
    sw = np.array([cls_w[label_to_idx[c]] for c in y_tr])
    p = dict(best_params); p["num_class"] = len(classes); p["objective"] = "multiclass"; p["verbose"] = -1; p["seed"] = config.SEED
    dtr = lgb.Dataset(X_tr, label=y_tr_idx, weight=sw, categorical_feature=cat_idx, free_raw_data=False)
    dva = lgb.Dataset(X_val, label=y_val_idx, categorical_feature=cat_idx, reference=dtr, free_raw_data=False)
    booster = lgb.train(p, dtr, num_boost_round=3000, valid_sets=[dtr, dva], valid_names=["train", "valid"],
                        callbacks=[lgb.log_evaluation(period=100), lgb.early_stopping(stopping_rounds=100, verbose=True)])
    _, proba_val = predict_lgbm(booster, classes, X_val)
    _, proba_test = predict_lgbm(booster, classes, X_test)
    cals = calibrate_isotonic(proba_val, np.asarray(y_val))
    proba_test_cal = apply_isotonic(proba_test, cals)
    y_pred_cal = classes[np.argmax(proba_test_cal, axis=1)]
    return booster, classes, cals, y_pred_cal, proba_test_cal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, default=[2019, 2020, 2021, 2022])
    ap.add_argument("--trials", type=int, default=50)
    args = ap.parse_args()
    seed_everything(config.SEED)
    run_dir = new_run_dir(config.RUNS_DIR, tag="optuna")
    log.info("Run dir: %s", run_dir)
    files = find_raw_files(args.years)
    raw = stack_years(files)
    clean = clean_nhamcs(raw)
    train_df, test_df = train_test_split_stratified(clean)
    X_train, y_train, bundle = build_feature_matrix(train_df, for_tree=True)
    X_test, y_test, _ = build_feature_matrix(test_df, for_tree=True, bundle=bundle)
    cat_idx = _categorical_feature_idx(X_train)
    log.info("Tuning on n=%d, %d features, %d trials, 5-fold CV.", len(X_train), X_train.shape[1], args.trials)
    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=config.SEED),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=10),
                                study_name="triagegeist-lgbm")
    study.optimize(make_objective(X_train, y_train, cat_idx), n_trials=args.trials, show_progress_bar=True)
    save_json({"best_params": study.best_params, "best_cv_logloss": study.best_value, "n_trials": len(study.trials)},
              run_dir / "best.json")
    study.trials_dataframe().to_csv(run_dir / "trials.csv", index=False)
    log.info("Best CV logloss: %.4f", study.best_value)
    log.info("Best params: %s", study.best_params)
    log.info("=== Final retrain with best params ===")
    booster, classes, cals, y_pred, proba = train_final(X_train, y_train, X_test, y_test, study.best_params, cat_idx)
    booster.save_model(str(run_dir / "model.lgb"))
    np.save(run_dir / "classes.npy", classes)
    joblib.dump(cals, run_dir / "calibrators.joblib")
    joblib.dump(bundle, run_dir / "feature_bundle.joblib")
    yt = np.asarray(y_test)
    summary = classification_summary(yt, y_pred)
    save_json({"test": summary, "best_params": study.best_params}, run_dir / "metrics.json")
    log.info("Tuned test: acc=%.3f QWK=%.3f undertriage=%.3f severe-und=%.3f",
             summary["accuracy"], summary["qwk"], summary["undertriage_rate"], summary["severe_undertriage_rate"])
    test_out = test_df.copy()
    test_out["y_true"] = yt
    test_out["y_pred"] = y_pred
    test_out["y_pred_cal"] = y_pred
    for i, c in enumerate(classes):
        test_out[f"proba_cal_{c}"] = proba[:, i]
        test_out[f"proba_{c}"] = proba[:, i]
    test_out.to_parquet(run_dir / "test_predictions.parquet", index=False)
    (config.RUNS_DIR / "latest.txt").write_text(str(run_dir.name), encoding="utf-8")
    log.info("Done. Pointer at %s", config.RUNS_DIR / "latest.txt")


if __name__ == "__main__":
    main()
