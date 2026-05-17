"""Sweep mitigation multipliers, plot the Pareto trade-off.

Trains one baseline + N mitigated LightGBMs, records per-model:
  pediatric_severe_undertriage, severe_undertriage_75plus, overall_qwk, overall_acc,
then writes a sweep CSV + a Pareto trade-off figure.

Usage:
    py scripts/mitigation_sweep.py --multipliers 1 2 3 5 10 20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.data import stack_years, clean_nhamcs, train_test_split_stratified, build_feature_matrix  # noqa: E402
from src.models.gbm import fit_lgbm, predict_lgbm  # noqa: E402
from src.eval.metrics import classification_summary, severe_undertriage_rate, quadratic_weighted_kappa  # noqa: E402
from src.eval.calibration import calibrate_isotonic, apply_isotonic  # noqa: E402
from src.utils import setup_logging, seed_everything, new_run_dir, save_json  # noqa: E402

log = setup_logging()


def pediatric_extra_weights(df_train, multiplier):
    w = np.ones(len(df_train), dtype=float)
    mask = (df_train["AGER"] == 1) & (df_train[config.TARGET].isin([1, 2]))
    w[mask.to_numpy()] = multiplier
    return w


def find_raw_files(years):
    files = []
    for y in years:
        cands = list(config.RAW_DIR.glob(f"ed{y}*.dta")) + list(config.RAW_DIR.glob(f"ED{y}*.dta"))
        if not cands:
            raise FileNotFoundError(f"No NHAMCS file for {y}")
        files.append(cands[0])
    return files


def metrics_for(yt, yp, df_test):
    m = {
        "accuracy": float((yt == yp).mean()),
        "qwk": quadratic_weighted_kappa(yt, yp),
        "severe_undertriage_overall": severe_undertriage_rate(yt, yp),
    }
    for ager_val, name in [(1, "Under 15"), (2, "15-24"), (3, "25-44"), (4, "45-64"), (5, "65-74"), (6, "75+")]:
        mask = (df_test["AGER"] == ager_val).to_numpy()
        if mask.sum() >= 50:
            m[f"sev_und__{name}"] = severe_undertriage_rate(yt[mask], yp[mask])
    return m


def train_one(X_tr, y_tr, X_val, y_val, X_test, y_test, extra_w):
    booster, classes = fit_lgbm(X_tr, y_tr, X_val, y_val, extra_weights=extra_w)
    _, proba_val = predict_lgbm(booster, classes, X_val)
    _, proba_test = predict_lgbm(booster, classes, X_test)
    cals = calibrate_isotonic(proba_val, np.asarray(y_val))
    proba_test_cal = apply_isotonic(proba_test, cals)
    y_pred = classes[np.argmax(proba_test_cal, axis=1)]
    return y_pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, default=[2019, 2020, 2021, 2022])
    ap.add_argument("--multipliers", nargs="+", type=float, default=[1.0, 2.0, 3.0, 5.0, 10.0, 20.0])
    args = ap.parse_args()

    seed_everything(config.SEED)
    run_dir = new_run_dir(config.RUNS_DIR, tag="mitigation-sweep")
    log.info("Run dir: %s", run_dir)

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

    yt = np.asarray(y_test)
    rows = []
    for mult in args.multipliers:
        log.info("=== multiplier=%g ===", mult)
        extra_w = pediatric_extra_weights(train_df_sub, mult) if mult != 1.0 else None
        n_up = int(((train_df_sub["AGER"] == 1) & (train_df_sub[config.TARGET].isin([1, 2]))).sum())
        log.info("  upweighting %d rows by ×%g", n_up if mult != 1.0 else 0, mult)
        y_pred = train_one(X_tr, y_tr, X_val, y_val, X_test, yt, extra_w)
        m = metrics_for(yt, y_pred, test_df)
        m["multiplier"] = mult
        rows.append(m)
        log.info("  acc=%.3f QWK=%.3f pediatric=%.3f 75+=%.3f",
                 m["accuracy"], m["qwk"], m.get("sev_und__Under 15", float("nan")), m.get("sev_und__75+", float("nan")))

    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "sweep.csv", index=False)
    log.info("\n%s", df.to_string(index=False))

    # Pareto plot: pediatric severe undertriage (lower=better) vs overall QWK (higher=better)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(df["multiplier"], df["sev_und__Under 15"], "o-", color="firebrick", label="Under 15")
    axes[0].plot(df["multiplier"], df["sev_und__75+"], "s-", color="steelblue", label="75+")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Pediatric upweight multiplier (log scale)")
    axes[0].set_ylabel("Severe undertriage rate")
    axes[0].set_title("Mitigation effect by age band")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(df["sev_und__Under 15"], df["qwk"], "o-", color="black")
    for _, r in df.iterrows():
        axes[1].annotate(f"×{r['multiplier']:.0f}", (r["sev_und__Under 15"], r["qwk"]),
                         textcoords="offset points", xytext=(6, 4), fontsize=9)
    axes[1].set_xlabel("Pediatric severe undertriage (lower is better)")
    axes[1].set_ylabel("Overall QWK (higher is better)")
    axes[1].set_title("Pareto trade-off: fairness vs ordinal agreement")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(run_dir / "mitigation_sweep.png", dpi=150, bbox_inches="tight")
    log.info("Wrote figure -> %s", run_dir / "mitigation_sweep.png")


if __name__ == "__main__":
    main()