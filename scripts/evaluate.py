"""Run the fairness audit + figures against a trained run.

Usage:
    python scripts/evaluate.py --run-dir runs/run-2026-05-16-1230
    python scripts/evaluate.py --run-dir latest
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.eval import (  # noqa: E402
    classification_summary,
    confusion_matrix_df,
    subgroup_audit,
    audit_to_dataframe,
    summarize_disparities,
    reliability_curve_data,
)
from src.viz import (  # noqa: E402
    plot_confusion_matrix,
    plot_reliability,
    plot_subgroup_bar,
    plot_disparity_summary,
)
from src.utils import setup_logging, save_json  # noqa: E402

log = setup_logging()


def resolve_run_dir(arg: str) -> Path:
    if arg == "latest":
        pointer = (config.RUNS_DIR / "latest.txt")
        if not pointer.exists():
            raise FileNotFoundError("No latest run pointer; pass --run-dir explicitly.")
        return config.RUNS_DIR / pointer.read_text().strip()
    p = Path(arg)
    return p if p.is_absolute() else (config.RUNS_DIR / p.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--use-calibrated", action="store_true", default=True)
    args = ap.parse_args()

    run_dir = resolve_run_dir(args.run_dir)
    log.info("Evaluating run %s", run_dir)
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    preds = pd.read_parquet(run_dir / "test_predictions.parquet")
    classes = np.load(run_dir / "classes.npy")
    classes_list = [int(c) for c in classes]

    y_true = preds["y_true"].to_numpy()
    pred_col = "y_pred_cal" if args.use_calibrated else "y_pred"
    y_pred = preds[pred_col].to_numpy()
    proba_cols = [f"proba_cal_{c}" for c in classes] if args.use_calibrated else [f"proba_{c}" for c in classes]
    y_proba = preds[proba_cols].to_numpy()

    # Overall confusion
    cm = confusion_matrix_df(y_true, y_pred, labels=list(classes))
    plot_confusion_matrix(cm, save_to=fig_dir / "confusion_matrix.png")
    cm.to_csv(run_dir / "confusion_matrix.csv")

    # Reliability
    centers, frac, mean_conf = reliability_curve_data(y_true, y_proba, classes=classes_list)
    plot_reliability(centers, frac, mean_conf, save_to=fig_dir / "reliability.png")

    # Fairness audit
    results = subgroup_audit(preds, y_true, y_pred, y_proba=y_proba, classes=classes_list)
    audit_df = audit_to_dataframe(results)
    audit_df.to_csv(run_dir / "audit.csv", index=False)

    for metric in ["undertriage_rate", "severe_undertriage_rate", "accuracy", "ece"]:
        try:
            disp = summarize_disparities(audit_df, metric=metric)
        except KeyError:
            continue
        disp.to_csv(run_dir / f"disparities_{metric}.csv", index=False)
        plot_disparity_summary(disp, save_to=fig_dir / f"disparity_{metric}.png")
        for sg in audit_df["subgroup_var"].unique():
            plot_subgroup_bar(audit_df, metric=metric, subgroup_var=sg,
                              save_to=fig_dir / f"subgroup_{sg}_{metric}.png")

    save_json(classification_summary(y_true, y_pred), run_dir / "metrics_overall_recheck.json")
    log.info("Wrote audit + figures into %s", run_dir)


if __name__ == "__main__":
    main()