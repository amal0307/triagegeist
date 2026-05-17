"""Generate the 560x280 px cover image for the Kaggle submission."""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RUN = ROOT / "runs" / "ensemble-2026-05-16-1138"
OUT = ROOT / "writeup" / "cover.png"

CREAM = "#FAF7F2"
RED   = "#B23A48"
INK   = "#1A1A1A"


def main():
    preds = pd.read_parquet(RUN / "test_predictions.parquet")
    yt = preds["y_true"].to_numpy()
    yp = preds["y_pred_cal"].to_numpy()
    classes = sorted(np.unique(yt).tolist())
    cm = confusion_matrix(yt, yp, labels=classes)
    cm_df = pd.DataFrame(cm, index=classes, columns=classes)

    disp = pd.read_csv(RUN / "disparities_severe_undertriage_rate.csv")
    labels_map = {"age_band": "Age band", "payer": "Payer",
                  "race_ethnicity": "Race / ethnicity", "sex": "Sex"}
    disp = disp.sort_values("disparity", ascending=True)
    disp["label"] = disp["subgroup_var"].map(labels_map)

    fig = plt.figure(figsize=(5.6, 2.8), dpi=100, facecolor=CREAM)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0],
                          left=0.08, right=0.97, top=0.74, bottom=0.18, wspace=0.45)

    fig.text(0.06, 0.93, "Triagegeist", fontsize=17, fontweight="bold",
             color=INK, ha="left", va="top")
    fig.text(0.06, 0.83, "audited acuity prediction for emergency triage",
             fontsize=7.5, color=INK, ha="left", va="top", style="italic")

    ax1 = fig.add_subplot(gs[0], facecolor=CREAM)
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", cbar=False,
                ax=ax1, annot_kws={"size": 6}, linewidths=0.4, linecolor=CREAM)
    ax1.set_xlabel("Predicted acuity", fontsize=7, color=INK)
    ax1.set_ylabel("True acuity", fontsize=7, color=INK)
    ax1.tick_params(axis="both", labelsize=6, colors=INK)
    ax1.set_title("Confusion matrix - zero ESI-1 to ESI-5", fontsize=7.5, color=INK, pad=3)

    ax2 = fig.add_subplot(gs[1], facecolor=CREAM)
    bars = ax2.barh(disp["label"], disp["disparity"], color=RED)
    for b, v in zip(bars, disp["disparity"]):
        ax2.text(v + 0.005, b.get_y() + b.get_height()/2,
                 f"{v*100:.0f} pp", va="center", fontsize=6.5, color=INK)
    ax2.set_xlabel("Severe-undertriage gap (max - min)", fontsize=7, color=INK)
    ax2.tick_params(axis="both", labelsize=7, colors=INK)
    ax2.set_xlim(0, disp["disparity"].max() * 1.25)
    ax2.set_title("Audited disparity across subgroups", fontsize=7.5, color=INK, pad=3)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax2.spines[s].set_color("#888")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=100, facecolor=CREAM, bbox_inches=None, pad_inches=0)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
