"""Matplotlib helpers for the writeup figures.

All plotting functions accept a ``ax`` so they compose, and a ``save_to``
shortcut for one-line figure dumps to ``writeup/figures``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config


def _new_ax(figsize=(6, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax


def _save(fig, save_to: Optional[Path]):
    if save_to is not None:
        save_to = Path(save_to)
        save_to.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(save_to, dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_confusion_matrix(cm_df: pd.DataFrame, *, save_to: Optional[Path] = None, ax=None):
    if ax is None:
        fig, ax = _new_ax((5, 4))
    else:
        fig = ax.figure
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_title("Confusion matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    _save(fig, save_to)
    return ax


def plot_reliability(centers, frac, mean_conf, *, save_to=None, ax=None, title="Reliability"):
    if ax is None:
        fig, ax = _new_ax((5, 4))
    else:
        fig = ax.figure
    ax.plot([0, 1], [0, 1], ":", color="gray", lw=1, label="perfect")
    ax.plot(mean_conf, frac, "o-", label="observed")
    ax.set_xlabel("Confidence (predicted prob.)")
    ax.set_ylabel("Empirical accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend()
    _save(fig, save_to)
    return ax


def plot_subgroup_bar(audit_df: pd.DataFrame, metric: str = "undertriage_rate",
                       subgroup_var: Optional[str] = None, *, save_to=None, ax=None):
    df = audit_df.copy()
    if subgroup_var is not None:
        df = df[df["subgroup_var"] == subgroup_var]
    df = df.sort_values(metric, ascending=False)
    if ax is None:
        fig, ax = _new_ax((max(6, 0.4 * len(df)), 4))
    else:
        fig = ax.figure
    sns.barplot(data=df, y="subgroup_value", x=metric, hue="subgroup_var", ax=ax, dodge=False)
    ax.set_title(f"{metric} by subgroup" + (f" ({subgroup_var})" if subgroup_var else ""))
    ax.set_xlabel(metric)
    ax.set_ylabel("")
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    _save(fig, save_to)
    return ax


def plot_disparity_summary(disparity_df: pd.DataFrame, *, save_to=None, ax=None):
    if ax is None:
        fig, ax = _new_ax((6, 3))
    else:
        fig = ax.figure
    sns.barplot(data=disparity_df, y="subgroup_var", x="disparity", color="firebrick", ax=ax)
    ax.set_title(f"Disparity (max - min) — {disparity_df['metric'].iloc[0] if len(disparity_df) else ''}")
    ax.set_xlabel("Gap between worst- and best-served subgroup")
    ax.set_ylabel("")
    _save(fig, save_to)
    return ax


def plot_shap_global(shap_df: pd.DataFrame, top_k: int = 20, *, save_to=None, ax=None):
    df = shap_df.head(top_k)
    if ax is None:
        fig, ax = _new_ax((6, 0.3 * len(df) + 1))
    else:
        fig = ax.figure
    sns.barplot(data=df, y="feature", x="mean_abs_shap", color="steelblue", ax=ax)
    ax.set_title(f"Top-{top_k} global feature importance (mean |SHAP|)")
    ax.set_xlabel("Mean |SHAP|")
    ax.set_ylabel("")
    _save(fig, save_to)
    return ax