"""LightGBM main model."""
from __future__ import annotations

from typing import Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

from src import config


def _categorical_feature_idx(X: pd.DataFrame) -> list[int]:
    base_cat = {"SEX", "RACERETH", "PAYTYPER", "ARREMS", "AGER", "VMONTH", "VDAYR", "YEAR"}
    return [i for i, c in enumerate(X.columns) if c in base_cat]


def fit_lgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.Series] = None,
    *,
    params: Optional[dict] = None,
    num_boost_round: int = 2000,
    early_stopping_rounds: int = 100,
    extra_weights: Optional[np.ndarray] = None,
):
    """Train multiclass LightGBM. `extra_weights` multiplies the per-row weight."""
    classes = np.array(sorted(y_train.unique()))
    label_to_idx = {c: i for i, c in enumerate(classes)}
    y_tr_idx = y_train.map(label_to_idx).to_numpy()

    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    sample_weight = np.array([weights[label_to_idx[c]] for c in y_train])
    if extra_weights is not None:
        extra_weights = np.asarray(extra_weights)
        assert len(extra_weights) == len(sample_weight), "extra_weights length mismatch"
        sample_weight = sample_weight * extra_weights

    p = dict(config.LGBM_DEFAULTS)
    p["num_class"] = len(classes)
    if params:
        p.update(params)

    cat_idx = _categorical_feature_idx(X_train)
    dtrain = lgb.Dataset(X_train, label=y_tr_idx, weight=sample_weight,
                         categorical_feature=cat_idx, free_raw_data=False)
    valid_sets = [dtrain]
    valid_names = ["train"]
    callbacks = [lgb.log_evaluation(period=100)]
    if X_val is not None:
        y_val_idx = y_val.map(label_to_idx).to_numpy()
        dvalid = lgb.Dataset(X_val, label=y_val_idx, categorical_feature=cat_idx,
                             reference=dtrain, free_raw_data=False)
        valid_sets.append(dvalid)
        valid_names.append("valid")
        callbacks.append(lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=True))

    booster = lgb.train(
        p, dtrain,
        num_boost_round=num_boost_round,
        valid_sets=valid_sets, valid_names=valid_names,
        callbacks=callbacks,
    )
    return booster, classes


def predict_lgbm(booster: lgb.Booster, classes: np.ndarray, X: pd.DataFrame):
    proba = booster.predict(X, num_iteration=booster.best_iteration)
    if proba.ndim == 1:
        proba = np.column_stack([1 - proba, proba])
    y_pred = classes[np.argmax(proba, axis=1)]
    return y_pred, proba