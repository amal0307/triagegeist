"""Baseline models.

We deliberately include an *ordinal* baseline: triage acuity is an ordered
target (1 is more urgent than 2 is more urgent than 3...), and a model that
ignores order will treat misclassifying a 1 as a 5 the same as misclassifying
a 1 as a 2. That's the difference between "delay" and "missed crisis."
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src import config


def fit_logistic(X, y, *, C: float = 1.0, max_iter: int = 2000):
    """Multinomial logistic regression with standard scaling."""
    pipe = Pipeline([
        ("scale", StandardScaler(with_mean=False)),
        ("lr", LogisticRegression(
            C=C,
            max_iter=max_iter,
            multi_class="multinomial",
            solver="lbfgs",
            n_jobs=-1,
            random_state=config.SEED,
        )),
    ])
    pipe.fit(X, y)
    return pipe


def fit_ordinal_logistic(X, y):
    """Ordinal logistic regression via statsmodels' OrderedModel.

    Used as a calibrated probabilistic baseline that respects the ordering of
    acuity. Returns a wrapper exposing ``predict_proba`` and ``predict``.
    """
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    Xv = np.asarray(X, dtype=float)
    yv = np.asarray(y, dtype=int)
    model = OrderedModel(yv, Xv, distr="logit")
    res = model.fit(method="bfgs", disp=False, maxiter=200)

    class _Wrapper:
        def __init__(self, res, classes):
            self.res = res
            self.classes_ = np.asarray(classes)

        def predict_proba(self, Xnew):
            return np.asarray(self.res.model.predict(self.res.params, exog=np.asarray(Xnew, dtype=float)))

        def predict(self, Xnew):
            proba = self.predict_proba(Xnew)
            return self.classes_[np.argmax(proba, axis=1)]

    return _Wrapper(res, sorted(np.unique(yv)))