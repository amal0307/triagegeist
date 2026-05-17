import numpy as np
import pytest

from src.eval.metrics import (
    undertriage_rate,
    overtriage_rate,
    severe_undertriage_rate,
    quadratic_weighted_kappa,
)


def test_undertriage_perfect():
    y = [1, 2, 3, 4, 5]
    assert undertriage_rate(y, y) == 0.0
    assert overtriage_rate(y, y) == 0.0


def test_undertriage_all_undercalled():
    # Every prediction is one step less urgent than truth
    y_true = [1, 2, 3, 4]
    y_pred = [2, 3, 4, 5]
    assert undertriage_rate(y_true, y_pred) == 1.0
    assert overtriage_rate(y_true, y_pred) == 0.0


def test_overtriage_all_overcalled():
    y_true = [2, 3, 4, 5]
    y_pred = [1, 2, 3, 4]
    assert overtriage_rate(y_true, y_pred) == 1.0
    assert undertriage_rate(y_true, y_pred) == 0.0


def test_severe_undertriage_definition():
    # True acuity 1 (Immediate) labeled as 5 (Nonurgent) -> severe
    y_true = [1, 1, 2, 3]
    y_pred = [5, 1, 5, 3]
    # Among truly emergent (true<=2): 2 of 3 got pred>=4 -> 2/3
    assert severe_undertriage_rate(y_true, y_pred) == pytest.approx(2 / 3)


def test_qwk_perfect():
    y = [1, 2, 3, 4, 5]
    assert quadratic_weighted_kappa(y, y) == pytest.approx(1.0)


def test_qwk_penalizes_distance():
    # 1->2 mistake vs 1->5 mistake — the second should hurt much more
    near = quadratic_weighted_kappa([1, 2, 3, 4, 5], [2, 2, 3, 4, 5])
    far  = quadratic_weighted_kappa([1, 2, 3, 4, 5], [5, 2, 3, 4, 5])
    assert near > far