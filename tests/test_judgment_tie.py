"""Judgment ties with floating-point residuals use the specified coin (decision log 10.34)."""
from types import MethodType

import numpy as np

from m2m.analysis import _bayes
from m2m.config import cell
from m2m.policies import ReferencePopulation


def _pop_with_means(m):
    pop = ReferencePopulation("greedy", cell("W4"), 1)
    pop.mean = MethodType(lambda self: np.array([[m]]), pop)
    return pop


def test_tie_with_residual_uses_coin():
    # weights a, b, c with a + b = c: readings A, A and B cancel mathematically, not always in floating point
    a, b = 0.71, 0.66
    la, lb = np.log(a / (1 - a)), np.log(b / (1 - b))
    c = 1 / (1 + np.exp(-(la + lb)))
    m = [0.6] * 12
    m[0], m[1], m[2] = a, b, c
    pop = _pop_with_means(m)
    for coin, want in ((0.2, 1), (0.8, 0)):
        j, pA = pop.judge(0, 0, 1, {1: 1, 2: 0}, coin)
        assert (j, pA) == (want, 0.5)


def test_nonzero_sum_ignores_coin():
    m = [0.6] * 12
    m[0], m[1] = 0.8, 0.7
    pop = _pop_with_means(m)
    assert pop.judge(0, 0, 1, {1: 0}, 0.9)[0] == 1
    assert pop.judge(0, 0, 0, {1: 1}, 0.1)[0] == 0


def test_bayes_helper_tie():
    a, b = 0.71, 0.66
    c = 1 / (1 + np.exp(-(np.log(a / (1 - a)) + np.log(b / (1 - b)))))
    assert _bayes([(a, 1), (b, 1), (c, 0)]) == (None, 0.5)
    assert _bayes([(0.8, 1), (0.7, 0)])[0] == 1
