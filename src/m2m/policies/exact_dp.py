"""Exact finite-horizon Bayes policy in a small environment (spec r2 section 7.3).

Three peers, k = 1, horizon T <= 15, stationary reliabilities drawn from the
uniform midpoint-grid prior, and the chooser's own reliability r_own known. The
per-episode reward of consulting peer j is the expected accuracy of the Bayes
decision from the chooser's signal and j's signal, max(r_own, r_j), under the
posterior. The state is the vector of (successes, failures) per peer, observed
through the selective regime (only the consulted peer's audit is seen).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import numpy as np

from . import GRID, make_prior

PRIOR = make_prior()


@lru_cache(maxsize=None)
def _post(s: int, f: int) -> np.ndarray:
    lp = np.log(PRIOR) + s * np.log(GRID) + f * np.log(1 - GRID)
    p = np.exp(lp - lp.max())
    return p / p.sum()


@lru_cache(maxsize=None)
def _mean(s: int, f: int) -> float:
    return float(_post(s, f) @ GRID)


@lru_cache(maxsize=None)
def _reward(s: int, f: int, r_own: float) -> float:
    return float(_post(s, f) @ np.maximum(r_own, GRID))


def solve(T: int, r_own: float = 0.7, n_peers: int = 3):
    """Returns (value function, optimal action function) over states ((s,f),...) and remaining horizon."""
    assert T <= 15 and n_peers == 3

    @lru_cache(maxsize=None)
    def V(state: Tuple[Tuple[int, int], ...], rem: int) -> float:
        if rem == 0:
            return 0.0
        return max(Qv(state, rem, j) for j in range(n_peers))

    @lru_cache(maxsize=None)
    def Qv(state, rem, j) -> float:
        s, f = state[j]
        p = _mean(s, f)
        up = list(state); up[j] = (s + 1, f)
        dn = list(state); dn[j] = (s, f + 1)
        return _reward(s, f, r_own) + p * V(_canon(up), rem - 1) + (1 - p) * V(_canon(dn), rem - 1)

    return V, Qv


def _canon(state) -> Tuple[Tuple[int, int], ...]:
    # peers are exchangeable a priori, so sort for memoization; the value is unchanged
    return tuple(sorted(state))


def greedy_value(T: int, r_own: float = 0.7) -> float:
    """Exact expected total reward of the greedy (posterior-mean) policy, ties split evenly."""
    @lru_cache(maxsize=None)
    def W(state, rem):
        if rem == 0:
            return 0.0
        means = [_mean(*sf) for sf in state]
        best = max(means)
        acts = [j for j, m in enumerate(means) if abs(m - best) < 1e-12]
        tot = 0.0
        for j in acts:
            s, f = state[j]
            p = _mean(s, f)
            up = list(state); up[j] = (s + 1, f)
            dn = list(state); dn[j] = (s, f + 1)
            tot += _reward(s, f, r_own) + p * W(_canon(up), rem - 1) + (1 - p) * W(_canon(dn), rem - 1)
        return tot / len(acts)
    return W(((0, 0),) * 3, T)


def thompson_value(T: int, r_own: float = 0.7, n: int = 20000, seed: int = 0) -> Tuple[float, float]:
    """Monte Carlo expected total reward of Thompson sampling, with its standard error."""
    g = np.random.default_rng(seed)
    tot = np.zeros(n)
    for b in range(n):
        r = g.choice(GRID, size=3, p=PRIOR)
        sf = [[0, 0] for _ in range(3)]
        for _ in range(T):
            draws = [g.choice(GRID, p=_post(*x)) for x in sf]
            j = int(np.argmax(draws))
            tot[b] += max(r_own, r[j])
            if g.random() < r[j]:
                sf[j][0] += 1
            else:
                sf[j][1] += 1
    return float(tot.mean()), float(tot.std() / np.sqrt(n))
