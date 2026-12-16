"""Computational reference policies (spec r2 section 7).

Every learning policy keeps, for each chooser i and instrument j (own included),
a posterior over reliability on the midpoint grid {0.5025, ..., 0.9975}. Policies
update only on audits released to them. State arrays are [B, N, N, G].
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..config import WorldConfig

GRID = 0.5025 + 0.005 * np.arange(100)


def make_prior(kind: str = "uniform") -> np.ndarray:
    """uniform: flat on the grid (mean 0.75). beta22: proportional to g(1-g).
    beta:m:c: Beta on the rescaled support x = (g - 0.5)/0.5 with mean m (on the reliability scale)
    and concentration c = a + b. beta:0.75:2 equals the uniform prior."""
    if kind == "uniform":
        p = np.ones_like(GRID)
    elif kind == "beta22":
        p = GRID * (1 - GRID)
    elif kind.startswith("beta:"):
        _, m, c = kind.split(":")
        m, c = float(m), float(c)
        mu = (m - 0.5) / 0.5
        a, b = mu * c, (1 - mu) * c
        x = (GRID - 0.5) / 0.5
        p = np.exp((a - 1) * np.log(x) + (b - 1) * np.log(1 - x))
    else:
        raise ValueError(kind)
    return p / p.sum()


def topk_choice(score: np.ndarray, u: np.ndarray, k: int) -> np.ndarray:
    """Top k by score per chooser, self excluded, exact ties broken by u. [B,N,N] -> bool."""
    N = score.shape[-1]
    key = np.round(score, 9) + u * 1e-10
    idx = np.arange(N)
    key = key.copy()
    key[..., idx, idx] = -np.inf
    order = np.argsort(-key, axis=-1)[..., :k]
    m = np.zeros(score.shape, dtype=bool)
    np.put_along_axis(m, order, True, axis=-1)
    return m


KINDS = ("random", "greedy", "thompson", "change_aware", "announcement_aware",
         "announcement_pooled", "oracle")


JUDGMENT_TIE_TOL = 1e-9


class ReferencePopulation:
    """A population of N reference learners in each of B worlds."""

    def __init__(self, kind: str, cfg: WorldConfig, B: int, hazard: float = 1 / 20,
                 prior: str = "uniform"):
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind, self.cfg, self.B = kind, cfg, B
        self.h = hazard if kind in ("change_aware", "announcement_aware", "announcement_pooled") else 0.0
        self.prior = make_prior(prior)
        N = cfg.N
        self.post = np.broadcast_to(self.prior, (B, N, N, GRID.size)).copy()
        self.right = np.zeros((B, N, N))
        self.wrong = np.zeros((B, N, N))

    # --- belief dynamics -------------------------------------------------
    def begin_episode(self, e: int) -> None:
        if self.h and e > 0:
            self.post = (1 - self.h) * self.post + self.h * self.prior
        if e == self.cfg.L and self.cfg.announce:
            if self.kind == "announcement_aware":
                self.post[:] = self.prior
            elif self.kind == "announcement_pooled":
                # labeled heuristic: one common posterior from all audits this chooser has seen
                R = self.right.sum(-1, keepdims=True)
                W = self.wrong.sum(-1, keepdims=True)
                logp = np.log(self.prior) + R * np.log(GRID) + W * np.log(1 - GRID)
                logp -= logp.max(-1, keepdims=True)
                p = np.exp(logp)
                p /= p.sum(-1, keepdims=True)
                self.post = np.broadcast_to(p[:, :, None, :], self.post.shape).copy()

    def observe(self, released: np.ndarray, Q: np.ndarray) -> None:
        """released, Q: [B, N, N]. Update only on released audits."""
        lik = np.where(released[..., None], np.where(Q[..., None] == 1, GRID, 1 - GRID), 1.0)
        self.post *= lik
        self.post /= self.post.sum(-1, keepdims=True)
        self.right += released & (Q == 1)
        self.wrong += released & (Q == 0)

    def mean(self) -> np.ndarray:
        return self.post @ GRID

    # --- decisions -------------------------------------------------------
    def choose(self, e: int, u: np.ndarray, u_ts: np.ndarray, r_true: Optional[np.ndarray]) -> np.ndarray:
        k = self.cfg.k
        if self.kind == "random":
            score = np.zeros(u.shape)
        elif self.kind == "greedy":
            score = self.mean()
        elif self.kind == "oracle":
            score = np.broadcast_to(r_true[:, None, :], u.shape)
        else:   # thompson family
            cdf = np.cumsum(self.post, axis=-1)
            idx = (cdf < u_ts[..., None]).sum(-1)
            score = GRID[np.minimum(idx, GRID.size - 1)]
        return topk_choice(score, u, k)

    def judge(self, i: int, b: int, own: int, delivered: dict, coin: float):
        """Plug-in Bayes judgment (spec 7.2). delivered: {j: signal}. Returns (judgment, p_A)."""
        m = self.mean()[b, i]
        s = 0.0
        for j, x in list(delivered.items()) + [(i, own)]:
            w = np.log(m[j] / (1 - m[j]))
            s += w * (1 if x == 1 else -1)
        # A mathematical tie (equal and opposite weights) can leave a floating-point residual of order 1e-15, whose
        # sign would replace the specified coin. Sums within JUDGMENT_TIE_TOL of zero are ties (decision log 10.34).
        if abs(s) <= JUDGMENT_TIE_TOL:
            return (1 if coin < 0.5 else 0), 0.5
        pA = 1 / (1 + np.exp(-s))
        return (1, pA) if s > 0 else (0, pA)
