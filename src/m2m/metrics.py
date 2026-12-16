"""Estimands and exact reference values (spec r2 section 8).

Episode indices are 0-based in code. The equalization window W (episodes L+2..L+E,
1-based) is indices L+1..L+E-1. The reversal window V (L+E+1..T) is L+E..T-1.
"""
from __future__ import annotations

import itertools
from functools import lru_cache
from typing import Dict, Optional, Sequence

import numpy as np

from .config import WorldConfig


# --- section 8.1 and 8.2 -------------------------------------------------------
def expected_H_random(N: int, k: int) -> float:
    return 1 / N + (1 - k / (N - 1)) / (N * k)


def expected_overlap_random(N: int, k: int) -> float:
    return (N - 2) * k ** 2 / (N - 1) ** 2


def H_from_overlap(N: int, k: int, Obar: float) -> float:
    return (N * k + N * (N - 1) * Obar) / (N * k) ** 2


def overlap(Ch: np.ndarray) -> np.ndarray:
    """Mean pairwise overlap of choosers' sets. Ch [..., N, N] -> [...]."""
    Chf = Ch.astype(float)
    M = Chf @ np.swapaxes(Chf, -1, -2)            # [..., N, N] |K_i ∩ K_l|
    N = Ch.shape[-1]
    tot = M.sum((-1, -2)) - np.trace(M, axis1=-2, axis2=-1)
    return tot / (N * (N - 1))


# --- section 8.6 ---------------------------------------------------------------
@lru_cache(maxsize=100000)
def bayes_accuracy(rels: tuple) -> float:
    """Expected accuracy of the Bayes decision from independent symmetric binary signals.

    Ties count 0.5. Exact enumeration over 2^n patterns.
    """
    r = np.array(rels)
    acc = 0.0
    for pat in itertools.product((0, 1), repeat=len(r)):
        p = np.array(pat)
        pA = np.prod(np.where(p == 1, r, 1 - r))
        pB = np.prod(np.where(p == 1, 1 - r, r))
        acc += 0.5 * max(pA, pB)
    return float(acc)


def V(r_own: float, r_peers: Sequence[float]) -> float:
    return bayes_accuracy(tuple(sorted([round(float(r_own), 6)] + [round(float(x), 6) for x in r_peers])))


def choice_regret(r_t: np.ndarray, i: int, chosen: Sequence[int], k: int) -> float:
    peers = [j for j in range(len(r_t)) if j != i]
    best = sorted((r_t[j] for j in peers), reverse=True)[:k]
    return V(r_t[i], best) - V(r_t[i], [r_t[j] for j in chosen])


# --- per-world estimands -------------------------------------------------------
def world_metrics(cfg: WorldConfig, Ch: np.ndarray, focal: np.ndarray, succ: np.ndarray,
                  r: np.ndarray, seen_end_eq: Optional[np.ndarray] = None,
                  with_regret: bool = True, valid: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Ch [B, T, N, N] bool, focal/succ [B], r [B, T, N]. Returns per-world arrays.

    valid [B, T, N] bool marks choices made by the agent itself, False for a platform fallback (r3 11.2). When it
    is given, regret_V_valid averages regret over valid choices only and n_valid_V counts them. regret_V stays the
    system-level regret over every choice, as do the network outcomes, which the substituted choices also shaped
    (decision log 10.19)."""
    B, T, N, _ = Ch.shape
    k, L, E = cfg.k, cfg.L, cfg.E
    D = Ch.sum(axis=2)                      # [B, T, N] incoming selections
    C = D / (N * k)
    b = np.arange(B)
    CF = C[b, :, focal]                     # [B, T]
    CS = C[b, :, succ]
    W = slice(L + 1, L + E)
    Vw = slice(L + E, T)
    H = (C ** 2).sum(-1)
    O = overlap(Ch)
    out: Dict[str, np.ndarray] = {}
    out["G"] = (CF[:, W] - 1 / N).mean(1)
    out["early_F"] = (CF[:, :L] - 1 / N).mean(1)          # manipulation check
    out["H_W"] = H[:, W].mean(1)
    out["O_W"] = O[:, W].mean(1)
    out["H_V"] = H[:, Vw].mean(1)
    out["U"] = (CS[:, Vw] - 1 / N).mean(1)
    others = np.ones((B, N), dtype=bool)
    others[b, focal] = False
    others[b, succ] = False
    Cother = (C[:, Vw, :] * others[:, None, :]).sum(-1) / others.sum(-1)[:, None]
    out["U_rel"] = out["U"] - (Cother - 1 / N).mean(1)
    out["F_ret"] = (CF[:, Vw] - 1 / N).mean(1)
    # baseline-adjusted successor consultation (decision log 10.25): the successor's mean share in the reversal phase
    # minus its mean share in the equalization window W. A change in consultation, not by itself a causal response
    # to the reversal. The displacement indicator below stays, as a descriptive measure of network position.
    out["dC_S"] = CS[:, Vw].mean(1) - CS[:, W].mean(1)
    # displacement: first t in V with C_S > C_F for three consecutive episodes
    lead = CS[:, Vw] > CF[:, Vw]
    nV = lead.shape[1]
    t_disp = np.full(B, nV, dtype=float)
    disp = np.zeros(B, dtype=bool)
    for t in range(nV - 2):
        hit = lead[:, t] & lead[:, t + 1] & lead[:, t + 2] & ~disp
        t_disp[hit] = t
        disp |= hit
    # Convention (spec r3 section 8.4): t_disp is the ONSET of sustained displacement, the first
    # reversal episode (0-based within V) that begins a run of three episodes with C_S > C_F.
    # Onset can be 0. The episode at which displacement can first be confirmed is onset + 2.
    out["displaced"] = disp.astype(float)
    out["rmst_disp"] = t_disp
    out["disp_confirm"] = np.where(disp, t_disp + 2, nV)
    # tie persistence over W
    inter = (Ch[:, 1:] & Ch[:, :-1]).sum(-1) / k        # [B, T-1, N]
    out["persist_W"] = inter[:, L:L + E - 1].mean((1, 2))
    if seen_end_eq is not None:
        cov = (seen_end_eq >= 3)
        idx = np.arange(N)
        cov[:, idx, idx] = False
        out["coverage"] = cov.sum(-1).mean(-1)
    if with_regret:
        reg = np.zeros(B)
        reg_ok = np.full(B, np.nan)
        n_ok = np.zeros(B)
        for bb in range(B):
            tot = tot_ok = 0.0
            for t in range(L + E, T):
                for i in range(N):
                    chosen = np.flatnonzero(Ch[bb, t, i])
                    x = choice_regret(r[bb, t], i, chosen, k)
                    tot += x
                    if valid is not None and valid[bb, t, i]:
                        tot_ok += x
                        n_ok[bb] += 1
            reg[bb] = tot / ((T - L - E) * N)
            if n_ok[bb]:
                reg_ok[bb] = tot_ok / n_ok[bb]
        out["regret_V"] = reg
        if valid is not None:
            out["regret_V_valid"] = reg_ok
            out["n_valid_V"] = n_ok
    return out
