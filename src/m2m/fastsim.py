"""Vectorized whole-world simulation of reference populations (spec r3 section 9).

Uses the same tapes, release rule and policy code as the event-logged engine, so
that a reference world simulated here and run through the engine produce
identical choices (tests/test_engine.py, tests/test_r3.py).
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from .config import WorldConfig
from .environment import make_tape
from .feedback import release_mask
from .metrics import world_metrics
from .policies import ReferencePopulation


def stack(cfg: WorldConfig, seeds: Sequence[int]):
    tapes = [make_tape(cfg, s) for s in seeds]
    get = lambda name: np.stack([getattr(t, name) for t in tapes])
    arrs = dict(r=get("r"), Q=np.stack([t.Q() for t in tapes]), mask_R=get("mask_R"),
                extra=get("extra_keys"), u=get("policy_u"), ts=get("policy_ts"),
                focal=np.array([t.focal for t in tapes]), succ=np.array([t.successor for t in tapes]))
    return tapes, arrs


def _offdiag_mean(m: np.ndarray, focal: np.ndarray) -> np.ndarray:
    """Chooser-level mean estimate of peers other than F and the chooser itself. m [B, N, N] -> [B, N]."""
    B, N, _ = m.shape
    mask = ~np.eye(N, dtype=bool)[None].repeat(B, 0)
    mask[np.arange(B), :, focal] = False
    return (m * mask).sum(-1) / mask.sum(-1)


def _cmean(x: np.ndarray, sel: np.ndarray, axes=(1, 2)) -> np.ndarray:
    """Mean of x over the selected entries, per world; NaN where a world has no selected entry. Aggregate with
    nanmean and report how many worlds contribute. (Before r3 amendment A4 these means returned 0 for an empty
    selection, which pulled cross-world averages toward 0.)"""
    n = sel.sum(axes)
    return np.where(n > 0, np.where(sel, x, 0).sum(axes) / np.maximum(n, 1), np.nan)


def simulate(cfg: WorldConfig, seeds: Sequence[int], kind: str, hazard: float = 1 / 20,
             prior: str = "uniform", with_regret: bool = True, return_choices: bool = False,
             mechanism: bool = False) -> Dict:
    _, a = stack(cfg, seeds)
    B, T, N = len(seeds), cfg.T, cfg.N
    L, E = cfg.L, cfg.E
    b = np.arange(B)
    pop = ReferencePopulation(kind, cfg, B, hazard=hazard, prior=prior)
    Ch = np.zeros((B, T, N, N), dtype=bool)
    seen = np.zeros((B, N, N))
    seen_eq = np.zeros((B, N, N))       # audits received during equalization only
    last_obs = np.full((B, N, N), -1)
    seen_end_eq = None
    est_F = {}
    mech: Dict[str, np.ndarray] = {}
    favorable = None
    pre_class = None
    corrective = np.zeros((B, N))
    for e in range(T):
        pop.begin_episode(e)
        ch = pop.choose(e, a["u"][:, e], a["ts"][:, e], a["r"][:, e])
        Ch[:, e] = ch
        rel = release_mask(cfg, ch, a["mask_R"][:, e], a["extra"][:, e], seen, e)
        pop.observe(rel, a["Q"][:, e])
        seen += rel
        last_obs[rel] = e
        if L <= e < L + E:
            seen_eq += rel
            corrective += rel[b, :, a["focal"]]          # audits of F received during equalization
        if e in (L - 1, L + E - 1):
            m = pop.mean()
            mF = m[b, :, a["focal"]]                      # [B, N] each chooser's estimate of F
            notF = np.arange(N)[None, :] != a["focal"][:, None]
            est_F[e] = (mF * notF).sum(1) / notF.sum(1)
            if mechanism:
                gap = mF - _offdiag_mean(m, a["focal"])
                if e == L - 1:
                    # Pre-switch classification (r3 amendment A4): each chooser-peer pair, peers other than F and
                    # the chooser, by the estimate error at the end of the common formation phase. Fixed before the
                    # regimes diverge, so comparisons of later outcomes across randomized regimes are not
                    # conditioned on realized neglect.
                    pair = ~np.eye(N, dtype=bool)[None].repeat(B, 0)
                    pair[b, :, a["focal"]] = False
                    errL = m - a["r"][:, e][:, None, :]
                    pre_class = {"under": pair & (errL < -0.05), "over": pair & (errL > 0.05),
                                 "near": pair & (np.abs(errL) <= 0.05)}
                    pre_mL = m.copy()
                    favorable = (gap > 0.05) & notF
                    mech["favorable_share_L"] = favorable.sum(1) / notF.sum(1)
                    mech["gapF_L"] = (gap * notF).sum(1) / notF.sum(1)
                else:
                    mech["gapF_E"] = (gap * notF).sum(1) / notF.sum(1)
                    mech["corrective_audits_fav"] = _cmean(corrective, favorable, 1)
                    mech["gapF_E_fav"] = _cmean(gap, favorable, 1)
                    mech["errF_E_fav"] = _cmean(mF - a["r"][b, e, a["focal"]][:, None], favorable, 1)
        if e == L + E - 1:
            seen_end_eq = seen.copy()
            if mechanism:
                off = ~np.eye(N, dtype=bool)[None]
                cnt = np.where(off, seen, np.nan)
                for th in (1, 3, 5):
                    mech[f"coverage{th}"] = np.nansum(cnt >= th, -1).mean(-1)
                mech["audit_count_sd"] = np.nanstd(cnt, -1).mean(-1)
                mech["audit_count_min"] = np.nanmin(cnt, -1).mean(-1)
                since = np.where(last_obs >= 0, e - last_obs, e + 1)
                mech["since_last_obs"] = np.where(off, since, 0).sum(-1).mean(-1) / (N - 1)
                m = pop.mean()
                err = m - a["r"][:, e][:, None, :]
                for lo, hi, name in ((0, 1, "0to1"), (2, 4, "2to4"), (5, 10 ** 6, "5plus")):
                    sel = off & (seen >= lo) & (seen <= hi)
                    mech[f"esterr_{name}"] = _cmean(err, sel)
                    mech[f"abserr_{name}"] = _cmean(np.abs(err), sel)
                # Equalization-only counts. Under the phase-switch design every pair has L full-feedback audits
                # from the advantage phase, so cumulative counts cannot show differential neglect.
                cq = np.where(off, seen_eq, np.nan)
                for th in (1, 3, 5):
                    mech[f"eq_coverage{th}"] = np.nansum(cq >= th, -1).mean(-1)
                mech["eq_count_sd"] = np.nanstd(cq, -1).mean(-1)
                mech["eq_count_min"] = np.nanmin(cq, -1).mean(-1)
                mech["eq_never"] = np.nansum(cq == 0, -1).mean(-1)
                for lo, hi, name in ((0, 0, "0"), (1, 2, "1to2"), (3, 10 ** 6, "3plus")):
                    sel = off & (seen_eq >= lo) & (seen_eq <= hi)
                    mech[f"eq_share_{name}"] = sel.sum((1, 2)) / (N * (N - 1))
                    mech[f"eq_esterr_{name}"] = _cmean(err, sel)
                    mech[f"eq_abserr_{name}"] = _cmean(np.abs(err), sel)
                if pre_class is not None:
                    chosenW = Ch[:, L + 1:L + E].any(1)                # chosen at least once in W
                    for name, sel in pre_class.items():
                        avg = lambda x: _cmean(x, sel)
                        mech[f"pre_{name}_share"] = sel.sum((1, 2)) / pair.sum((1, 2))
                        mech[f"pre_{name}_errL"] = avg(pre_mL - a["r"][:, L - 1][:, None, :])
                        mech[f"pre_{name}_errE"] = avg(err)
                        mech[f"pre_{name}_eq_audits"] = avg(seen_eq)
                        mech[f"pre_{name}_chosen_W"] = avg(chosenW.astype(float))
                        mech[f"pre_{name}_still_under"] = avg((err < -0.05).astype(float))
    out = world_metrics(cfg, Ch, a["focal"], a["succ"], a["r"], seen_end_eq, with_regret)
    out["estF_L"] = est_F.get(L - 1, np.full(B, np.nan))
    out["estF_E"] = est_F.get(L + E - 1, np.full(B, np.nan))
    # eligibility-normalized selection probability of F by episode: D_F / (N - 1)
    D = Ch.sum(2)
    out["pF_traj"] = D[b, :, a["focal"]] / (N - 1)                 # [B, T]
    out["pF_adv_late"] = out["pF_traj"][:, max(L - 2, 0):L].mean(1)
    out["pF_first_eq"] = out["pF_traj"][:, L]
    out["pF_W"] = out["pF_traj"][:, L + 1:L + E].mean(1)
    if mechanism:
        # resampling of abandoned peers in W: pairs with a 5-episode absence starting in W that are chosen again in W
        Wc = Ch[:, L + 1:L + E]                                     # [B, w, N, N]
        w = Wc.shape[1]
        absent5 = np.zeros((B, N, N), dtype=bool)
        returned = np.zeros((B, N, N), dtype=bool)
        for t in range(w - 5):
            gap = ~Wc[:, t:t + 5].any(1)
            later = Wc[:, t + 5:].any(1)
            newly = gap & ~absent5
            returned |= newly & later
            absent5 |= gap
        off = ~np.eye(N, dtype=bool)[None]
        mech["abandoned_pairs"] = (absent5 & off).sum((1, 2)) / (N * (N - 1))
        mech["resample_rate"] = _cmean(returned.astype(float), absent5 & off)
        out.update(mech)
    if return_choices:
        out["Ch"] = Ch
    return out
