"""Audit release masks and popularity displays (spec r2 section 5, 6.4).

All functions are vectorized over a leading batch axis so that the event-logged
engine (batch 1) and the mapping simulator (batch B) use the same rule.
"""
from __future__ import annotations

import numpy as np

from .config import WorldConfig


def release_mask(cfg: WorldConfig, chosen: np.ndarray, mask_R: np.ndarray,
                 extra_keys: np.ndarray, seen_counts: np.ndarray, e: int) -> np.ndarray:
    """Which audits are released to each chooser after an episode.

    chosen, mask_R, extra_keys, seen_counts: [B, N, N] (chooser, instrument).
    Returns bool [B, N, N]. The diagonal (own audit) is always released.
    """
    B, N, _ = chosen.shape
    eye = np.eye(N, dtype=bool)[None]
    regime = cfg.regime_at(e)
    if regime == "S":
        rel = chosen.copy()
    elif regime == "R":
        rel = mask_R.copy()
    else:
        rel = np.broadcast_to(~eye, chosen.shape).copy()
    if cfg.extra_m and regime == "S":
        cand = ~chosen & ~eye
        if cfg.extra_mode == "random":
            key = np.where(cand, extra_keys, -np.inf)
        else:
            # fewest audits seen by this chooser first, ties broken by the extra stream
            key = np.where(cand, -seen_counts + 0.5 * extra_keys, -np.inf)
        order = np.argsort(-key, axis=-1)[..., : cfg.extra_m]
        add = np.zeros_like(rel)
        np.put_along_axis(add, order, True, axis=-1)
        rel |= add & cand
    rel |= eye
    return rel


def popularity(chosen_prev: np.ndarray) -> np.ndarray:
    """Lagged counts shown to chooser i: others' selections of j in the previous episode.

    chosen_prev [B, N, N]. Returns int [B, N, N] (chooser, peer), excluding i's own selection.
    """
    D = chosen_prev.sum(axis=1, keepdims=True)   # [B, 1, N]
    return (D - chosen_prev).astype(int)
