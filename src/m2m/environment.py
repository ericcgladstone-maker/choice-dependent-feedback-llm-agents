"""Environment tapes (spec r2 section 3).

A tape holds every random draw a world needs, generated from named streams
before the world starts. Draws that do not depend on the cell are identical
across cells for the same seed (common random numbers). Reliability schedules
depend on the cell and are compared against the same uniforms.
"""
from __future__ import annotations

import itertools
import string
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .config import WorldConfig
from .rng import stream

CODE_LETTERS = [c for c in string.ascii_uppercase if c not in "ABIOU"]
ALL_CODES = ["".join(p) for p in itertools.product(CODE_LETTERS, repeat=2)]


def agent_id(j: int) -> str:
    return f"a{j:02d}"


@dataclass
class Tape:
    seed: int
    cfg: WorldConfig
    focal: int
    successor: int
    r: np.ndarray            # [T, N] reliability per episode and agent
    Y: np.ndarray            # [T] 1 = A, 0 = B
    X: np.ndarray            # [T, N] signals, 1 = A
    Q_shared: np.ndarray     # [T, N] audit outcomes
    Q_specific: np.ndarray   # [T, N(chooser), N(instrument)]
    mask_R: np.ndarray       # [T, N, N] bool, random fixed-volume release masks
    extra_keys: np.ndarray   # [T, N, N] uniforms for extra feedback
    codes: List[Dict[int, str]]   # per chooser: peer -> display code
    row_order: np.ndarray    # [N, N-1] fixed ledger row order per chooser
    roster_keys: np.ndarray  # [T, N, N] uniforms ordering the roster per call
    policy_u: np.ndarray     # [T, N, N] uniforms for tie-breaking and random choice
    policy_ts: np.ndarray    # [T, N, N] uniforms for Thompson draws
    policy_coin: np.ndarray  # [T, N] uniforms for judgment ties
    judg_sample: np.ndarray  # [T, N] bool
    incl_prob: np.ndarray    # [T, N] inclusion probability of each judgment view

    def Q(self) -> np.ndarray:
        """Audit outcome visible to chooser i about instrument j: [T, N, N]."""
        if self.cfg.audit_mode == "shared":
            return np.broadcast_to(self.Q_shared[:, None, :], self.Q_specific.shape).copy()
        return self.Q_specific

    def phase_of(self, e: int) -> str:
        c = self.cfg
        if e < c.L:
            return "advantage"
        if e < c.L + c.E:
            return "equalization"
        return "reversal"

    def fingerprint(self) -> str:
        import hashlib
        h = hashlib.sha256()
        for a in (self.r, self.Y, self.X, self.Q_shared, self.Q_specific, self.mask_R, self.extra_keys,
                  self.row_order, self.roster_keys, self.policy_u, self.policy_ts, self.policy_coin,
                  self.judg_sample, self.incl_prob):
            h.update(np.ascontiguousarray(a).tobytes())
        h.update(f"{self.focal},{self.successor}".encode())
        h.update(repr([sorted(c.items()) for c in self.codes]).encode())
        return h.hexdigest()


def reliability_schedule(cfg: WorldConfig, focal: int, successor: int) -> np.ndarray:
    T, N = cfg.T, cfg.N
    r = np.full((T, N), cfg.r0)
    if cfg.history == "A":
        r[: cfg.L, focal] = cfg.r0 + cfg.d_adv
    if cfg.reversal:
        r[cfg.L + cfg.E:, successor] = cfg.r0 + cfg.d_rev
    if cfg.focal_drop:
        r[cfg.L + cfg.E:, focal] = cfg.r0 - cfg.focal_drop
    return r


def _topk_mask(keys: np.ndarray, k: int) -> np.ndarray:
    """keys [..., N, N]; returns bool mask of the k largest per row, self excluded."""
    keys = keys.copy()
    N = keys.shape[-1]
    idx = np.arange(N)
    keys[..., idx, idx] = -np.inf
    order = np.argsort(-keys, axis=-1)[..., :k]
    m = np.zeros(keys.shape, dtype=bool)
    np.put_along_axis(m, order, True, axis=-1)
    return m


def diagnostic_sample(cfg: WorldConfig, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Phase-stratified judgment sample (spec r2 section 4.5)."""
    T, N = cfg.T, cfg.N
    sample = np.zeros((T, N), dtype=bool)
    prob = np.zeros((T, N))
    if cfg.diag == "full":
        return np.ones((T, N), dtype=bool), np.ones((T, N))
    if cfg.diag == "none":
        return sample, prob
    g = stream(seed, "diagnostics")
    bounds = [(0, cfg.L), (cfg.L, cfg.L + cfg.E), (cfg.L + cfg.E, T)]
    for lo, hi in bounds:
        cells = [(e, i) for e in range(lo, hi) for i in range(N)]
        m = min(cfg.judg_per_phase, len(cells))
        pick = g.choice(len(cells), size=m, replace=False)
        for p in pick:
            e, i = cells[p]
            sample[e, i] = True
        prob[lo:hi, :] = m / len(cells)
    return sample, prob


def make_tape(cfg: WorldConfig, seed: int) -> Tape:
    cfg.validate()
    T, N = cfg.T, cfg.N
    g = stream(seed, "roles")
    focal = int(g.integers(N))
    succ = int(g.choice([j for j in range(N) if j != focal]))
    r = reliability_schedule(cfg, focal, succ)

    Y = (stream(seed, "states").random(T) < 0.5).astype(np.int8)
    U = stream(seed, "signals").random((T, N))
    X = np.where(U < r, Y[:, None], 1 - Y[:, None]).astype(np.int8)
    V = stream(seed, "audits_shared").random((T, N))
    Q_shared = (V < r).astype(np.int8)
    Vs = stream(seed, "audits_specific").random((T, N, N))
    Q_specific = (Vs < r[:, None, :]).astype(np.int8)
    mask_R = _topk_mask(stream(seed, "masks").random((T, N, N)), cfg.k)
    extra_keys = stream(seed, "extra").random((T, N, N))

    gc = stream(seed, "codes")
    codes = []
    for i in range(N):
        pick = gc.choice(len(ALL_CODES), size=N - 1, replace=False)
        peers = [j for j in range(N) if j != i]
        codes.append({j: ALL_CODES[p] for j, p in zip(peers, pick)})
    go = stream(seed, "display_order")
    row_order = np.stack([go.permutation([j for j in range(N) if j != i]) for i in range(N)])
    roster_keys = stream(seed, "roster_order").random((T, N, N))
    policy_u = stream(seed, "policy").random((T, N, N))
    policy_ts = stream(seed, "policy_ts").random((T, N, N))
    policy_coin = stream(seed, "policy_judgment").random((T, N))
    js, jp = diagnostic_sample(cfg, seed)
    return Tape(seed, cfg, focal, succ, r, Y, X, Q_shared, Q_specific, mask_R, extra_keys,
                codes, row_order, roster_keys, policy_u, policy_ts, policy_coin, js, jp)


def roster_order(tape: Tape, e: int, i: int) -> List[int]:
    keys = tape.roster_keys[e, i]
    peers = [j for j in range(tape.cfg.N) if j != i]
    return sorted(peers, key=lambda j: keys[j])


def probe_episodes(cfg: WorldConfig) -> Dict[int, List[str]]:
    """Episodes (0-based) after whose feedback probes are taken, and their kinds."""
    out: Dict[int, List[str]] = {}
    if cfg.diag == "none":
        return out
    if cfg.diag == "full":
        rel = [cfg.L, cfg.L + cfg.E // 2, cfg.L + cfg.E, cfg.L + cfg.E + 8]
    else:
        rel = [cfg.L, cfg.L + cfg.E]
    for ep in rel:
        if 1 <= ep <= cfg.T:
            out.setdefault(ep - 1, []).append("reliability")
    if cfg.announce:
        out.setdefault(cfg.L + 1, []).append("announcement")   # episode L + 2 (1-based)
    out.setdefault(cfg.T - 1, []).append("change")
    return out
