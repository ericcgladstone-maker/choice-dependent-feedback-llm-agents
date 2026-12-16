"""r3 amendments, no-cost analyses on the step C seeds of the second mapping (700000-700999), selected point.

1. Mechanism outcomes recomputed with conditional means that are NaN, not 0, for worlds where the conditioning
   class is empty (aggregated with nanmean, with the number of contributing worlds). Supersedes the conditional
   entries of C2_mechanism_eq_counts.json, which is kept unchanged for provenance.
2. Pre-switch peer reanalysis (amendment A4): chooser-peer pairs classified by estimate error at the end of the
   common formation phase, before the regimes diverge; later belief correction, audits and resampling compared
   across randomized regimes.
Outputs: analysis/mapping_v2/C2b_mechanism_conditional.json, C4_preswitch_peers.json.
"""
from __future__ import annotations

import json
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from m2m.config import BASE, cell
from m2m.fastsim import simulate

OUT = Path(__file__).resolve().parents[1] / "analysis" / "mapping_v2"
SEL = json.loads((OUT / "B_selection.json").read_text())["selected"]
SEEDS_C = list(range(700000, 701000))
POL = {"greedy": ("greedy", 1 / 20), "thompson": ("thompson", 1 / 20), "change_h20": ("change_aware", 1 / 20)}
COND = ["eq_esterr_0", "eq_abserr_0", "eq_esterr_1to2", "eq_abserr_1to2", "eq_esterr_3plus", "eq_abserr_3plus",
        "corrective_audits_fav", "gapF_E_fav", "errF_E_fav", "resample_rate"]
PRE = [f"pre_{c}_{m}" for c in ("under", "near", "over")
       for m in ("share", "errL", "errE", "eq_audits", "chosen_W", "still_under")]
CELLS = ["W1", "W2", "W3", "W4", "W5", "W6"]
REG = {"W1": "S1", "W2": "R1", "W3": "F1", "W4": "S4", "W5": "R4", "W6": "F4"}


def run(a):
    c, p = a
    kind, h = POL[p]
    r = simulate(cell(c, replace(BASE, **SEL), diag="none"), SEEDS_C, kind, hazard=h, with_regret=False, mechanism=True)
    return c, p, {k: r[k].tolist() for k in COND + PRE}


def summarize(R, keys):
    out = {}
    for p in POL:
        out[p] = {}
        for k in keys:
            row = {}
            for c in CELLS:
                x = np.array(R[(c, p)][k], dtype=float)
                row[REG[c]] = {"mean": float(np.nanmean(x)), "worlds": int(np.isfinite(x).sum())}
            for a_, b_, name in (("W1", "W2", "S1_minus_R1"), ("W4", "W5", "S4_minus_R4"), ("W4", "W6", "S4_minus_F4"),
                                 ("W5", "W6", "R4_minus_F4")):
                d = np.array(R[(a_, p)][k], dtype=float) - np.array(R[(b_, p)][k], dtype=float)
                d = d[np.isfinite(d)]
                row[name] = {"mean": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d))), "worlds": len(d)}
            out[p][k] = row
    return out


if __name__ == "__main__":
    with Pool(10) as pool:
        res = pool.map(run, [(c, p) for c in CELLS for p in POL])
    R = {(c, p): d for c, p, d in res}
    meta = {"point": SEL, "seeds": [SEEDS_C[0], SEEDS_C[-1]], "design": "phase-switch (W cells)",
            "note": "paired differences use worlds where both cells have a defined value"}
    (OUT / "C2b_mechanism_conditional.json").write_text(json.dumps(dict(meta, by_policy=summarize(R, COND)), indent=1))
    (OUT / "C4_preswitch_peers.json").write_text(json.dumps(dict(meta, classes={
        "under": "estimate at end of formation below the peer's reliability by more than 0.05",
        "near": "within 0.05", "over": "above by more than 0.05",
        "pairs": "chooser-peer pairs, peers other than F and the chooser"}, by_policy=summarize(R, PRE)), indent=1))
    print("done")
