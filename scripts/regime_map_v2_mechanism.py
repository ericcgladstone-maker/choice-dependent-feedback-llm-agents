"""Supplement to regime_map_v2.py, step C. Mechanism outcomes recomputed with equalization-only audit counts
(the cumulative counts in C_selected_point.json include the common full-feedback advantage phase under the
phase-switch design and are therefore uninformative about neglect). Same 1,000 seeds as step C, no regret."""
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
POL = {"greedy": ("greedy", 1 / 20), "thompson": ("thompson", 1 / 20), "change_h20": ("change_aware", 1 / 20),
       "random": ("random", 1 / 20)}
KEYS = ["eq_coverage1", "eq_coverage3", "eq_coverage5", "eq_count_sd", "eq_count_min", "eq_never",
        "eq_share_0", "eq_share_1to2", "eq_share_3plus", "eq_esterr_0", "eq_abserr_0", "eq_esterr_1to2",
        "eq_abserr_1to2", "eq_esterr_3plus", "eq_abserr_3plus", "since_last_obs", "resample_rate",
        "abandoned_pairs", "corrective_audits_fav", "gapF_E_fav", "errF_E_fav", "estF_E", "H_W", "O_W"]


def run(a):
    c, p = a
    kind, h = POL[p]
    r = simulate(cell(c, replace(BASE, **SEL), diag="none"), SEEDS_C, kind, hazard=h, with_regret=False, mechanism=True)
    return c, p, {k: r[k].tolist() for k in KEYS}


if __name__ == "__main__":
    cells = ["W1", "W2", "W3", "W4", "W5", "W6", "C1", "C2", "C3", "C4", "C5", "C6"]
    with Pool(10) as pool:
        res = pool.map(run, [(c, p) for c in cells for p in POL])
    R = {(c, p): {k: np.array(v) for k, v in d.items()} for c, p, d in res}
    ms = lambda x: {"mean": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(len(x)))}
    out = {}
    for p in POL:
        out[p] = {}
        for pre in ("W", "C"):
            for k in KEYS:
                out[p][f"{pre}:{k}"] = {reg: float(R[(pre + x, p)][k].mean()) for reg, x in
                                        (("S1", "1"), ("R1", "2"), ("F1", "3"), ("S4", "4"), ("R4", "5"), ("F4", "6"))}
                out[p][f"{pre}:{k}"]["S1_minus_R1"] = ms(R[(pre + "1", p)][k] - R[(pre + "2", p)][k])
                out[p][f"{pre}:{k}"]["S4_minus_R4"] = ms(R[(pre + "4", p)][k] - R[(pre + "5", p)][k])
    (OUT / "C2_mechanism_eq_counts.json").write_text(json.dumps({"point": SEL, "seeds": [SEEDS_C[0], SEEDS_C[-1]],
                                                                 "by_policy": out}, indent=1))
    print("done")
