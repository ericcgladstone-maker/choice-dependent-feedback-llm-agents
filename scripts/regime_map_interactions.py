"""Stage 2 follow-up: interactions among the parameters that raised psi_SR in the one-at-a-time sweep.
No API calls. Writes analysis/mapping/interactions.csv."""
import csv, itertools, time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from m2m.config import BASE, cell
from m2m.fastsim import simulate

OUT = Path(__file__).resolve().parents[1] / "analysis" / "mapping"
SEEDS = list(range(300000, 300400))
GRID = dict(L=[4, 8], k=[1, 2, 3], d_adv=[0.20, 0.25], E=[6, 12])
POLS = {"greedy": ("greedy", 0), "thompson": ("thompson", 0), "change_h20": ("change_aware", 1 / 20)}

def job(a):
    kw, pname = a
    kind, h = POLS[pname]
    G, early, cov = {}, None, {}
    for c in ("C1", "C2", "C3", "C4", "C5", "C6"):
        r = simulate(cell(c, replace(BASE, **kw), diag="none"), SEEDS, kind, hazard=h or 1 / 20, with_regret=False)
        G[c] = r["G"]; cov[c] = r["coverage"]
        if c == "C4":
            early = r["early_F"].mean()
    psi = (G["C4"] - G["C1"]) - (G["C5"] - G["C2"])
    psf = (G["C4"] - G["C1"]) - (G["C6"] - G["C3"])
    return dict(**kw, policy=pname, early_F=early, tau_S=(G["C4"] - G["C1"]).mean(), tau_R=(G["C5"] - G["C2"]).mean(),
                tau_F=(G["C6"] - G["C3"]).mean(), psi_SR=psi.mean(), psi_SR_se=psi.std(ddof=1) / np.sqrt(len(SEEDS)),
                psi_SR_sd=psi.std(ddof=1), psi_SF=psf.mean(), cov_S_minus_R_placebo=(cov["C1"] - cov["C2"]).mean())

if __name__ == "__main__":
    pts = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    jobs = [(p, pol) for p in pts for pol in POLS]
    t = time.time()
    with Pool(10) as pool:
        rows = pool.map(job, jobs)
    with open(OUT / "interactions.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in sorted(rows, key=lambda r: -r["psi_SR"])[:12]:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print("thompson/change max psi:", max(r["psi_SR"] for r in rows if r["policy"] != "greedy"),
          "min:", min(r["psi_SR"] for r in rows if r["policy"] != "greedy"), f"{time.time()-t:.0f}s")
