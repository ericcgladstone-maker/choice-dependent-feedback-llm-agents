"""Stage 2 computational regime mapping (spec r2 section 9). No API calls.

Writes per-world arrays (npz) off Drive and summary tables (CSV, JSON) to
analysis/mapping/. Usage:
  PYTHONPATH=src python3 scripts/regime_map.py [--seeds 200] [--core-seeds 1000] [--workers 10]
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from m2m.config import BASE, CELLS, cell
from m2m.fastsim import simulate

OUT = Path(__file__).resolve().parents[1] / "analysis" / "mapping"
RAW = Path.home() / "NonDrive_Scratch" / "M2M_Network_Platform" / "runs" / "stage2_mapping"

POLICIES = {
    "greedy": dict(kind="greedy"),
    "thompson": dict(kind="thompson"),
    "change_h40": dict(kind="change_aware", hazard=1 / 40),
    "change_h20": dict(kind="change_aware", hazard=1 / 20),
    "change_h10": dict(kind="change_aware", hazard=1 / 10),
    "random": dict(kind="random"),
    "oracle": dict(kind="oracle"),
}
CORE_CELLS = ["C1", "C2", "C3", "C4", "C5", "C6", "C1n", "C2n", "C3n", "C4n", "C5n", "C6n",
              "A1", "A4", "I1", "I2", "I3", "I4", "I5", "I6", "P4S", "P4F"]
SWEEP_CELLS = ["C1", "C2", "C3", "C4", "C5", "C6", "C1n", "C4n"]
SWEEP = {
    "N": [8, 12, 20], "k": [1, 2, 3], "r0": [0.60, 0.70, 0.80], "d_adv": [0.10, 0.20, 0.25],
    "L": [2, 4, 8], "E": [6, 12, 18], "P": [12, 16, 24], "d_rev": [0.05, 0.10, 0.15, 0.25],
}


def admissible(base):
    for c in ("C4",):
        try:
            cell(c, base)
        except (ValueError, AssertionError):
            return False
    return base.r0 + base.d_rev <= 0.95 + 1e-9 and base.r0 + base.d_adv <= 0.95 + 1e-9


def job(args):
    point, base_kw, cname, pname, pol, seeds, prior = args
    base = replace(BASE, **base_kw)
    cfg = cell(cname, base, diag="none")
    if pol["kind"] in ("announcement_aware", "announcement_pooled") and not cfg.announce:
        return None
    t = time.time()
    res = simulate(cfg, seeds, pol["kind"], hazard=pol.get("hazard", 1 / 20), prior=prior, with_regret=True)
    return dict(point=point, cell=cname, policy=pname, prior=prior, res={k: v.tolist() for k, v in res.items()},
                secs=time.time() - t)


def mean_se(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))), float(x.std(ddof=1))


def contrasts(R):
    """R: {cell: {metric: array over seeds}} for one point, policy and prior."""
    out = {}
    g = lambda c, m: np.asarray(R[c][m]) if c in R else None
    if all(c in R for c in ("C1", "C2", "C3", "C4", "C5", "C6")):
        tS, tR, tF = g("C4", "G") - g("C1", "G"), g("C5", "G") - g("C2", "G"), g("C6", "G") - g("C3", "G")
        for name, arr in [("tau_S", tS), ("tau_R", tR), ("tau_F", tF), ("psi_SR", tS - tR), ("psi_SF", tS - tF)]:
            out[name] = mean_se(arr)
        out["early_F_C4"] = mean_se(g("C4", "early_F"))
        out["early_F_C5"] = mean_se(g("C5", "early_F"))
        for c in ("C1", "C4", "C5", "C6"):
            for m in ("U", "U_rel", "displaced", "rmst_disp", "regret_V", "H_W", "O_W", "coverage", "persist_W"):
                if m in R[c]:
                    out[f"{m}_{c}"] = mean_se(g(c, m))
        out["hyst_U_C4mC1"] = mean_se(g("C4", "U") - g("C1", "U"))
        out["hyst_disp_C4mC1"] = mean_se(g("C4", "displaced") - g("C1", "displaced"))
    if all(c in R for c in ("C1", "C4", "C1n", "C4n")):
        for m in ("U", "displaced", "F_ret"):
            out[f"rev_abs_{m}_C4"] = mean_se(g("C4", m) - g("C4n", m))
            out[f"eta_{m}"] = mean_se((g("C4", m) - g("C4n", m)) - (g("C1", m) - g("C1n", m)))
    if all(c in R for c in ("A1", "A4", "C1", "C4")):
        out["ann_DiD_G"] = mean_se((g("A4", "G") - g("A1", "G")) - (g("C4", "G") - g("C1", "G")))
    if all(c in R for c in ("I1", "I4", "C1", "C4")):
        out["I4mC4_O_W"] = mean_se(g("I4", "O_W") - g("C4", "O_W"))
        out["I4mC4_H_W"] = mean_se(g("I4", "H_W") - g("C4", "H_W"))
        out["I4mC4_persist"] = mean_se(g("I4", "persist_W") - g("C4", "persist_W"))
        out["I_tauS_minus_tauS"] = mean_se((g("I4", "G") - g("I1", "G")) - (g("C4", "G") - g("C1", "G")))
    if all(c in R for c in ("I4", "I5", "I1", "I2")):
        out["psi_SR_specific"] = mean_se((g("I4", "G") - g("I1", "G")) - (g("I5", "G") - g("I2", "G")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--core-seeds", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = []
    core_seeds = list(range(100000, 100000 + a.core_seeds))
    sweep_seeds = list(range(200000, 200000 + a.seeds))
    # 1. core point, every cell, every policy; priors for the main learners
    pols = dict(POLICIES, ann_aware=dict(kind="announcement_aware", hazard=1 / 20),
                ann_pooled=dict(kind="announcement_pooled", hazard=1 / 20))
    for pname, pol in pols.items():
        for cname in CORE_CELLS:
            jobs.append(("core", {}, cname, pname, pol, core_seeds, "uniform"))
    for pname in ("greedy", "thompson", "change_h20"):
        for cname in SWEEP_CELLS:
            jobs.append(("core_beta22", {}, cname, pname, POLICIES[pname], core_seeds, "beta22"))
    # 2. one-at-a-time sweep around the core point
    for par, vals in SWEEP.items():
        for v in vals:
            if getattr(BASE, par) == v:
                continue
            kw = {par: v}
            if not admissible(replace(BASE, **kw)):
                continue
            for pname in ("greedy", "thompson", "change_h20"):
                for cname in SWEEP_CELLS:
                    jobs.append((f"{par}={v}", kw, cname, pname, POLICIES[pname], sweep_seeds, "uniform"))
    # 3. reversal gap by history (Program C curve), full grid
    for v in SWEEP["d_rev"]:
        for pname in ("greedy", "thompson", "change_h20"):
            for cname in ("C1", "C4", "C1n", "C4n"):
                jobs.append((f"drev_curve={v}", {"d_rev": v}, cname, pname, POLICIES[pname], sweep_seeds, "uniform"))
    t0 = time.time()
    print(f"{len(jobs)} jobs", flush=True)
    results = []
    with Pool(a.workers) as pool:
        for n, r in enumerate(pool.imap_unordered(job, jobs, chunksize=2)):
            if r is not None:
                results.append(r)
            if n % 50 == 0:
                print(f"{n}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    # raw arrays off Drive
    np.savez_compressed(RAW / "mapping_raw.npz", results=np.array(json.dumps(results), dtype=object))
    # summaries
    groups = {}
    for r in results:
        groups.setdefault((r["point"], r["policy"], r["prior"]), {})[r["cell"]] = r["res"]
    rows = []
    for (point, pol, prior), R in sorted(groups.items()):
        for name, (m, se, sd) in contrasts(R).items():
            rows.append(dict(point=point, policy=pol, prior=prior, estimand=name, mean=m, se=se, sd=sd,
                             n=len(next(iter(R.values()))["G"])))
    with open(OUT / "mapping_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = dict(core_seeds=[core_seeds[0], core_seeds[-1]], sweep_seeds=[sweep_seeds[0], sweep_seeds[-1]],
                base=BASE.to_dict(), sweep=SWEEP, policies={k: v for k, v in pols.items()},
                n_jobs=len(jobs), seconds=time.time() - t0)
    (OUT / "mapping_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"done in {time.time() - t0:.0f}s, {len(rows)} summary rows")


if __name__ == "__main__":
    main()
