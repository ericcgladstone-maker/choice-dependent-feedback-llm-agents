"""Stage 2, second mapping (spec r3 section 9). Fresh seeds, phase-switch design primary. No API calls.

Steps
  A. Candidate grid, phase-switch (W cells) and inception (C cells): L in {4, 8}, k in {2, 3},
     d_adv in {0.20, 0.25}, E in {8, 12}; N = 12, r0 = 0.70, P = 16, d_rev = 0.15. 400 seeds.
  B. Selection rule, fixed in this file before any fresh seed was run:
     1. manipulation: under the phase-switch design, the advantage-minus-placebo difference in F's
        eligibility-normalized selection probability at the first equalization episode is at least
        0.10 for Thompson, the learner with the weakest response;
     2. discrimination: for Thompson and change-aware (h = 1/20), the seeds needed for a 95% interval
        of half-width |psi_SR| / 2, n = (1.96 SD / (|psi_SR| / 2))^2, are at most 60;
     3. discovery: change-aware displaces F with S within P in at least 60% of W4 worlds;
     4. among points meeting 1 to 3, prefer k = 2, then the smallest T, then the largest
        minimum |psi_SR| / SD over the two exploring learners.
     If no point qualifies, the point with the largest minimum |psi_SR| / SD is reported and flagged.
  C. Selected point, 1,000 fresh seeds: every phase-switch cell, the inception cells (formation), all
     reference policies, announcement-aware policies in announced and unannounced cells, mechanism outcomes.
  D. Prior location and precision at the selected point, phase-switch, shocks +0.15 and -0.15, 400 seeds.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from m2m.config import BASE, cell
from m2m.fastsim import simulate

OUT = Path(__file__).resolve().parents[1] / "analysis" / "mapping_v2"
RAW = Path.home() / "NonDrive_Scratch" / "M2M_Network_Platform" / "runs" / "stage2_mapping_v2"
SEEDS_A = list(range(600000, 600400))
SEEDS_C = list(range(700000, 701000))
SEEDS_D = list(range(800000, 800400))
POL = {"greedy": ("greedy", 1 / 20), "thompson": ("thompson", 1 / 20), "change_h20": ("change_aware", 1 / 20),
       "change_h40": ("change_aware", 1 / 40), "change_h10": ("change_aware", 1 / 10), "random": ("random", 1 / 20),
       "oracle": ("oracle", 1 / 20), "ann_aware": ("announcement_aware", 1 / 20),
       "ann_pooled": ("announcement_pooled", 1 / 20)}
SIX = ["1", "2", "3", "4", "5", "6"]
SCALARS = ("G", "early_F", "H_W", "O_W", "U", "U_rel", "F_ret", "displaced", "rmst_disp", "disp_confirm",
           "persist_W", "coverage", "regret_V", "estF_L", "estF_E", "pF_adv_late", "pF_first_eq", "pF_W")


def run(args):
    tag, base_kw, cname, pname, seeds, prior, mech = args
    kind, h = POL[pname]
    cfg = cell(cname, replace(BASE, **base_kw), diag="none")
    r = simulate(cfg, seeds, kind, hazard=h, prior=prior, with_regret=mech, mechanism=mech)
    keep = {k: v for k, v in r.items() if k != "pF_traj"}
    keep["pF_traj_mean"] = r["pF_traj"].mean(0)
    return tag, json.dumps(base_kw, sort_keys=True), cname, pname, prior, {k: np.asarray(v).tolist() for k, v in keep.items()}


def collect(results):
    D = {}
    for tag, kw, c, p, prior, res in results:
        D.setdefault((tag, kw, p, prior), {})[c] = {k: np.asarray(v) for k, v in res.items()}
    return D


def psi(R, pre):
    G = lambda x: R[pre + x]["G"]
    tS, tR, tF = G("4") - G("1"), G("5") - G("2"), G("6") - G("3")
    return dict(tau_S=tS, tau_R=tR, tau_F=tF, psi_SR=tS - tR, psi_SF=tS - tF)


def ms(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(len(x))), "sd": float(x.std(ddof=1)), "n": len(x)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)

    # ---- A
    grid = [dict(L=L, k=k, d_adv=d, E=E) for L in (4, 8) for k in (2, 3) for d in (0.20, 0.25) for E in (8, 12)]
    jobs = [("A", kw, pre + x, p, SEEDS_A, "uniform", False)
            for kw in grid for pre in ("W", "C") for x in SIX for p in ("greedy", "thompson", "change_h20")]
    log(f"A: {len(jobs)} simulations")
    with Pool(a.workers) as pool:
        resA = pool.map(run, jobs, chunksize=2)
    DA = collect(resA)
    tableA = []
    for kw in grid:
        k = json.dumps(kw, sort_keys=True)
        row = {"point": kw, "T": kw["L"] + kw["E"] + 16}
        for design, pre in (("switch", "W"), ("inception", "C")):
            for p in ("greedy", "thompson", "change_h20"):
                R = DA[("A", k, p, "uniform")]
                c = {n: ms(v) for n, v in psi(R, pre).items()}
                man = R[pre + "4"]["pF_first_eq"] - R[pre + "1"]["pF_first_eq"]
                c["manip_first_eq"] = ms(man)
                c["manip_adv_late"] = ms(R[pre + "4"]["pF_adv_late"] - R[pre + "1"]["pF_adv_late"])
                c["displaced_4"] = ms(R[pre + "4"]["displaced"])
                ps = c["psi_SR"]
                c["seeds_half_psi"] = float("inf") if ps["mean"] == 0 else (1.96 * ps["sd"] / (abs(ps["mean"]) / 2)) ** 2
                c["psi_over_sd"] = abs(ps["mean"]) / ps["sd"] if ps["sd"] else 0.0
                row[f"{design}:{p}"] = c
        tableA.append(row)
    (OUT / "A_candidate_grid.json").write_text(json.dumps(tableA, indent=1))

    # ---- B
    def ok(row):
        th, ch = row["switch:thompson"], row["switch:change_h20"]
        return (th["manip_first_eq"]["mean"] >= 0.10 and th["seeds_half_psi"] <= 60 and ch["seeds_half_psi"] <= 60
                and ch["displaced_4"]["mean"] >= 0.60)
    score = lambda row: min(row["switch:thompson"]["psi_over_sd"], row["switch:change_h20"]["psi_over_sd"])
    qual = [r for r in tableA if ok(r)]
    if qual:
        sel = sorted(qual, key=lambda r: (r["point"]["k"] != 2, r["T"], -score(r)))[0]
        flagged = False
    else:
        sel = max(tableA, key=score)
        flagged = True
    selection = {"selected": sel["point"], "qualifying": [r["point"] for r in qual], "flagged_no_qualifier": flagged}
    (OUT / "B_selection.json").write_text(json.dumps(selection, indent=1))
    log(f"B: selected {sel['point']} (qualifying {len(qual)}, flagged {flagged})")
    kw_sel = sel["point"]

    # ---- C
    cellsW = ["W" + x for x in SIX] + ["W" + x + "n" for x in SIX] + ["WA1", "WA4"] + \
             ["WI" + x for x in SIX] + ["WP4S", "WP4F"]
    cellsC = ["C" + x for x in SIX] + ["C1n", "C4n", "A1", "A4"]
    jobs = [("C", kw_sel, c, p, SEEDS_C, "uniform", True) for c in cellsW + cellsC for p in POL]
    log(f"C: {len(jobs)} simulations")
    with Pool(a.workers) as pool:
        resC = pool.map(run, jobs, chunksize=1)
    np.savez_compressed(RAW / "C_raw.npz", results=np.array(json.dumps(resC), dtype=object))
    DC = collect(resC)
    k = json.dumps(kw_sel, sort_keys=True)
    summ = {}
    for p in POL:
        R = DC[("C", k, p, "uniform")]
        out = {}
        for design, pre in (("switch", "W"), ("inception", "C")):
            out[design] = {n: ms(v) for n, v in psi(R, pre).items()}
            out[design]["manip_first_eq"] = ms(R[pre + "4"]["pF_first_eq"] - R[pre + "1"]["pF_first_eq"])
            out[design]["traj_adv_minus_placebo"] = {f: (R[pre + "4"]["pF_traj_mean"] - R[pre + "1"]["pF_traj_mean"]).tolist()
                                                     for f in ["S"]}
            for reg, x in (("S", "4"), ("R", "5"), ("F", "6")):
                out[design][f"traj_{reg}"] = (R[pre + x]["pF_traj_mean"] - R[pre + str(int(x) - 3)]["pF_traj_mean"]).tolist()
        W = lambda c, m: R[c][m]
        # mechanism outcomes, phase-switch placebo cells: S minus R, S minus F
        mechs = ["coverage1", "coverage3", "coverage5", "audit_count_sd", "audit_count_min", "since_last_obs",
                 "resample_rate", "abandoned_pairs", "esterr_0to1", "abserr_0to1", "esterr_2to4", "abserr_2to4",
                 "esterr_5plus", "abserr_5plus", "H_W", "O_W", "persist_W"]
        out["mechanism_placebo"] = {m: {"S": float(W("W1", m).mean()), "R": float(W("W2", m).mean()),
                                        "F": float(W("W3", m).mean()), "S_minus_R": ms(W("W1", m) - W("W2", m))}
                                    for m in mechs}
        fm = ["favorable_share_L", "gapF_L", "gapF_E", "corrective_audits_fav", "gapF_E_fav", "errF_E_fav"]
        out["formation_maintenance"] = {d: {m: {reg: float(R[pre + x][m].mean()) for reg, x in (("S", "4"), ("R", "5"), ("F", "6"))}
                                            for m in fm} for d, pre in (("switch", "W"), ("inception", "C"))}
        # reversal and history
        out["reversal"] = {m: {"W4": float(W("W4", m).mean()), "W1": float(W("W1", m).mean()),
                               "W4_minus_W1": ms(W("W4", m) - W("W1", m))}
                           for m in ("displaced", "rmst_disp", "disp_confirm", "U", "U_rel", "regret_V")}
        out["eta"] = {m: ms((W("W4", m) - W("W4n", m)) - (W("W1", m) - W("W1n", m))) for m in ("U", "displaced", "F_ret")}
        out["announcement"] = {"A4_minus_A1_switch": ms(W("WA4", "G") - W("WA1", "G")),
                               "C4_minus_C1_switch": ms(W("W4", "G") - W("W1", "G")),
                               "DiD_switch": ms((W("WA4", "G") - W("WA1", "G")) - (W("W4", "G") - W("W1", "G"))),
                               "DiD_inception": ms((W("A4", "G") - W("A1", "G")) - (W("C4", "G") - W("C1", "G")))}
        out["shared_vs_specific"] = {m: ms(W("WI4", m) - W("W4", m)) for m in ("O_W", "H_W", "persist_W", "G")}
        out["psi_SR_specific"] = ms((W("WI4", "G") - W("WI1", "G")) - (W("WI5", "G") - W("WI2", "G")))
        summ[p] = out
    (OUT / "C_selected_point.json").write_text(json.dumps({"point": kw_sel, "seeds": [SEEDS_C[0], SEEDS_C[-1]],
                                                          "by_policy": summ}, indent=1))
    log("C done")

    # ---- D
    priors = [f"beta:{m}:{c}" for m in (0.65, 0.70, 0.75, 0.80) for c in (2, 8, 32)]
    jobs = [("D", dict(kw_sel, d_adv=s), "W" + x, p, SEEDS_D, pr, False)
            for pr in priors for s in (0.15, -0.15) for x in SIX for p in ("greedy", "thompson", "change_h20")]
    log(f"D: {len(jobs)} simulations")
    with Pool(a.workers) as pool:
        resD = pool.map(run, jobs, chunksize=2)
    DD = collect(resD)
    tabD = []
    for pr in priors:
        for s in (0.15, -0.15):
            kk = json.dumps(dict(kw_sel, d_adv=s), sort_keys=True)
            row = {"prior": pr, "shock": s}
            for p in ("greedy", "thompson", "change_h20"):
                R = DD[("D", kk, p, pr)]
                row[p] = {n: ms(v) for n, v in psi(R, "W").items()}
                row[p]["manip_first_eq"] = ms(R["W4"]["pF_first_eq"] - R["W1"]["pF_first_eq"])
            tabD.append(row)
    (OUT / "D_prior_map.json").write_text(json.dumps(tabD, indent=1))
    meta = {"seeds": {"A": [SEEDS_A[0], SEEDS_A[-1]], "C": [SEEDS_C[0], SEEDS_C[-1]], "D": [SEEDS_D[0], SEEDS_D[-1]]},
            "base": BASE.to_dict(), "selected": kw_sel, "seconds": time.time() - t0}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    log("done")


if __name__ == "__main__":
    main()
