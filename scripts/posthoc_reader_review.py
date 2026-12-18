"""Post hoc analyses prompted by independent readers of the manuscript (decision log 10.101). No model calls.

These analyses were designed after the main results and after reader review. They are exploratory and descriptive.
Their questions and decision criteria are fixed in this docstring before any run.

A. Prior-family map of the reference learners on Haiku's 157 evaluation seeds, cumulative-display cells W1, W2, W4,
   W5. Learners: greedy, Thompson, change-aware (h = 1/20). Priors: Beta on the rescaled support with mean
   m in {0.70, 0.75, 0.80} and concentration c in {2, 5, 10, 20, 50}; beta:0.75:2 is the uniform prior.
   Question: does any learner in this family that matches Haiku's level of reliance on F in the advantage cells
   produce an interaction psi_SR inside Haiku's look-adjusted interval?
   Match criterion, fixed here: |G_W4 - 0.178| <= 0.03 and |G_W5 - 0.176| <= 0.03 (Haiku, cumulative display).
   Inside criterion: learner psi_SR >= -0.0049, the lower bound of Haiku's look-adjusted interval.
   Regression check: the uniform-prior values must reproduce the recorded learner psi_SR (Table S2.1):
   greedy -0.0151, Thompson -0.0235, change-aware h = 1/20 -0.0168, to four decimals.

B. Boundary-reset learner. The announcement-aware learner resets every posterior to the prior at round 9 when the
   world's configuration carries an announcement. It is run on the core cells with announce=True, which changes no
   tape (checked), so that it discards all formation evidence at the boundary the segmented display marks.
   Expected by construction: psi_SR = 0 on every seed.

C. Haiku event logs, core cells, standard reply format, both displays.
   C1. Inertia: per world, the share of analysts other than F who consulted F in every round 10 to 20.
   C2. Post-switch sample size under random feedback. Under R the peers whose checks are released are drawn at
       random, so the number of post-switch checks an analyst holds on a peer is assigned independently of its
       choices. For rounds 10 to 20 and peers other than F, the probability that the analyst consulted the peer,
       by the peer's post-switch record as the segmented display prints it: 0 of 0, all correct with 1, 2 or 3 or
       more checks, and any incorrect. A chooser that compares post-switch proportions without regard to how many
       checks they rest on would treat 1 of 1 and 3 of 3 alike. Reported for both displays.
   Seeds are the unit. Intervals are 95% percentile bootstrap over seeds, 10,000 resamples, seed 20261217.

Usage: PYTHONPATH=src python3 scripts/posthoc_reader_review.py OUT_DIR
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from m2m.config import WorldConfig, cell
from m2m.environment import make_tape
from m2m.fastsim import simulate

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "data" / "event_logs" / "claude-haiku-5-5"
RNG = np.random.default_rng(20261217)
B = 10000


def boot(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    idx = RNG.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return {"mean": float(x.mean()), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5)),
            "n": int(len(x))}


def seeds():
    s = sorted(int(d.name.split("-")[1]) for d in LOGS.iterdir() if d.name.startswith("seed-"))
    assert len(s) == 157, len(s)
    return s


def learner_G(kind, prior, h, S, announce=False):
    G = {}
    for c in ("W1", "W2", "W4", "W5"):
        cfg = cell(c)
        if announce:
            cfg = replace(cfg, announce=True)
        G[c] = np.asarray(simulate(cfg, S, kind, hazard=h, prior=prior, with_regret=False)["G"])
    psi = (G["W4"] - G["W1"]) - (G["W5"] - G["W2"])
    return G, psi


def part_a(S):
    out = {"regression": {}, "grid": []}
    rec = {"greedy": -0.0151, "thompson": -0.0235, "change_aware": -0.0168}
    for kind, h in (("greedy", 1 / 20), ("thompson", 1 / 20), ("change_aware", 1 / 20)):
        _, psi = learner_G(kind, "uniform", h, S)
        v = round(float(psi.mean()), 4)
        out["regression"][kind] = {"recomputed": v, "recorded": rec[kind], "match": v == rec[kind]}
        assert v == rec[kind], (kind, v)
    for kind, h in (("greedy", 1 / 20), ("thompson", 1 / 20), ("change_aware", 1 / 20)):
        for m in (0.70, 0.75, 0.80):
            for c in (2, 5, 10, 20, 50):
                prior = f"beta:{m:.2f}:{c}"
                G, psi = learner_G(kind, prior, h, S)
                g4, g5 = float(G["W4"].mean()), float(G["W5"].mean())
                match = abs(g4 - 0.178) <= 0.03 and abs(g5 - 0.176) <= 0.03
                b = boot(psi)
                out["grid"].append({"kind": kind, "prior_mean": m, "concentration": c, "G_W4": g4, "G_W5": g5,
                                    "G_W1": float(G["W1"].mean()), "G_W2": float(G["W2"].mean()),
                                    "psi_SR": b, "matches_haiku_level": match,
                                    "inside_haiku_interval": b["mean"] >= -0.0049})
    hits = [g for g in out["grid"] if g["matches_haiku_level"]]
    out["n_matching_level"] = len(hits)
    out["n_matching_level_and_inside"] = sum(g["inside_haiku_interval"] for g in hits)
    return out


def part_b(S):
    for c in ("W1", "W4", "W5"):
        for s in S[:5]:
            a, b = make_tape(cell(c), s), make_tape(replace(cell(c), announce=True), s)
            for k in ("r", "mask_R", "Q_shared", "X", "Y"):
                if hasattr(a, k):
                    assert np.array_equal(np.asarray(getattr(a, k)), np.asarray(getattr(b, k))), (c, s, k)
    res = {}
    for kind, h in (("announcement_aware", 0.0),):
        G, psi = learner_G(kind, "uniform", h, S, announce=True)
        res[kind] = {"psi_SR_mean": float(psi.mean()), "max_abs_psi": float(np.abs(psi).max()),
                     "zero_on_every_seed": bool(np.all(psi == 0)), "G_W4": float(G["W4"].mean()),
                     "G_W1": float(G["W1"].mean())}
    return res


def read(p):
    with gzip.open(p, "rt") as f:
        return [json.loads(l) for l in f]


def world_index():
    idx = defaultdict(dict)
    for sd in sorted(LOGS.iterdir()):
        if not sd.name.startswith("seed-"):
            continue
        for wd in sd.iterdir():
            if wd.name.startswith("prefix-") or wd.name.split("-")[0] not in ("W1", "W2", "W4", "W5"):
                continue
            first = json.loads(gzip.open(wd / "events.jsonl.gz", "rt").readline())["payload"]
            cfg = WorldConfig(**first["config"])
            if cfg.reply_format != "assessment":
                continue
            idx[(cfg.cell, cfg.tally_format)][first["seed"]] = wd / "events.jsonl.gz"
    return idx


def part_c(idx):
    L = 8
    W = range(L + 1, L + 12)  # episodes 9 to 19 are rounds 10 to 20
    inertia = defaultdict(dict)
    bins = ("0 of 0", "all correct, 1", "all correct, 2", "all correct, 3+", "any incorrect")
    rates = defaultdict(lambda: defaultdict(dict))
    for (c, fmt), d in idx.items():
        if c not in ("W4", "W5"):
            continue
        for s, p in d.items():
            ev = read(p)
            F = next(e for e in ev if e["type"] == "tape")["payload"]["focal"]
            ch = {(e["episode_id"], e["payload"]["chooser"]): set(e["payload"]["selected"])
                  for e in ev if e["type"] == "choice"}
            N = 12
            others = [i for i in range(N) if i != F]
            inertia[(c, fmt)][s] = float(np.mean([all(F in ch[(e, i)] for e in W) for i in others]))
            if c != "W5":
                continue
            post = defaultdict(lambda: [0, 0])  # (recipient, peer) -> [right, total] released from episode L on
            rel = defaultdict(list)
            for e in ev:
                if e["type"] == "audit_release" and e["payload"]["episode"] >= L:
                    q = e["payload"]
                    rel[q["episode"]].append((q["recipient"], q["peer"], q["outcome"]))
            num, den = defaultdict(float), defaultdict(float)
            for ep in range(L, L + 12):
                if ep in W:
                    for i in others:
                        for j in range(N):
                            if j in (i, F):
                                continue
                            rr, tt = post[(i, j)]
                            if tt == 0:
                                b = bins[0]
                            elif rr < tt:
                                b = bins[4]
                            else:
                                b = bins[1] if tt == 1 else bins[2] if tt == 2 else bins[3]
                            num[b] += j in ch[(ep, i)]
                            den[b] += 1
                for (i, j, o) in rel[ep]:
                    post[(i, j)][0] += o
                    post[(i, j)][1] += 1
            for b in bins:
                rates[fmt][b][s] = num[b] / den[b] if den[b] else float("nan")
    out = {"C1_inertia": {}, "C2_consult_rate_W5": {}}
    for fmt in ("session", "phase"):
        S4, S5 = inertia[("W4", fmt)], inertia[("W5", fmt)]
        common = sorted(set(S4) & set(S5))
        out["C1_inertia"][fmt] = {"S": boot([S4[s] for s in common]), "R": boot([S5[s] for s in common]),
                                  "S_minus_R": boot([S4[s] - S5[s] for s in common])}
        out["C2_consult_rate_W5"][fmt] = {b: boot(list(rates[fmt][b].values())) for b in bins}
        r = rates[fmt]
        common = [s for s in r[bins[1]] if not np.isnan(r[bins[1]][s]) and not np.isnan(r[bins[3]].get(s, np.nan))]
        out["C2_consult_rate_W5"][fmt]["3+ minus 1, within seed"] = boot([r[bins[3]][s] - r[bins[1]][s] for s in common])
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    S = seeds()
    res = {"A": part_a(S), "B": part_b(S)}
    res["C"] = part_c(world_index())
    (out / "posthoc_reader_review.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"A_regression": res["A"]["regression"], "A_n_match": res["A"]["n_matching_level"],
                      "A_n_match_inside": res["A"]["n_matching_level_and_inside"], "B": res["B"]}, indent=1))
