"""Placebo focal designation: exchangeability check and a complementary estimator of psi_SR (decision log 10.26).
No model calls.

Claim checked. In the placebo-history cells (W1, W2), every reliability equals r0 through round L + E - 1, the roles
(focal, successor) come from their own random stream, and no prompt refers to them. The placebo world's trajectory
through equalization is therefore a function of streams that do not involve the roles, and the focal index is
uniform on {0, ..., N - 1} independently of it. Since the selection shares C_j sum to 1 in every round,
mean_j (C_j - 1/N) = 0 in every world, so E[G_P] = 0 and psi_SR = E[G4 - G5]. The complementary estimator
psi_A = G4 - G5 targets the same estimand without the placebo cells.

Checks:
  1. Invariance: for reference learners, the placebo cells are rerun with the roles reassigned (focal and successor
     moved to other indices, schedule recomputed). Choices through round L + E - 1 must be identical.
  2. Mean of G in W1 and W2 over many seeds, against zero.
  3. Variance of psi_SR (registered) and psi_A (complementary), seed-level, for reference learners on 1,000 seeds.
  4. Both estimators on the language-model feasibility blocks.
Usage: PYTHONPATH=src python3 scripts/placebo_exchangeability.py OUT_JSON [STUDY_DIR ...]
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import m2m.fastsim as fs
from m2m.config import cell
import m2m.environment as env

SEEDS = list(range(700000, 701000))          # the mapping's step C seeds
POL = [("greedy", 1 / 20), ("thompson", 1 / 20), ("change_aware", 1 / 20)]
out = {}


def relabelled(cfg, seed):
    """The tape of the same seed with the roles stream redrawn: focal and successor move to other indices, and the
    reliability schedule, signals and audits are regenerated from the same uniforms under the new schedule."""
    real = env.stream
    env.stream = lambda s, name: real(s + 977, name) if name == "roles" else real(s, name)
    try:
        t = env.make_tape(cfg, seed)
    finally:
        env.stream = real
    t0 = env.make_tape(cfg, seed)
    moved.append((t0.focal != t.focal) or (t0.successor != t.successor))
    return t


moved = []


# 1. invariance of placebo trajectories to the role labels
inv = {}
for kind, h in POL:
    for c in ("W1", "W2"):
        cfg = cell(c, diag="none")
        seeds = SEEDS[:200]
        a = fs.simulate(cfg, seeds, kind, hazard=h, with_regret=False, return_choices=True)["Ch"]
        orig = fs.make_tape
        fs.make_tape = relabelled
        try:
            b = fs.simulate(cfg, seeds, kind, hazard=h, with_regret=False, return_choices=True)["Ch"]
        finally:
            fs.make_tape = orig
        LE = cfg.L + cfg.E
        inv[f"{kind}|{c}"] = {"roles_moved": int(sum(moved[-len(seeds):])), "n": len(seeds),"identical_through_L+E-1": bool((a[:, :LE] == b[:, :LE]).all()),
                              "differ_after": bool((a[:, LE:] != b[:, LE:]).any())}
out["invariance"] = inv

# 2 and 3. means and variances on 1,000 seeds
var = {}
for kind, h in POL:
    G = {c: fs.simulate(cell(c, diag="none"), SEEDS, kind, hazard=h, with_regret=False)["G"] for c in ("W1", "W2", "W4", "W5")}
    reg = (G["W4"] - G["W1"]) - (G["W5"] - G["W2"])
    comp = G["W4"] - G["W5"]
    n = len(SEEDS)
    var[kind] = {"mean_G_W1": float(G["W1"].mean()), "se_G_W1": float(G["W1"].std(ddof=1) / np.sqrt(n)),
                 "mean_G_W2": float(G["W2"].mean()), "se_G_W2": float(G["W2"].std(ddof=1) / np.sqrt(n)),
                 "psi_registered": float(reg.mean()), "sd_registered": float(reg.std(ddof=1)),
                 "psi_complementary": float(comp.mean()), "sd_complementary": float(comp.std(ddof=1)),
                 "cov_A_part_P_part": float(np.cov(G["W4"] - G["W5"], G["W2"] - G["W1"])[0, 1]),
                 "variance_ratio": float(comp.var(ddof=1) / reg.var(ddof=1))}
out["reference_1000_seeds"] = var

# 4. language-model blocks
lm = {}
for root in sys.argv[2:]:
    by = defaultdict(dict)
    for ev in sorted(Path(root).rglob("events.jsonl")):
        if ev.parent.name.startswith("prefix-"):
            continue
        evs = [json.loads(l) for l in ev.read_text().splitlines()]
        if evs[-1]["type"] != "world_complete":
            continue
        from m2m.analysis import world_from_events
        w = world_from_events(evs)
        if w["replicate"] == 0:
            by[w["seed"]][w["cell"]] = w["metrics"]["G"]
    rows = {s: {"registered": d["W4"] - d["W1"] - d["W5"] + d["W2"], "complementary": d["W4"] - d["W5"],
                "placebo_part": d["W2"] - d["W1"]} for s, d in sorted(by.items()) if len(d) == 4}
    summ = {}
    for k in ("registered", "complementary", "placebo_part"):
        x = np.array([r[k] for r in rows.values()])
        summ[k] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else None}
    lm[Path(root).name] = {"by_seed": rows, "summary": summ}
out["language_model"] = lm
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
