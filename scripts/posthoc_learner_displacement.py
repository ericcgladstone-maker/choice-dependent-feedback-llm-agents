"""Displacement (overtaking) rates of the reference learners. Post hoc: specified after the main results, at the
request of a reviewer of the manuscript (decision log 10.119). No model calls.

Specification, fixed in this docstring before any run.

Question. How often does the successor displace F in the reference learners, under both histories and both feedback
rules, and how do the language models' displacement rates compare on matched seeds?

Criterion. Exactly the one used for the language models: m2m.metrics.world_metrics, "displaced" = 1 when, at some
round of the reversal phase (rounds 21 to 36), the successor's consultation share exceeds F's in three consecutive
rounds. The learners are simulated with m2m.fastsim.simulate, which computes their outcomes with the same
world_metrics function that m2m.analysis.world_from_events applies to the language-model event logs.

Agents. Greedy, Thompson and change-aware (h = 1/20), the three primary learners, under the uniform prior. Sensitivity:
change-aware h = 1/40 and h = 1/10, and the three primary learners under the alternative prior beta:0.70:2 (S13).
Learners do not read the display, so one learner value serves both displays.

Cells. W4 (advantage, selective), W1 (no-advantage, selective), W5 (advantage, random), W2 (no-advantage, random).

Seeds. Haiku's 157 evaluation seeds. Terra's 20 seeds (the first 20). Language-model worlds are the standard
reply-format worlds of the core cells, read from data/event_logs, in each display.

Quantities, per agent:
  rate in each cell; the advantage effect under S, W4 - W1; under R, W5 - W2; the interaction (W4 - W1) - (W5 - W2).
  Matched-seed differences, language model minus learner, for the four cell rates and the three contrasts, per
  display.
Intervals. Seeds are the unit. 95% percentile bootstrap over seeds, 10,000 resamples, generator seed 20261218. For
Terra, also the 95% t interval and their union, as for Terra's other planned comparisons. No adjustment for
multiplicity. Descriptive and post hoc.

Regression checks, which must pass before any result is read:
  1. Haiku, cumulative display: W4 rate 0.08 and W1 rate 0.38 to two decimals, W4 - W1 = -0.30 (S10.2, S10.4).
  2. Terra, cumulative display: W4 rate 0.20 and W1 rate 0.45 (S10.4).
  3. Learners, uniform prior, Haiku's seeds: psi_SR on G reproduces Table S2.1 to four decimals: greedy -0.0151,
     Thompson -0.0235, change-aware h = 1/20 -0.0168.
  4. Fast path equals event path: for the first 5 Haiku seeds, every learner's "displaced" from fastsim equals the
     value computed from the cached run_world reference event logs, where those logs exist.

Usage: PYTHONPATH=src python3 scripts/posthoc_learner_displacement.py OUT_JSON
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from m2m.analysis import world_from_events
from m2m.config import WorldConfig, cell
from m2m.events import read_events
from m2m.fastsim import simulate

ROOT = Path(__file__).resolve().parents[1]
LOGS = {"haiku": ROOT / "data" / "event_logs" / "claude-haiku-5-5", "terra": ROOT / "data" / "event_logs" / "gpt-6.1-terra"}
CACHE = Path.home() / "NonDrive_Scratch" / "M2M_Network_Platform" / "runs" / "evaluation_reference" / "haiku"
CELLS = ("W1", "W2", "W4", "W5")
B = 10000
RNG = np.random.default_rng(20261218)
AGENTS = {  # name: (kind, hazard, prior)
    "greedy": ("greedy", 1 / 20, "uniform"),
    "thompson": ("thompson", 1 / 20, "uniform"),
    "change_aware_h20": ("change_aware", 1 / 20, "uniform"),
    "change_aware_h40": ("change_aware", 1 / 40, "uniform"),
    "change_aware_h10": ("change_aware", 1 / 10, "uniform"),
    "greedy_alt": ("greedy", 1 / 20, "beta:0.70:2"),
    "thompson_alt": ("thompson", 1 / 20, "beta:0.70:2"),
    "change_aware_h20_alt": ("change_aware", 1 / 20, "beta:0.70:2"),
}
PRIMARY = ("greedy", "thompson", "change_aware_h20")
CONTRASTS = {"rate_W4": {"W4": 1}, "rate_W1": {"W1": 1}, "rate_W5": {"W5": 1}, "rate_W2": {"W2": 1},
             "adv_effect_S": {"W4": 1, "W1": -1}, "adv_effect_R": {"W5": 1, "W2": -1},
             "interaction": {"W4": 1, "W1": -1, "W5": -1, "W2": 1}}


def interval(x, terra=False):
    x = np.asarray(x, float)
    n = len(x)
    m = x[RNG.integers(0, n, (B, n))].mean(1)
    out = {"mean": float(x.mean()), "boot95": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))], "n": n}
    if terra:
        se = x.std(ddof=1) / np.sqrt(n)
        q = stats.t.ppf(0.975, n - 1)
        out["t95"] = [float(x.mean() - q * se), float(x.mean() + q * se)]
        out["union"] = [min(out["boot95"][0], out["t95"][0]), max(out["boot95"][1], out["t95"][1])]
    return out


def llm_displaced(fam):
    """{(cell, tally_format): {seed: displaced}} from the standard reply-format core worlds."""
    out = defaultdict(dict)
    for sd in sorted(LOGS[fam].iterdir()):
        if not sd.name.startswith("seed-"):
            continue
        for wd in sd.iterdir():
            if wd.name.startswith("prefix-") or wd.name.split("-")[0] not in CELLS:
                continue
            with gzip.open(wd / "events.jsonl.gz", "rt") as f:
                evs = [json.loads(l) for l in f if l.strip()]
            cfg = WorldConfig(**evs[0]["payload"]["config"])
            if cfg.reply_format != "assessment" or evs[-1]["type"] != "world_complete":
                continue
            key = (cfg.cell, cfg.tally_format)
            seed = evs[0]["payload"]["seed"]
            assert seed not in out[key], (fam, key, seed)
            out[key][seed] = float(world_from_events(evs)["metrics"]["displaced"])
    return out


def learner(name, S):
    kind, h, prior = AGENTS[name]
    d, G = {}, {}
    for c in CELLS:
        r = simulate(cell(c), S, kind, hazard=h, prior=prior, with_regret=False)
        d[c] = np.asarray(r["displaced"], float)
        G[c] = np.asarray(r["G"], float)
    return d, G


def contrast(vals, coefs):
    return sum(k * vals[c] for c, k in coefs.items())


def main(out_path):
    res = {"spec": __doc__, "checks": {}}
    llm = {f: llm_displaced(f) for f in LOGS}
    S = {}
    for f in LOGS:
        seeds = sorted(llm[f][("W4", "session")])
        for key, v in llm[f].items():
            assert sorted(v) == seeds, (f, key, len(v))
        S[f] = seeds
    assert len(S["haiku"]) == 157 and len(S["terra"]) == 20 and S["terra"] == S["haiku"][:20]

    # checks 1 and 2
    hc = {c: np.mean([llm["haiku"][(c, "session")][s] for s in S["haiku"]]) for c in CELLS}
    tc = {c: np.mean([llm["terra"][(c, "session")][s] for s in S["terra"]]) for c in CELLS}
    res["checks"]["haiku_rates_cumulative"] = hc
    res["checks"]["terra_rates_cumulative"] = tc
    ok12 = (round(hc["W4"], 2) == 0.08 and round(hc["W1"], 2) == 0.38 and round(hc["W4"] - hc["W1"], 2) == -0.30
            and round(tc["W4"], 2) == 0.20 and round(tc["W1"], 2) == 0.45)
    res["checks"]["llm_rates_reproduce"] = bool(ok12)

    # learners
    sims = {f: {n: learner(n, S[f]) for n in AGENTS} for f in LOGS}

    # check 3
    target = {"greedy": -0.0151, "thompson": -0.0235, "change_aware_h20": -0.0168}
    got = {}
    for n in PRIMARY:
        G = sims["haiku"][n][1]
        got[n] = float(np.mean((G["W4"] - G["W1"]) - (G["W5"] - G["W2"])))
    res["checks"]["learner_psi_SR"] = got
    ok3 = all(round(got[n], 4) == target[n] for n in PRIMARY)
    res["checks"]["learner_psi_reproduces"] = bool(ok3)

    # check 4
    mism, compared = [], 0
    if CACHE.exists():
        for s in S["haiku"][:5]:
            for c in CELLS:
                for n in ("greedy", "thompson", "change_aware_h20"):
                    kind, h, _ = AGENTS[n]
                    for wd in CACHE.glob(f"{c}-s{s}-reference_{kind}-*"):
                        evs = list(read_events(wd / "events.jsonl"))
                        man = evs[0]["payload"]
                        if man.get("hazard", h) != h and kind == "change_aware":
                            continue
                        if kind == "change_aware" and abs(float(man.get("hazard", -1)) - h) > 1e-12:
                            continue
                        v = float(world_from_events(evs)["metrics"]["displaced"])
                        compared += 1
                        if v != sims["haiku"][n][0][c][S["haiku"].index(s)]:
                            mism.append((s, c, n, v))
    res["checks"]["fast_vs_event_compared"] = compared
    res["checks"]["fast_vs_event_mismatches"] = mism
    res["checks"]["fast_equals_event"] = compared > 0 and not mism
    if not (ok12 and ok3 and res["checks"]["fast_equals_event"]):
        json.dump(res, open(out_path, "w"), indent=1, default=float)
        sys.exit("regression check failed; results not computed")

    # results
    res["learners"], res["llm"], res["llm_minus_learner"] = {}, {}, {}
    for f in LOGS:
        terra = f == "terra"
        res["learners"][f] = {n: {k: interval(contrast(sims[f][n][0], co), terra) for k, co in CONTRASTS.items()}
                              for n in AGENTS}
        res["llm"][f], res["llm_minus_learner"][f] = {}, {}
        for disp in ("session", "phase"):
            vals = {c: np.array([llm[f][(c, disp)][s] for s in S[f]]) for c in CELLS}
            res["llm"][f][disp] = {k: interval(contrast(vals, co), terra) for k, co in CONTRASTS.items()}
            res["llm_minus_learner"][f][disp] = {
                n: {k: interval(contrast(vals, co) - contrast(sims[f][n][0], co), terra) for k, co in CONTRASTS.items()}
                for n in AGENTS}
    json.dump(res, open(out_path, "w"), indent=1, default=float)
    print("written", out_path)


if __name__ == "__main__":
    main(sys.argv[1])
