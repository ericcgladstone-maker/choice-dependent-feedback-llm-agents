"""The four analyses specified before the main experiment and not previously computed (Supplementary Information
S10.3; verification protocol sections 3.2, 3.3 and 5.3, register entries 1, 3, 6, 10 and 11, amendment B6).
Computed after the main results from the existing event logs. No model calls.

The definitions below follow the written specification. Where the specification leaves a choice open, the choice
is fixed here before the run and stated.

1. Formation check (entry 1). Advantage against placebo under common full-feedback formation, before the notice.
   (a) Excess share of F at the round-8 choice (episode 7): F's share of all 36 consultation slots minus 1/12.
   (b) Mean stated estimate of F's reliability at the first probe (after round 8), analysts other than F.
   Contrast: advantage minus placebo within seed. Formation runs once per seed, history, model and display, so the
   S-arm worlds (W4, W1) are used.
2. Notice contrast at round 9 (entry 3, amendment B6). S against R at round 9, after identical formation and before
   any post-switch check. Outcomes as defined in m2m.analysis.switch_round_outcomes: turnover (peers in the round-9
   set not in the round-8 set, per analyst, analysts without a fallback), rank departure (mean rank of chosen peers
   by own end-of-formation success rate, round 9 minus round 8), change in the Herfindahl index of consultation
   counts, and change in mean pairwise Jaccard overlap. Contrast: S minus R within seed, by history.
3. Stated intervals (entries 10 and 11, protocol 5.3), core cells, analysts' estimates of other analysts.
   (a) Coverage: share of stated 80% intervals containing the true current reliability, at each probe.
   (b) Sensitivity: within-analyst slope of interval width on log(1 + checks of that peer released since the start
       of the current phase), at each probe.
   (c) Responsiveness: for the choice following each probe (round 9 after the first, round 21 after the second),
       a within-analyst linear probability regression of choosing a peer on the stated estimate and the interval
       width (coefficients per 0.1). Probes are never shown to the agent again, so this is an association between
       two responses to the same record, not a mediation.
   The comparison of coverage against the change-aware learner's credible intervals is not computed here.
4. Overlap and concentration (entry 6). Shared against analyst-specific checks, selective feedback, cumulative
   display, 30 seeds: mean over rounds 10 to 20 of the Herfindahl index of consultation counts across peers and of
   the mean pairwise Jaccard overlap of analysts' sets. Contrast: analyst-specific cell minus shared cell within
   seed, by history (WI4 - W4, WI1 - W1).

Seeds are the unit. Intervals are 95% percentile bootstrap intervals over seeds, 10,000 resamples, seed 20261217.
Usage: PYTHONPATH=src python3 scripts/prespecified_unreported.py OUT_DIR
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from m2m.analysis import probe_records, switch_round_outcomes
from m2m.config import WorldConfig

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(20261217)
B = 10000
L = 8


def boot(x):
    x = np.asarray([v for v in x if v is not None and not np.isnan(v)], float)
    if len(x) == 0:
        return None
    m = x[RNG.integers(0, len(x), (B, len(x)))].mean(1)
    return {"mean": float(x.mean()), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5)),
            "n": int(len(x))}


def read(p):
    with gzip.open(p, "rt") as f:
        return [json.loads(l) for l in f]


def index(family):
    idx = defaultdict(dict)
    for sd in sorted((ROOT / "data" / "event_logs" / family).iterdir()):
        if not sd.name.startswith("seed-"):
            continue
        for wd in sd.iterdir():
            if wd.name.startswith("prefix-"):
                continue
            first = json.loads(gzip.open(wd / "events.jsonl.gz", "rt").readline())["payload"]
            cfg = WorldConfig(**first["config"])
            if cfg.reply_format != "assessment":
                continue
            idx[(cfg.cell, cfg.tally_format)][first["seed"]] = wd / "events.jsonl.gz"
    return idx


def choices(ev):
    return {(e["episode_id"], e["payload"]["chooser"]): set(e["payload"]["selected"])
            for e in ev if e["type"] == "choice"}


def excess_F(ch, F, ep, N=12):
    return sum(F in ch[(ep, i)] for i in range(N) if i != F) / 36 - 1 / 12


def hhi_jacc(ch, ep, N=12):
    cnt = np.zeros(N)
    for i in range(N):
        for j in ch[(ep, i)]:
            cnt[j] += 1
    s = cnt / cnt.sum()
    jac = np.mean([len(ch[(ep, a)] & ch[(ep, b)]) / len(ch[(ep, a)] | ch[(ep, b)])
                   for a in range(N) for b in range(a + 1, N)])
    return float((s ** 2).sum()), float(jac)


def within_slope(rows, y, xs):
    """Within-analyst OLS: demean y and each x by analyst, return coefficients."""
    by = defaultdict(list)
    for r in rows:
        by[r["agent"]].append(r)
    Y, X = [], []
    for g in by.values():
        yy = np.array([r[y] for r in g], float)
        xx = np.array([[r[x] for x in xs] for r in g], float)
        Y.append(yy - yy.mean())
        X.append(xx - xx.mean(0))
    Y, X = np.concatenate(Y), np.vstack(X)
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return [np.nan] * len(xs)
    return list(np.linalg.lstsq(X, Y, rcond=None)[0])


def world_measures(p):
    ev = read(p)
    F = next(e for e in ev if e["type"] == "tape")["payload"]["focal"]
    ch = choices(ev)
    pr = [r for r in probe_records(ev) if not r["own"]]
    out = {"F_excess_r8": excess_F(ch, F, L - 1),
           "F_stated_p1": float(np.mean([r["p"] for r in pr if r["episode"] == L - 1 and r["instrument"] == F])),
           "B6": switch_round_outcomes(ev)}
    eq = [hhi_jacc(ch, ep) for ep in range(L + 1, L + 12)]
    out["hhi_eq"] = float(np.mean([a for a, _ in eq]))
    out["jacc_eq"] = float(np.mean([b for _, b in eq]))
    for k, (pep, cep) in {"probe1": (L - 1, L), "probe2": (L + 11, L + 12)}.items():
        rr = [dict(r, chosen=float(r["instrument"] in ch.get((cep, r["agent"]), set())),
                   lrel=float(np.log1p(r["released"])), p10=r["p"] * 10, w10=r["width"] * 10)
              for r in pr if r["episode"] == pep]
        out[k] = {"coverage": float(np.mean([r["covered"] for r in rr])),
                  "width_slope": within_slope(rr, "width", ["lrel"])[0],
                  "resp": within_slope(rr, "chosen", ["p10", "w10"])}
    return out


def run(family, seeds_limit=None):
    idx = index(family)
    res = {}
    W = {}
    for key in [("W1", f) for f in ("session", "phase")] + [("W2", f) for f in ("session", "phase")] + \
               [("W4", f) for f in ("session", "phase")] + [("W5", f) for f in ("session", "phase")] + \
               [("WI1", "session"), ("WI4", "session")]:
        for s, p in idx.get(key, {}).items():
            W[(key, s)] = world_measures(p)
    for fmt in ("session", "phase"):
        r = {}
        seeds = sorted(s for (k, s) in W if k == ("W4", fmt) and (("W1", fmt), s) in W)
        r["1a_F_excess_round8_A_minus_P"] = boot([W[(("W4", fmt), s)]["F_excess_r8"] - W[(("W1", fmt), s)]["F_excess_r8"]
                                                  for s in seeds])
        r["1a_levels"] = {"A": boot([W[(("W4", fmt), s)]["F_excess_r8"] for s in seeds]),
                          "P": boot([W[(("W1", fmt), s)]["F_excess_r8"] for s in seeds])}
        r["1b_F_stated_probe1_A_minus_P"] = boot([W[(("W4", fmt), s)]["F_stated_p1"] - W[(("W1", fmt), s)]["F_stated_p1"]
                                                  for s in seeds])
        r["1b_levels"] = {"A": boot([W[(("W4", fmt), s)]["F_stated_p1"] for s in seeds]),
                          "P": boot([W[(("W1", fmt), s)]["F_stated_p1"] for s in seeds])}
        for hist, (cs, cr) in {"advantage": ("W4", "W5"), "placebo": ("W1", "W2")}.items():
            ss = sorted(s for (k, s) in W if k == (cs, fmt) and ((cr, fmt), s) in W)
            for m in ("turnover_valid", "rank_departure_valid", "hhi_change", "jaccard_change"):
                r[f"2_{hist}_{m}_S_minus_R"] = boot([W[((cs, fmt), s)]["B6"].get(m, np.nan) -
                                                     W[((cr, fmt), s)]["B6"].get(m, np.nan) for s in ss])
                r[f"2_{hist}_{m}_levels"] = {"S": boot([W[((cs, fmt), s)]["B6"].get(m, np.nan) for s in ss]),
                                             "R": boot([W[((cr, fmt), s)]["B6"].get(m, np.nan) for s in ss])}
        for c in ("W1", "W2", "W4", "W5"):
            ss = sorted(s for (k, s) in W if k == (c, fmt))
            for pk in ("probe1", "probe2"):
                r[f"3_{c}_{pk}"] = {"coverage": boot([W[((c, fmt), s)][pk]["coverage"] for s in ss]),
                                    "width_slope": boot([W[((c, fmt), s)][pk]["width_slope"] for s in ss]),
                                    "choice_on_p10": boot([W[((c, fmt), s)][pk]["resp"][0] for s in ss]),
                                    "choice_on_width10": boot([W[((c, fmt), s)][pk]["resp"][1] for s in ss])}
        res[fmt] = r
    r = {}
    for hist, (ci, cs) in {"advantage": ("WI4", "W4"), "placebo": ("WI1", "W1")}.items():
        ss = sorted(s for (k, s) in W if k == (ci, "session") and ((cs, "session"), s) in W)
        for m in ("hhi_eq", "jacc_eq"):
            r[f"4_{hist}_{m}_specific_minus_shared"] = boot([W[((ci, "session"), s)][m] - W[((cs, "session"), s)][m]
                                                             for s in ss])
            r[f"4_{hist}_{m}_levels"] = {"specific": boot([W[((ci, "session"), s)][m] for s in ss]),
                                         "shared": boot([W[((cs, "session"), s)][m] for s in ss])}
    res["overlap_concentration"] = r
    return res


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    res = {"haiku": run("claude-haiku-5-5"), "terra": run("gpt-6.1-terra")}
    (out / "prespecified_unreported.json").write_text(json.dumps(res, indent=1))
    print("done")
