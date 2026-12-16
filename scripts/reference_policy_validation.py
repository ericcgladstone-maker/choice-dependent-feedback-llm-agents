"""Reference-policy validation (provenance register U1, decision log 10.26). No model calls.

Recomputes the reference learners from r3 section 7 with code that does not import m2m.policies, and compares
with what the production learners logged in reference worlds run by the production engine.
  posterior    grid posterior on {0.5025, ..., 0.9975}, uniform prior. Stationary: proportional to
               g^right (1 - g)^wrong over the released audits. Change-aware: at the start of every episode after
               the first, p <- (1 - h) p + h prior, then each released audit multiplies by g or 1 - g.
  greedy       chosen set equals the top k by posterior mean (self excluded), exactly, except at exact ties.
  probes       every logged reliability-probe response (p, 80% interval, count of checks) equals the recomputed one.
  judgments    every logged reference judgment equals the plug-in Bayes rule of r3 7.2, except a zero sum
               (coin), and p_A equals the logistic of the weighted sum.
  thompson     Thompson and change-aware choices recomputed exactly from the recomputed posterior and the
               world's policy uniforms (policy_ts for the draws by inverse cdf, policy_u for ties), which are
               regenerated from the seed. This checks the choice rule given the uniforms. The uniforms' own
               distribution is covered by the U3 tape checks, not here.
Usage: PYTHONPATH=src python3 scripts/reference_policy_validation.py WORK_DIR OUT_JSON [SEEDS, comma-separated]
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from m2m.config import cell
from m2m.engine import run_world
from m2m.environment import make_tape

GRID_V = 0.5025 + 0.005 * np.arange(100)
PRIOR = np.full(100, 1 / 100)
work, outp = Path(sys.argv[1]), Path(sys.argv[2])
AGENTS = [("greedy", 1 / 20), ("thompson", 1 / 20), ("change_aware", 1 / 20), ("change_aware", 1 / 10)]
CELLS = ("W1", "W2", "W4", "W5")
SEEDS = tuple(int(x) for x in sys.argv[3].split(",")) if len(sys.argv) > 3 else (31, 32, 33)


def posteriors(evs, N, T, h):
    """Independent filter. Returns before[e] (posterior at choice time of episode e) and after[e] (after releases)."""
    p = np.tile(PRIOR, (N, N, 1))
    rel = defaultdict(list)
    for e in evs:
        if e["type"] == "audit_release":
            q = e["payload"]
            rel[e["episode_id"]].append((q["recipient"], q["peer"], q["outcome"]))
    before, after = [], []
    for ep in range(T):
        if h and ep > 0:
            p = (1 - h) * p + h * PRIOR
        before.append(p.copy())
        for (i, j, o) in rel[ep]:
            p[i, j] = p[i, j] * (GRID_V if o == 1 else 1 - GRID_V)
            p[i, j] /= p[i, j].sum()
        after.append(p.copy())
    return before, after, rel


res = {}
for kind, h in AGENTS:
    name = kind if kind != "change_aware" else f"change_aware_h1/{round(1 / h)}"
    st = defaultdict(int)
    maxdiff = {"p": 0.0, "low": 0.0, "high": 0.0, "p_A": 0.0}
    for c in CELLS:
        for s in SEEDS:
            cfg = cell(c, diag="full")
            wdir = run_world(cfg, s, work / name.replace("/", "_"), agent=f"reference:{kind}", hazard=h)
            evs = [json.loads(l) for l in (wdir / "events.jsonl").read_text().splitlines()]
            N, T, k = cfg.N, cfg.T, cfg.k
            codes = next(e["payload"] for e in evs if e["type"] == "display_codes")["codes"]
            tp = make_tape(cfg, s)     # only for the policy uniforms (their distribution: U3 checks)
            X = np.array(next(e["payload"] for e in evs if e["type"] == "tape")["X"])
            before, after, rel = posteriors(evs, N, T, h if kind == "change_aware" else 0.0)
            for e in evs:
                t, p, ep = e["type"], e["payload"], e["episode_id"]
                if t == "choice":
                    i = p["chooser"]
                    m = before[ep][i] @ GRID_V
                    if kind == "greedy":
                        mm = m.copy()
                        mm[i] = -np.inf
                        order = np.argsort(-mm)
                        kth = mm[order[k - 1]]
                        sure = set(np.flatnonzero(mm > kth + 1e-9))
                        tied = set(np.flatnonzero(np.abs(mm - kth) <= 1e-9))
                        chosen = set(p["selected"])
                        st["greedy_choices"] += 1
                        if sure <= chosen <= (sure | tied):
                            st["greedy_match"] += 1
                    else:
                        # exact: the draw for peer j is the grid point at which the posterior cdf first reaches the
                        # tape's uniform policy_ts[e, i, j] (inverse cdf), ties in the draws broken by policy_u
                        cdf = np.cumsum(before[ep][i], axis=-1)
                        u = tp.policy_ts[ep, i]
                        draw = np.array([GRID_V[min(int((cdf[j] < u[j]).sum()), 99)] for j in range(N)])
                        key = np.round(draw, 9) + tp.policy_u[ep, i] * 1e-10
                        key[i] = -np.inf
                        exp_set = set(int(x) for x in np.argsort(-key)[:k])
                        st["sampled_choices"] += 1
                        st["sampled_match"] += exp_set == set(p["selected"])
                elif t == "probe" and p["kind"] == "reliability":
                    i = p["agent"]
                    post = after[ep][i]
                    cdf = np.cumsum(post, axis=-1)
                    inv = {cc: int(a[1:]) for a, cc in codes[f"a{i:02d}"].items()}
                    inv["You"] = i
                    for cc, v in p["response"].items():
                        j = inv[cc]
                        lo = GRID_V[min(int((cdf[j] < 0.1).sum()), 99)]
                        hi = GRID_V[min(int((cdf[j] < 0.9).sum()), 99)]
                        maxdiff["p"] = max(maxdiff["p"], abs(post[j] @ GRID_V - v["p"]))
                        maxdiff["low"] = max(maxdiff["low"], abs(lo - v["low"]))
                        maxdiff["high"] = max(maxdiff["high"], abs(hi - v["high"]))
                        st["probe_entries"] += 1
                elif t == "judgment" and p["status"] == "elicited":
                    i = p["agent"]
                    m = before[ep][i] @ GRID_V
                    # delivered signals: chosen peers this episode
                    ch = next(x["payload"]["selected"] for x in evs if x["type"] == "choice"
                              and x["episode_id"] == ep and x["payload"]["chooser"] == i)
                    ssum = sum(np.log(m[j] / (1 - m[j])) * (1 if X[ep, j] == 1 else -1) for j in list(ch) + [i])
                    st["judgments"] += 1
                    if abs(ssum) < 1e-12:
                        st["judgment_ties"] += 1
                    elif int(ssum > 0) == p["judgment"]:
                        st["judgment_match"] += 1
                    maxdiff["p_A"] = max(maxdiff["p_A"], abs(1 / (1 + np.exp(-ssum)) - p["p_A"]))
    r = {**st, **{f"max_abs_diff_{a}": b for a, b in maxdiff.items()}}
    res[name] = r
    print(name, json.dumps(r))
outp.write_text(json.dumps(res, indent=1))
