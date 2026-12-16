"""Shadow replay of reference learners on language-model histories (r3 7.4, provenance register A2). No model calls.

For each completed language-model branch, every chooser's own released audits (all rules, own instrument included)
are fed, in order, to an information-matched reference learner (ReferencePopulation, uniform grid prior). The learner
never acts: the history is the language-model world's own. At each episode, before that episode's releases, the
learner's selection probabilities are computed (Monte Carlo over Thompson draws, random tie-breaking for greedy).
After each probe episode's releases, its 80% intervals are compared with the true current reliability (B7).

Outputs, per world and policy:
  G, F_ret, U, dC_S       the concentration outcomes of metrics.world_metrics, computed from expected selections
  dC_S                    mean successor share in the reversal phase minus its mean share in the equalization
                          window (L + 1 to L + E - 1), the baseline-adjusted successor outcome
  per chooser             probability of selecting the successor at round L + E (first reversal round) and at T - 1,
                          the language model's actual selections in the same rounds, the successor audits released
                          to the chooser in the reversal phase, and at round L + E - 1 the reference posterior mean
                          of the focal instrument against the chooser's stated estimate
  coverage                reference interval coverage at the probe episodes, beside the language model's
A stationary-posterior cross-check (closed-form grid posterior from released counts) is run on every world for the
greedy and Thompson learners. It is a partial check only: the reference learners remain unvalidated (U1), so
these comparisons are descriptive feasibility diagnostics, not benchmark results.
Usage: PYTHONPATH=src python3 scripts/shadow_replay.py STUDY_DIR OUT_JSON
"""
from __future__ import annotations

import json
import zlib
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from m2m.policies import GRID, ReferencePopulation

POLICIES = [("greedy", 0.0), ("thompson", 0.0), ("change_aware", 1 / 40), ("change_aware", 1 / 20),
            ("change_aware", 1 / 10)]
M = 2000                      # Monte Carlo draws per chooser and episode


def select_probs(pop, kind, rng, k):
    """[N, N] probability that chooser i selects peer j, self excluded."""
    N = pop.post.shape[1]
    out = np.zeros((N, N))
    idx = np.arange(N)
    for i in range(N):
        if kind == "greedy":
            score = np.broadcast_to(pop.mean()[0, i], (M, N)).copy()
        else:
            cdf = np.cumsum(pop.post[0, i], axis=-1)                # [N, G]
            u = rng.random((M, N))
            j = np.stack([np.searchsorted(cdf[q], u[:, q], side="left") for q in range(N)], axis=1)
            score = GRID[np.minimum(j, GRID.size - 1)]
        key = np.round(score, 9) + rng.random((M, N)) * 1e-10
        key[:, i] = -np.inf
        top = np.argsort(-key, axis=1)[:, :k]
        cnt = np.zeros(N)
        np.add.at(cnt, top.ravel(), 1)
        out[i] = cnt / M
    out[idx, idx] = 0
    return out


def closed_form_mean(right, wrong):
    lp = right[..., None] * np.log(GRID) + wrong[..., None] * np.log(1 - GRID)
    lp -= lp.max(-1, keepdims=True)
    p = np.exp(lp)
    p /= p.sum(-1, keepdims=True)
    return p @ GRID


root, outp = Path(sys.argv[1]), Path(sys.argv[2])
worlds, choosers, checks = [], [], []
for ev in sorted(root.rglob("events.jsonl")):
    w = ev.parent.name
    if w.startswith("prefix-"):
        continue
    evs = [json.loads(l) for l in ev.read_text().splitlines()]
    if evs[-1]["type"] != "world_complete":
        continue
    man = next(e["payload"] for e in evs if e["type"] == "world_manifest")
    tape = next(e["payload"] for e in evs if e["type"] == "tape")
    codes = next(e["payload"] for e in evs if e["type"] == "display_codes")["codes"]
    c = man["config"]
    N, k, L, E = c["N"], c["k"], c["L"], c["E"]
    T = L + E + c["P"]
    R0 = L + E
    F, S = tape["focal"], tape["successor"]
    r = np.array(tape["r"])
    rel = defaultdict(list)                    # episode -> [(recipient, peer, outcome, rule)]
    Ch = np.zeros((T, N, N), dtype=bool)
    probes = defaultdict(dict)                 # episode -> agent -> response
    for e in evs:
        t, p, ep = e["type"], e["payload"], e["episode_id"]
        if t == "audit_release":
            rel[ep].append((p["recipient"], p["peer"], p["outcome"], p["rule"]))
        elif t == "choice":
            Ch[ep, p["chooser"], p["selected"]] = True
        elif t == "probe" and p["kind"] == "reliability" and p.get("valid"):
            probes[ep][p["agent"]] = p["response"]
    seenS = np.zeros(N)
    for ep in range(R0, T):
        for (i, j, q, rule) in rel[ep]:
            if j == S and rule != "own":
                seenS[i] += 1
    W, V = slice(L + 1, L + E), slice(L + E, T)

    def conc(P):                               # P [T, N, N] expected selections
        C = P.sum(1) / (N * k)
        CF, CS = C[:, F], C[:, S]
        return {"G": float((CF[W] - 1 / N).mean()), "F_ret": float((CF[V] - 1 / N).mean()),
                "U": float((CS[V] - 1 / N).mean()), "C_S_W": float(CS[W].mean()), "C_S_V": float(CS[V].mean()),
                "dC_S": float(CS[V].mean() - CS[W].mean()),
                "C_S_last4": float(CS[T - 4:].mean())}

    base = {"world": w, "cell": man["cell"], "seed": man["seed"], "replicate": man.get("replicate", 0),
            "regime": c["regime"], "history": c["history"]}
    worlds.append({**base, "policy": "llm", **conc(Ch.astype(float)),
                   "coverage": {}})
    llm_cov = {}
    for ep, d in probes.items():
        hits = []
        for i, resp in d.items():
            inv = {cc: int(j[1:]) for j, cc in codes[f"a{i:02d}"].items()}
            inv["You"] = i
            hits += [float(v["low"] <= r[ep, inv[cc]] <= v["high"]) for cc, v in resp.items()]
        llm_cov[ep] = float(np.mean(hits))
    worlds[-1]["coverage"] = llm_cov

    for kind, h in POLICIES:
        rng = np.random.default_rng(zlib.crc32(f"{w}|{kind}|{h}".encode()))
        cfg = SimpleNamespace(N=N, k=k, L=L, announce=c.get("announce", False))
        pop = ReferencePopulation(kind, cfg, 1, hazard=h if h else 1 / 20)
        P = np.zeros((T, N, N))
        cov = {}
        post_F_19 = None
        for ep in range(T):
            pop.begin_episode(ep)
            P[ep] = select_probs(pop, kind, rng, k)
            relm = np.zeros((1, N, N), dtype=bool)
            Q = np.zeros((1, N, N), dtype=int)
            for (i, j, q, _) in rel[ep]:
                relm[0, i, j], Q[0, i, j] = True, q
            pop.observe(relm, Q)
            if ep in probes:
                cdf = np.cumsum(pop.post[0], axis=-1)
                lo = GRID[np.minimum((cdf < 0.1).sum(-1), GRID.size - 1)]
                hi = GRID[np.minimum((cdf < 0.9).sum(-1), GRID.size - 1)]
                cov[ep] = float(((lo <= r[ep][None, :]) & (r[ep][None, :] <= hi)).mean())
                if kind in ("greedy", "thompson"):
                    cf = closed_form_mean(pop.right[0], pop.wrong[0])
                    checks.append(float(np.abs(cf - pop.mean()[0]).max()))
            if ep == R0 - 1:
                post_F_19 = pop.mean()[0, :, F].copy()
        name = kind if kind != "change_aware" else f"change_aware_h1/{round(1 / h)}"
        worlds.append({**base, "policy": name, **conc(P), "coverage": cov})
        for i in range(N):
            if i == S:
                continue
            cF = codes[f"a{i:02d}"].get(f"a{F:02d}", "You") if i != F else "You"
            stated = (probes.get(R0 - 1, {}).get(i) or {}).get(cF, {}).get("p") if i != F else None
            choosers.append({**base, "policy": name, "chooser": i, "chooser_is_focal": i == F,
                             "seen_S_reversal": int(seenS[i]),
                             "llm_S_first": float(Ch[R0, i, S]), "llm_S_last": float(Ch[T - 1, i, S]),
                             "llm_S_W": float(Ch[W, i, S].mean()), "llm_S_V": float(Ch[V, i, S].mean()),
                             "ref_S_first": float(P[R0, i, S]), "ref_S_last": float(P[T - 1, i, S]),
                             "ref_S_W": float(P[W, i, S].mean()), "ref_S_V": float(P[V, i, S].mean()),
                             "ref_F_W": float(P[W, i, F].mean()) if i != F else None,
                             "llm_F_W": float(Ch[W, i, F].mean()) if i != F else None,
                             "ref_postF_eq_end": float(post_F_19[i]) if i != F else None,
                             "llm_stated_F_eq_end": stated})

outp.write_text(json.dumps({"worlds": worlds, "choosers": choosers,
                            "closed_form_max_abs_diff": max(checks) if checks else None}, indent=1))

# ---- summary --------------------------------------------------------------------------------------------------
PSI = {"W4": 1, "W1": -1, "W5": -1, "W2": 1}
summ = {"closed_form_max_abs_diff": max(checks) if checks else None}
NAMES = ["greedy", "thompson"] + [f"change_aware_h1/{round(1 / h)}" for _, h in POLICIES[2:]]
for pol in ["llm"] + NAMES:
    rows = [x for x in worlds if x["policy"] == pol]
    by = defaultdict(lambda: defaultdict(list))
    orig = defaultdict(dict)
    for x in rows:
        by[x["seed"]][x["cell"]].append(x["G"])
        if x["replicate"] == 0:
            orig[x["seed"]][x["cell"]] = x["G"]
    psi_avg = [sum(cf * np.mean(d[cl]) for cl, cf in PSI.items()) for d in by.values()]
    psi_orig = [sum(cf * d[cl] for cl, cf in PSI.items()) for d in orig.values()]
    ent = {"psi_SR_G_by_seed_dup_averaged": [round(v, 4) for v in psi_avg],
           "psi_SR_G_by_seed_original_W4": [round(v, 4) for v in psi_orig]}
    for reg in ("S", "R"):
        for hist in ("A", "P"):
            xs = [x for x in rows if x["regime"] == reg and x["history"] == hist]
            ent[f"{reg}|{hist}"] = {kk: round(float(np.mean([x[kk] for x in xs])), 3)
                                    for kk in ("G", "F_ret", "C_S_W", "C_S_V", "dC_S", "C_S_last4")}
    summ[pol] = ent
for pol in NAMES:
    cs = [x for x in choosers if x["policy"] == pol]
    ent = {}
    for reg in ("S", "R"):
        for grp, cond in (("exposed", lambda x: x["seen_S_reversal"] > 0), ("unexposed", lambda x: x["seen_S_reversal"] == 0)):
            xs = [x for x in cs if x["regime"] == reg and cond(x)]
            if not xs:
                continue
            m = lambda kk: round(float(np.mean([x[kk] for x in xs if x[kk] is not None])), 3)
            ent[f"{reg}|{grp}"] = {"n": len(xs), "seen_S": m("seen_S_reversal"),
                                   "ref_S_W": m("ref_S_W"), "ref_S_first": m("ref_S_first"), "ref_S_last": m("ref_S_last"),
                                   "llm_S_W": m("llm_S_W"), "llm_S_first": m("llm_S_first"), "llm_S_last": m("llm_S_last")}
        for hist in ("A", "P"):
            xs = [x for x in cs if x["regime"] == reg and x["history"] == hist and not x["chooser_is_focal"]]
            m = lambda kk: round(float(np.mean([x[kk] for x in xs if x[kk] is not None])), 3)
            ent[f"{reg}|{hist}|focal_beliefs"] = {"n": len(xs), "ref_postF_eq_end": m("ref_postF_eq_end"),
                                                  "llm_stated_F_eq_end": m("llm_stated_F_eq_end"),
                                                  "ref_F_W": m("ref_F_W"), "llm_F_W": m("llm_F_W")}
    summ[pol + "|choosers"] = ent
covs = defaultdict(lambda: defaultdict(list))
for x in worlds:
    for ep, v in x["coverage"].items():
        covs[x["policy"]][str(ep)].append(v)
summ["coverage_mean"] = {p: {ep: round(float(np.mean(v)), 3) for ep, v in d.items()} for p, d in covs.items()}
print(json.dumps(summ, indent=1))
