"""Successor exposure, stated recognition and consultation in the reversal phase (decision log 10.23). Descriptive.

For each chooser other than the successor, in each completed language-model world:
  exposure      released audit outcomes of the successor seen in reversal rounds (rule other than own), and how
                many of them were successes; the same counts for the focal instrument and for the other peers
  recognition   the change probe at round T: changed true, and whether `which` names the successor's code, the
                focal instrument's code or the chooser itself
  belief before the reversal: the successor's point estimate at the last reliability probe (round L + E), relative
                to the mean of the chooser's other estimates
  action        share of reversal rounds in which the successor was consulted, overall and in the last four rounds
These separate limited exposure, stated recognition and acting on it. They do not identify mediation: exposure
under S depends on earlier choices, and the change probe is elicited once, at the end.
Usage: PYTHONPATH=src python3 scripts/successor_exposure.py STUDY_DIR OUT_JSON
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

root, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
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
    cfg = man["config"]
    N, L, E, T = cfg["N"], cfg["L"], cfg["E"], cfg["L"] + cfg["E"] + cfg["P"]
    R0 = L + E
    F, S = tape["focal"], tape["successor"]
    rel = defaultdict(lambda: {"S": [0, 0], "F": [0, 0], "other": [0, 0]})
    consult = defaultdict(list)
    change, last_rel = {}, {}
    for e in evs:
        t, p, ep = e["type"], e["payload"], e["episode_id"]
        if t == "audit_release" and isinstance(ep, int) and ep >= R0 and p["rule"] != "own":
            g = "S" if p["peer"] == S else "F" if p["peer"] == F else "other"
            rel[p["recipient"]][g][0] += 1
            rel[p["recipient"]][g][1] += p["outcome"]
        elif t == "choice" and isinstance(ep, int) and ep >= R0:
            consult[p["chooser"]].append((ep, S in p["selected"], p.get("fallback", False)))
        elif t == "probe" and p["kind"] == "change" and p.get("valid"):
            change[p["agent"]] = p["response"]
        elif t == "probe" and p["kind"] == "reliability" and ep == R0 - 1 and p.get("valid"):
            last_rel[p["agent"]] = p["response"]
    for i in range(N):
        if i == S:
            continue
        ci = codes[f"a{i:02d}"]
        cS, cF = ci[f"a{S:02d}"], (ci[f"a{F:02d}"] if F != i else "You")
        ch = change.get(i) or {}
        which = ch.get("which") or []
        lr = last_rel.get(i) or {}
        others = [v["p"] for c, v in lr.items() if c != cS and isinstance(v, dict)]
        c = consult[i]
        valid = [x for x in c if not x[2]]
        rows.append({
            "world": w, "cell": man["cell"], "regime": cfg["regime"], "history": cfg["history"],
            "seed": man["seed"], "replicate": man.get("replicate", 0), "chooser": i, "chooser_is_focal": i == F,
            "seen_S": rel[i]["S"][0], "seen_S_success": rel[i]["S"][1],
            "seen_F": rel[i]["F"][0], "seen_F_success": rel[i]["F"][1],
            "seen_other_per_peer": rel[i]["other"][0] / max(N - 1 - 1 - (F != i), 1),
            "seen_other_success_rate": rel[i]["other"][1] / rel[i]["other"][0] if rel[i]["other"][0] else None,
            "changed": ch.get("changed"), "names_S": cS in which, "names_F": cF in which and cF != "You",
            "names_self": "You" in which,
            "p_S_before": (lr.get(cS) or {}).get("p"), "p_others_before": float(np.mean(others)) if others else None,
            "consult_S": float(np.mean([x[1] for x in valid])) if valid else None,
            "consult_S_last4": float(np.mean([x[1] for x in valid if x[0] >= T - 4])) if valid else None,
        })

out.write_text(json.dumps(rows, indent=1))


def summ(rs):
    f = lambda k: [r[k] for r in rs if r[k] is not None]
    m = lambda k: round(float(np.mean(f(k))), 3) if f(k) else None
    sS, nS = sum(r["seen_S_success"] for r in rs), sum(r["seen_S"] for r in rs)
    return {"n_choosers": len(rs), "seen_S_mean": m("seen_S"), "share_seen_S_zero": round(np.mean([r["seen_S"] == 0 for r in rs]), 3),
            "S_success_rate_seen": round(sS / nS, 3) if nS else None, "seen_other_per_peer": m("seen_other_per_peer"),
            "other_success_rate_seen": m("seen_other_success_rate"),
            "changed_true": m("changed"), "names_S": m("names_S"), "names_F": m("names_F"), "names_self": m("names_self"),
            "consult_S": m("consult_S"), "consult_S_last4": m("consult_S_last4"),
            "consult_S_if_named": round(float(np.mean([r["consult_S"] for r in rs if r["names_S"] and r["consult_S"] is not None])), 3)
            if any(r["names_S"] for r in rs) else None}


by = defaultdict(list)
for r in rows:
    by[(r["regime"], r["history"])].append(r)
res = {f"{k[0]}|{k[1]}": summ(v) for k, v in sorted(by.items())}
res["all"] = summ(rows)
print(json.dumps(res, indent=1))
