"""Evidence inventory of the prespecified diagnostic outcomes (final review item 10, decision log 10.52).

Status: supplementary and descriptive. Written after the final evaluation report, at GPT's request in its final
independent review, to compile outcomes the frozen protocol lists as "secondary, reported" (protocol section 4:
the mechanism outcomes of r3 8.3, the reversal outcomes of r3 8.4, and selection quality and judgment accuracy of
r3 8.6) but which the frozen analysis script does not summarize. No model calls. No outcome here is classified,
look-adjusted or used to revise a registered result. Intervals are ordinary 95% seed-block bootstrap intervals,
with the seed as the unit, as in the frozen script.

Inputs are the stored evaluation worlds and the stored reference-learner worlds that the frozen analysis ran on the
same seeds. Per-world quantities come from the platform's own functions (m2m.analysis.world_from_events and
evaluation_analysis.world_row), so definitions are those of r3 and the platform, unchanged.

Usage: PYTHONPATH=src:scripts python3 scripts/evidence_inventory.py HAIKU_STUDY TERRA_STUDY REF_ROOT OUT_JSON
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from m2m.analysis import world_from_events
from evaluation_analysis import label, world_row
from m2m.config import WorldConfig

CORE = ["W1", "W2", "W4", "W5", "W1@phase", "W2@phase", "W4@phase", "W5@phase"]
NET = ["G", "H_W", "O_W", "persist_W", "coverage"]
REV = ["U", "U_rel", "F_ret", "dC_S", "displaced", "rmst_disp", "H_V", "regret_V", "regret_V_valid"]
JUDG = ["acc_advantage", "acc_equalization", "acc_reversal", "acc_weighted"]
PAIRED = ["llm", "matched", "matched_ca", "oracle", "brier_matched", "brier_oracle", "agree_matched"]
B = 10000
RNG = np.random.default_rng(20261207)


def read(p):
    with open(p) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def boot(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 2:
        return {"n": int(len(x)), "estimate": float(x.mean()) if len(x) else None}
    idx = RNG.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return {"n": int(len(x)), "estimate": float(x.mean()), "sd_seed": float(x.std(ddof=1)),
            "boot95": [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]}


def llm_worlds(study):
    out = defaultdict(dict)   # (label) -> seed -> row
    for ev in sorted(Path(study).rglob("events.jsonl")):
        if ev.parent.name.startswith("prefix-"):
            continue
        evs = read(ev)
        if evs[-1]["type"] != "world_complete":
            continue
        cfg = WorldConfig(**evs[0]["payload"]["config"])
        lab = label(cfg)
        if lab not in CORE:
            continue
        row = dict(world_row(evs)["row"])
        jd = world_from_events(evs)["judgments"]
        for k in JUDG:
            row[k] = jd.get(k)
        for k in PAIRED:
            row["paired_" + k] = jd.get("paired", {}).get(k)
        out[lab].setdefault(evs[0]["payload"]["seed"], []).append(row)
    return {lab: {s: {k: float(np.nanmean([r[k] for r in rs if r.get(k) is not None]))
                      if any(r.get(k) is not None for r in rs) else None for k in rs[0]}
                  for s, rs in d.items()} for lab, d in out.items()}


def ref_worlds(root):
    out = defaultdict(dict)   # (learner, cell) -> seed -> row
    for ev in sorted(Path(root).rglob("events.jsonl")):
        evs = read(ev)
        p = evs[0]["payload"]
        kind = p["agent"].split(":", 1)[1]
        name = kind + (f"_h{round(1 / p['hazard'])}" if kind == "change_aware" else "")
        if name not in ("greedy", "thompson", "change_aware_h20"):
            continue
        out[(name, p["cell"])][p["seed"]] = world_row(evs)["row"]
    return out


def summarize(fam, study, refroot):
    L = llm_worlds(study)
    R = ref_worlds(refroot)
    res = {"cells": {}, "contrasts": {}, "excess_vs_learner": {}}
    for lab in CORE:
        d = L.get(lab, {})
        res["cells"][lab] = {k: boot([v.get(k) for v in d.values()]) for k in NET + REV + JUDG}
        res["cells"][lab].update({"paired_" + k: boot([v.get("paired_" + k) for v in d.values()]) for k in PAIRED})
        res["cells"][lab]["paired_llm_minus_matched"] = boot(
            [v["paired_llm"] - v["paired_matched"] for v in d.values()
             if v.get("paired_llm") is not None and v.get("paired_matched") is not None])
        res["cells"][lab]["paired_llm_minus_oracle"] = boot(
            [v["paired_llm"] - v["paired_oracle"] for v in d.values()
             if v.get("paired_llm") is not None and v.get("paired_oracle") is not None])

    def con(coefs, k, fmt=""):
        cells = {c + fmt: w for c, w in coefs.items()}
        seeds = set.intersection(*[set(L.get(c, {})) for c in cells])
        vals = []
        for s in sorted(seeds):
            xs = [L[c][s].get(k) for c in cells]
            if all(x is not None and np.isfinite(x) for x in xs):
                vals.append(sum(w * x for w, x in zip(cells.values(), xs)))
        return boot(vals)

    for fmt in ("", "@phase"):
        for k in ("regret_V", "U", "U_rel", "F_ret", "displaced", "dC_S", "acc_reversal", "acc_equalization"):
            res["contrasts"][f"{k}|history_S{fmt}"] = con({"W4": 1, "W1": -1}, k, fmt)
            res["contrasts"][f"{k}|history_R{fmt}"] = con({"W5": 1, "W2": -1}, k, fmt)
            res["contrasts"][f"{k}|interaction{fmt}"] = con({"W4": 1, "W1": -1, "W5": -1, "W2": 1}, k, fmt)
            res["contrasts"][f"{k}|regime_A{fmt}"] = con({"W5": 1, "W4": -1}, k, fmt)
    for name in ("greedy", "thompson", "change_aware_h20"):
        for c in ("W1", "W2", "W4", "W5"):
            for fmt in ("", "@phase"):   # learners do not read the tally: the session reference serves both
                ref = R.get((name, c), {})
                d = L.get(c + fmt, {})
                for k in ("regret_V", "U", "displaced", "G"):
                    vals = [d[s][k] - ref[s][k] for s in sorted(set(d) & set(ref))
                            if d[s].get(k) is not None and ref[s].get(k) is not None]
                    res["excess_vs_learner"][f"{name}|{c}{fmt}|{k}"] = boot(vals)
        for c in ("W1", "W2", "W4", "W5"):
            ref = R.get((name, c), {})
            res["excess_vs_learner"][f"{name}|{c}|reference_level_regret_V"] = boot(
                [ref[s]["regret_V"] for s in sorted(ref) if s in L.get(c, {})])
    return res


if __name__ == "__main__":
    hs, ts, rr, out = sys.argv[1:5]
    res = {"status": "supplementary, descriptive (decision log 10.52)", "bootstrap": B, "rng_seed": 20261207,
           "haiku": summarize("haiku", hs, Path(rr) / "haiku"), "terra": summarize("terra", ts, Path(rr) / "terra")}
    Path(out).write_text(json.dumps(res, indent=1))
    print("written", out)
