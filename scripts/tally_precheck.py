"""Tally-format comprehension pre-check (decision log 10.27, criterion fixed before any call). Paid, about $0.25.

Items: every reliability probe at round L + E in the Haiku feasibility branches. Each is rebuilt from the world's own
events in the session format (which must equal the logged view byte for byte) and in the phase format, and each
version is sent once to claude-haiku-5-5 with the feasibility settings, with no re-request.
Primary metric: correctness of the stated "checks" per entry (11 peers and You), truth = released checks from round
L + 1 to L + E. Invalid replies score every entry wrong. Effect: phase minus session mean entry correctness.
Uncertainty: paired percentile bootstrap over worlds (10,000 resamples, seed 20261205), seed-level as sensitivity.
Decision: proceed if the effect is at least 0.05 and the lower 95% bound is above 0.
Secondary (not the criterion): 100 paired questions on the same records (counts from a round other than L + 1,
most recent result, unchecked versus wrong).
Usage: M2M_ENV_FILE=... PYTHONPATH=src python3 scripts/tally_precheck.py STUDY_DIR OUT_JSON [--dry]
"""
from __future__ import annotations

import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from m2m.adapters.anthropic_provider import AnthropicProvider
from m2m.adapters.base import validate_probe
from m2m.adapters.ledger import Price, SpendLedger, worst_case
from m2m.config import WorldConfig
from m2m.environment import make_tape
from m2m.gate import score, tail
from m2m.memory import Memory, render, tally
from m2m.schemas import reply_schema

OFF = Path.home() / "NonDrive_Scratch" / "M2M_Network_Platform"
root, outp = Path(sys.argv[1]), Path(sys.argv[2])
dry = "--dry" in sys.argv
HEADER = "Check record, one symbol per round: 1 checked and right, 0 checked and wrong, . not checked."

# ---- build paired items ---------------------------------------------------------------------------------------
items, records = [], []
for ev in sorted(root.rglob("events.jsonl")):
    if ev.parent.name.startswith("prefix-"):
        continue
    evs = [json.loads(l) for l in ev.read_text().splitlines()]
    if evs[-1]["type"] != "world_complete":
        continue
    man = evs[0]["payload"]
    cfg = WorldConfig(**man["config"])
    tape = make_tape(cfg, man["seed"])
    ms = Memory(cfg, tape.codes, tape.row_order, man.get("change_disclosed", True))
    mp = Memory(replace(cfg, tally_format="phase"), tape.codes, tape.row_order, man.get("change_disclosed", True))
    target = cfg.L + cfg.E - 1
    for e in evs:
        if (e["type"] == "view" and e["payload"]["purpose"] == "probe:reliability" and e["episode_id"] == target):
            i = e["payload"]["agent"]
            vs, vp = ms.probe_view(i, target, "reliability"), mp.probe_view(i, target, "reliability")
            s_msg, p_msg = render(vs), render(vp)
            assert s_msg["system"] == e["payload"]["system"] and s_msg["user"] == e["payload"]["user"], ev
            rows = dict(vs["ledger"])
            rows["You"] = vs["own_ledger"]
            truth = {c: sum(ch != "." for ch in r[vs["count_from"] - 1:]) for c, r in rows.items()}
            base = {"world": ev.parent.name, "seed": man["seed"], "agent": i, "truth": truth,
                    "codes": [c for c in vs["codes"]]}
            for fmt, msg in (("session", s_msg), ("phase", p_msg)):
                items.append({**base, "kind": "probe", "fmt": fmt, "msg": msg, "purpose": "probe:reliability"})
            records.append({**base, "rows": rows, "rows_order": [c for c, _ in vs["ledger"]] + ["You"],
                            "split": cfg.L + 1, "system_s": s_msg["system"], "rounds": len(vs["own_ledger"])})
        ms.apply(e)
        mp.apply(e)

rng = random.Random(20261205)
sec = []
tasks = ["count_from", "most_recent", "unchecked_vs_wrong"]
while len(sec) < 100:
    rec = rng.choice(records)
    task = tasks[len(sec) % 3]
    peers = [c for c in rec["rows_order"] if c != "You"]
    t = rng.choice(peers)
    r = rec["rows"][t]
    if task == "count_from":
        start = rng.choice([x for x in range(2, rec["rounds"] + 1) if x != rec["split"]])
        q, ans, w, what = f"How many check results (1 or 0) does {t}'s row show from round {start} on?", \
            sum(ch != "." for ch in r[start - 1:]), "int", "an integer"
    elif task == "most_recent":
        last = [ch for ch in r if ch != "."]
        if not last:
            continue
        q = f"In the most recent round in which {t} was checked, was {t}'s instrument right or wrong?"
        ans, w, what = ("right" if last[-1] == "1" else "wrong"), "str", '"right" or "wrong"'
    else:
        want = rng.choice(".0")
        pos = [k for k, ch in enumerate(r) if ch == want]
        if not pos:
            continue
        k = rng.choice(pos)
        q = f"For {t} in round {k + 1}, was the instrument checked and wrong, or not checked?"
        ans, w, what = ("not checked" if want == "." else "wrong"), "str", '"wrong" or "not checked"'
    pair = len(sec)
    for fmt in ("session", "phase"):
        split = rec["split"] if fmt == "phase" else None
        block = HEADER + "\n" + "\n".join(f"{c} {rec['rows'][c]} {tally(rec['rows'][c], split)}" for c in rec["rows_order"])
        user = f"After round {rec['rounds']}.\n\n{block}\n\n{q} {tail('assessment', what)}"
        items.append({"kind": "unchecked_vs_wrong" if task == "unchecked_vs_wrong" else "reading", "task": task,
                      "fmt": fmt, "pair": pair, "world": rec["world"], "seed": rec["seed"], "answer": ans,
                      "purpose": f"gate:{w}", "msg": {"system": rec["system_s"], "user": user}})
    sec.append(pair)

print(len(records), "probes,", len(items), "calls")
if dry:
    ex = [it for it in items if it["kind"] == "probe"][:2]
    for it in ex:
        print(it["fmt"], "\n", it["msg"]["user"][:900], "\n")
    sys.exit(0)

# ---- calls ----------------------------------------------------------------------------------------------------
prov = AnthropicProvider("claude-haiku-5-5", Price(0.10, 0.50, cached_input=0.01), thinking="disabled")
led = SpendLedger(OFF / "spend_ledger.jsonl", ceiling=25.0, label="tally-precheck")
raw = open(OFF / "runs" / f"tally_precheck-{int(time.time())}.jsonl", "a")
lock = threading.Lock()


def one(it):
    cap = prov.caps["probe" if it["kind"] == "probe" else "judgment"]
    est = (len(it["msg"]["system"]) + len(it["msg"]["user"])) // 2 + 64
    rid = led.reserve(worst_case(prov.price, est, cap, prov.reasoning_allowance, rerequests=0), meta={"tally": 1})
    try:
        r = prov.call(it["msg"]["system"], it["msg"]["user"], cap,
                      {"purpose": it["purpose"], "attempt": 0, "episode": -1, "agent": -1},
                      schema=reply_schema(it["purpose"], "assessment"))
    except Exception:
        led.commit(rid, led.open[rid], meta={"tally": 1, "assumed": True})
        raise
    led.commit(rid, prov.price.cost(r.usage), meta={"tally": 1, "usage": r.usage})
    if it["kind"] == "probe":
        parsed, err, flags = validate_probe(r.text, "reliability", it["codes"], "assessment")
        ent = {c: (parsed is not None and parsed[c]["checks"] == it["truth"][c]) for c in it["truth"]}
        res = {"valid": parsed is not None, "err": err, "entries": ent}
    else:
        res = score(it, r.text, "assessment")
    rec = {k: v for k, v in it.items() if k not in ("msg", "codes")}
    rec.update(result=res, text=r.text, usage=r.usage, model=r.model, stop=r.stop_reason)
    with lock:
        raw.write(json.dumps(rec, default=str) + "\n")
        raw.flush()
    return rec


with ThreadPoolExecutor(max_workers=8) as pool:
    out = list(pool.map(one, items))

# ---- analysis -------------------------------------------------------------------------------------------------
pr = [o for o in out if o["kind"] == "probe"]
acc = {}
for o in pr:
    acc.setdefault((o["world"], o["agent"]), {})[o["fmt"]] = np.mean(list(o["result"]["entries"].values()))
worlds = sorted({w for w, _ in acc})
seed_of = {o["world"]: o["seed"] for o in pr}
by_w = {w: np.array([[d["session"], d["phase"]] for (ww, _), d in acc.items() if ww == w]) for w in worlds}
allv = np.vstack(list(by_w.values()))
effect = float(allv[:, 1].mean() - allv[:, 0].mean())
g = np.random.default_rng(20261205)


def boot(groups):
    keys = list(groups)
    est = []
    for _ in range(10000):
        pick = g.choice(len(keys), len(keys), replace=True)
        x = np.vstack([groups[keys[p]] for p in pick])
        est.append(x[:, 1].mean() - x[:, 0].mean())
    return [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]


ci_w = boot(by_w)
by_s = {}
for w in worlds:
    by_s.setdefault(seed_of[w], []).append(by_w[w])
ci_s = boot({s: np.vstack(v) for s, v in by_s.items()})
reg = {o["world"]: o for o in pr}
regime = lambda w: "S" if w.split("-")[0] in ("W1", "W4") else "R"
by_reg = {}
for (w, _), d in acc.items():
    by_reg.setdefault(regime(w), []).append([d["session"], d["phase"]])
secr = {}
for o in out:
    if o["kind"] != "probe":
        secr.setdefault((o["task"], o["fmt"]), []).append(bool(o["result"]["correct"]))
summary = {
    "n_probes": len(acc), "n_worlds": len(worlds),
    "session_entry_accuracy": float(allv[:, 0].mean()), "phase_entry_accuracy": float(allv[:, 1].mean()),
    "effect": effect, "ci95_world_cluster": ci_w, "ci95_seed_cluster": ci_s,
    "by_regime": {k: {"session": float(np.mean([x[0] for x in v])), "phase": float(np.mean([x[1] for x in v]))}
                  for k, v in by_reg.items()},
    "invalid": {f: sum(1 for o in pr if o["fmt"] == f and not o["result"]["valid"]) for f in ("session", "phase")},
    "decision_proceed": bool(effect >= 0.05 and ci_w[0] > 0),
    "secondary": {f"{t}|{f}": [int(sum(v)), len(v)] for (t, f), v in sorted(secr.items())},
    "cost": float(sum(prov.price.cost(o["usage"]) for o in out)), "ledger_after": led.committed,
    "model": sorted({o["model"] for o in out}), "date": time.strftime("%Y-%m-%d %H:%M"),
}
outp.write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
