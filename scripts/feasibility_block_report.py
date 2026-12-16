"""Operational and descriptive summary of one feasibility block (decision log 10.22). No model calls.

Per world: own (non-reused) calls and their nominal cost, first-attempt validity, re-requests, fallbacks, truncations,
overlength assessments, and descriptive outcomes from the frozen analysis code. The two checkers are run separately.
Usage: PYTHONPATH=src python3 scripts/feasibility_block_report.py BLOCK_DIR OUT_JSON
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from m2m.analysis import switch_round_outcomes, world_from_events, interval_coverage

block, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for ev in sorted(block.rglob("events.jsonl")):
    evs = [json.loads(l) for l in ev.read_text().splitlines()]
    w = ev.parent.name
    pcs = [e["payload"] for e in evs if e["type"] == "provider_call"]
    own = [p for p in pcs if not p.get("reused")]
    vals = [e["payload"] for e in evs if e["type"] == "validation"]
    by_purpose = Counter(p["key"].split("|")[2].split(":")[0] for p in own)
    first = [v for v in vals if v["attempt"] == 0]
    r = {"world": w, "own_calls": len(own), "reused_calls": len(pcs) - len(own),
         "own_cost": round(sum(p.get("nominal_cost") or 0 for p in own), 4),
         "own_by_purpose": dict(by_purpose),
         "input_tokens": sum((p.get("usage") or {}).get("input", 0) for p in own),
         "output_tokens": sum((p.get("usage") or {}).get("output", 0) for p in own),
         "first_attempt_valid": round(sum(v["parsed"] is not None for v in first) / max(len(first), 1), 4),
         "n_first_attempts": len(first), "rerequests": sum(v["attempt"] == 1 for v in vals),
         "fallbacks": sum(e["type"] == "fallback" for e in evs),
         "truncated": sum("truncated" in (v.get("flags") or []) for v in vals),
         "assessment_over_100_words": sum(len((v.get("assessment") or "").split()) > 100 for v in vals),
         "complete": evs[-1]["type"] == "world_complete",
         "models_returned": sorted({p.get("model") for p in own if p.get("model")})}
    if not w.startswith("prefix-") and r["complete"]:
        m = world_from_events(evs)
        r["metrics"] = m["metrics"]
        r["judgments"] = {k: v for k, v in m["judgments"].items() if k != "paired"}
        r["switch_round"] = switch_round_outcomes(evs)
        r["coverage_by_probe_episode"] = interval_coverage(evs)
    rows.append(r)
out.write_text(json.dumps(rows, indent=1, default=str))
for r in rows:
    print(r["world"], r["own_calls"], r["own_cost"], r["first_attempt_valid"], r["rerequests"], r["fallbacks"],
          r["truncated"], r["complete"])
print("block own cost", round(sum(r["own_cost"] for r in rows), 4))
