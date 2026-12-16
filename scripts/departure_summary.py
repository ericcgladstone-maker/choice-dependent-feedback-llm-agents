"""Departure companion outcomes by cell and seed (decision log 10.26). No model calls.
Usage: PYTHONPATH=src python3 scripts/departure_summary.py OUT_JSON STUDY_DIR [STUDY_DIR ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from m2m.analysis import departure_outcomes

res = []
for root in sys.argv[2:]:
    for ev in sorted(Path(root).rglob("events.jsonl")):
        if ev.parent.name.startswith("prefix-"):
            continue
        evs = [json.loads(l) for l in ev.read_text().splitlines()]
        if evs[-1]["type"] != "world_complete":
            continue
        man = evs[0]["payload"]
        d = departure_outcomes(evs)
        d.pop("rows")
        res.append({"model": man.get("model_requested"), "world": ev.parent.name, "cell": man["cell"], "seed": man["seed"],
                    "replicate": man.get("replicate", 0), **d})
Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
for r in res:
    print(r["model"], r["cell"], r["seed"], r["replicate"], r["n_population"], "/", r["n_choosers"],
          *[f"{k}={r[k]:.3f}" if isinstance(r[k], float) else f"{k}={r[k]}" for k in
            ("omit_any", "first_omit_mean", "omit_count_mean", "first_ever_peers_eq_all", "novel_share_eq_pop", "novel_share_eq_all", "novel_peers_eq_all",
             "novel_share_rev_all", "novel_peers_rev_all")])
