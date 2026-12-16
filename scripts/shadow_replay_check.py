"""Verification of the shadow replay's information histories (decision log 10.27). No model calls.

The shadow replay (scripts/shadow_replay.py) feeds each chooser's released audits to a reference learner, bucketing
audit_release events by their episode_id, and computes selection probabilities at episode e after begin_episode(e)
and before the releases of episode e. This check replays the same events the same way and requires, for every
chooser and every choice and probe view in every world:
  1. the row the language model saw for each peer and for itself, parsed from the logged view text, equals the row
     built from the replayed releases of episodes before the view (rounds shown), symbol for symbol
  2. the learner's success and failure counts for each instrument at that moment equal the 1s and 0s of that row
  3. every audit_release event's episode_id equals its payload episode, and every recipient is a valid chooser
It uses the logged views, not memory.py, as the reference for what the language model was shown.
Usage: PYTHONPATH=src python3 scripts/shadow_replay_check.py OUT_JSON STUDY_DIR [STUDY_DIR ...]
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from m2m.policies import ReferencePopulation

ROW = re.compile(r"^([A-Z]{2}|You) ([10.]*) \(", re.M)
res = {"worlds": 0, "views": 0, "rows": 0, "row_mismatch": 0, "count_mismatch": 0, "episode_mismatch": 0,
       "problems": []}
for root in sys.argv[2:]:
    for ev in sorted(Path(root).rglob("events.jsonl")):
        if ev.parent.name.startswith("prefix-"):
            continue
        evs = [json.loads(l) for l in ev.read_text().splitlines()]
        if evs[-1]["type"] != "world_complete":
            continue
        res["worlds"] += 1
        c = evs[0]["payload"]["config"]
        N, k, L = c["N"], c["k"], c["L"]
        T = L + c["E"] + c["P"]
        codes = next(e["payload"] for e in evs if e["type"] == "display_codes")["codes"]
        inv = {i: {cc: int(a[1:]) for a, cc in codes[f"a{i:02d}"].items()} for i in range(N)}
        rel = defaultdict(list)
        views = defaultdict(list)          # episode -> [(agent, purpose, user)]
        for e in evs:
            if e["type"] == "audit_release":
                p = e["payload"]
                if p["episode"] != e["episode_id"] or not 0 <= p["recipient"] < N:
                    res["episode_mismatch"] += 1
                rel[e["episode_id"]].append((p["recipient"], p["peer"], p["outcome"]))
            elif e["type"] == "view" and e["payload"]["purpose"] in ("choice", "probe:reliability"):
                views[e["episode_id"]].append((e["payload"]["agent"], e["payload"]["purpose"], e["payload"]["user"]))
        pop = ReferencePopulation("greedy", SimpleNamespace(N=N, k=k, L=L, announce=c.get("announce", False)), 1)
        seen = {}                           # (i, j, episode) -> outcome
        for ep in range(T):
            pop.begin_episode(ep)
            for stage in ("choice", "probe:reliability"):
                if stage == "probe:reliability":
                    relm = np.zeros((1, N, N), dtype=bool)
                    Q = np.zeros((1, N, N), dtype=int)
                    for (i, j, q) in rel[ep]:
                        relm[0, i, j], Q[0, i, j] = True, q
                        seen[(i, j, ep)] = q
                    pop.observe(relm, Q)
                shown = ep if stage == "choice" else ep + 1
                for (i, purpose, user) in views[ep]:
                    if purpose != stage:
                        continue
                    res["views"] += 1
                    for code, row in ROW.findall(user):
                        j = i if code == "You" else inv[i][code]
                        exp = "".join(("1" if seen[(i, j, t)] else "0") if (i, j, t) in seen else "."
                                      for t in range(shown))
                        res["rows"] += 1
                        if row != exp:
                            res["row_mismatch"] += 1
                            res["problems"].append([ev.parent.name, ep, i, code, "row"])
                        if (pop.right[0, i, j], pop.wrong[0, i, j]) != (row.count("1"), row.count("0")):
                            res["count_mismatch"] += 1
                            res["problems"].append([ev.parent.name, ep, i, code, "counts"])
res["problems"] = res["problems"][:20]
Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
