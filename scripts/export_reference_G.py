"""Export per-world G of the three primary reference learners for GPT's benchmark-interval reconstruction (G4,
decision log 10.54). No model calls.

The frozen analysis (evaluation_analysis.py) ran greedy, Thompson and change-aware learners on every evaluation seed
and core cell, and stored only interval summaries of their contrasts. This script reads the stored reference worlds
under runs/evaluation_reference/<family>/ and writes one row per world: family, learner, hazard, seed, cell,
world_id, G, source log path and the log's SHA-256. No contrast, difference or interval is written.

Provenance of G: computed by the production function evaluation_analysis.world_row (m2m.analysis.world_from_events),
the same function the frozen analysis applied to these worlds. It is therefore production-derived. GPT's independent
implementation reproduced that function's G on all 1,416 core LLM worlds (decision log 10.54).

Learners do not read the tally, so one reference world per (learner, seed, cell) serves both tally formats, as in the
frozen analysis.

Usage: PYTHONPATH=src:scripts python3 scripts/export_reference_G.py REF_ROOT OUT_CSV
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

from evaluation_analysis import world_row

PRIMARY = {("greedy", None): "greedy", ("thompson", None): "thompson", ("change_aware", 20): "change_aware_h20"}


def main(root, out_csv):
    root = Path(root)
    rows = []
    for ev in sorted(root.rglob("events.jsonl")):
        raw = ev.read_bytes()
        evs = [json.loads(l) for l in raw.split(b"\n") if l.strip()]
        p = evs[0]["payload"]
        kind = p["agent"].split(":", 1)[1]
        h = round(1 / p["hazard"]) if kind == "change_aware" else None
        name = PRIMARY.get((kind, h))
        if name is None or evs[-1]["type"] != "world_complete":
            continue
        r = world_row(evs)
        rows.append({"family": ev.relative_to(root).parts[0], "learner": name,
                     "hazard": "" if h is None else f"1/{h}", "seed": p["seed"], "seed_index": p["seed"] - 5000000,
                     "cell": p["cell"], "world_id": evs[0]["world_id"], "G": repr(float(r["row"]["G"])),
                     "source_log": str(ev.relative_to(root)), "source_sha256": hashlib.sha256(raw).hexdigest()})
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("rows", len(rows))


if __name__ == "__main__":
    main(*sys.argv[1:3])
