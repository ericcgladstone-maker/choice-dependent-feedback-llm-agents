"""Failure manifest by arm (verification protocol, gate G4; decision log 10.53). Standard library only, no model calls.

For every evaluation world (prefixes included, as their own arm), counts own provider calls (calls not reused from a
prefix), re-requests (attempt > 0), calls that stopped at the output cap (stop_reason max_tokens or length),
invalid validations, fallback choices, and incomplete worlds. Each source log is verified against the frozen
final data manifest first.
Usage: python3 scripts/failure_manifest.py MANIFEST_JSON RUNS_EVALUATION_DIR OUT_JSON
"""
import hashlib, json, sys
from collections import defaultdict
from pathlib import Path

man = json.loads(Path(sys.argv[1]).read_text()); runs = Path(sys.argv[2])
arms = defaultdict(lambda: defaultdict(int)); bad = []
for rel, sha in sorted(man["event_logs"].items()):
    raw = (runs / rel).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        bad.append(rel); continue
    lines = [json.loads(l) for l in raw.split(b"\n") if l.strip()]
    cfg = lines[0]["payload"]["config"]
    fam = rel.split("/")[0]
    pre = Path(rel).parent.name.startswith("prefix-")
    arm = ("prefix-" + cfg["history"]) if pre else (cfg["cell"] + ("@phase" if cfg.get("tally_format") == "phase" else "")
                                                 + ("@plain" if cfg.get("reply_format") == "plain" else ""))
    a = arms[f"{fam}|{arm}"]
    for k in ("worlds", "complete", "own_calls", "rerequests", "stopped_at_cap", "invalid_validations", "fallback_choices"):
        a[k] += 0
    a["worlds"] += 1
    a["complete"] += lines[-1]["type"] in ("world_complete", "world_stopped")
    for e in lines:
        p = e["payload"]
        if e["type"] == "provider_call" and not str(p.get("source") or "").startswith("prefix:"):
            a["own_calls"] += 1
            a["rerequests"] += p.get("attempt", 0) > 0
            a["stopped_at_cap"] += p.get("stop_reason") in ("max_tokens", "length")
        elif e["type"] == "validation" and p.get("error"):
            a["invalid_validations"] += 1
        elif e["type"] == "choice" and p.get("fallback"):
            a["fallback_choices"] += 1
if bad:
    raise SystemExit(f"hash mismatch: {bad[:5]}")
out = {k: dict(v) for k, v in sorted(arms.items())}
Path(sys.argv[3]).write_text(json.dumps({"description": __doc__.strip(), "arms": out}, indent=1))
print(json.dumps(out, indent=0)[:4000])
