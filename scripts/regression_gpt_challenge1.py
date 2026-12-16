"""Regression check on GPT challenge set 1 (decision log 10.10 to 10.11). The set and its key live outside Drive:
~/NonDrive_Scratch/M2M_Network_Platform/gpt_fault_challenge and GPT-KEY-WITHHOLD/key.json. Passing shows that the
repairs hold. It is not an estimate of detection capability, because the repairs were made with this set known."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m2m.verify import verify_world  # noqa: E402

base = Path.home() / "NonDrive_Scratch" / "M2M_Network_Platform"
key = {k["world"]: k["event_id"] for k in json.load(open(base / "GPT-KEY-WITHHOLD" / "key.json"))}
detected, exact, false_pos = 0, 0, []
for w in sorted(p.parent for p in (base / "gpt_fault_challenge").rglob("events.jsonl")):
    pr = verify_world(w, strict_complete=not w.name.startswith("prefix"))
    if w.name in key:
        detected += bool(pr)
        exact += any(x.startswith(key[w.name] + ":") for x in pr)
    elif pr:
        false_pos.append(w.name)
print(f"detected {detected} of {len(key)}, at the keyed event {exact}, false positives {len(false_pos)} {false_pos}")
sys.exit(0 if detected == len(key) and not false_pos else 1)
