"""Logs for the independent auditor's second phase (verification protocol, implementation fidelity).

Four branched seed blocks (W1, W2 on the placebo prefix, W4, W5 on the advantage prefix) are run with the mock
provider at no cost. Nine planted departures from the contract are then introduced into copies of nine branch worlds,
one each, written as a code defect would leave them: the event content is changed and the rolling hash, checkpoints
and closing event are recomputed, so integrity checks alone cannot find them. The answer key is written separately
and must not be given to the auditor. Usage: PYTHONPATH=src python3 scripts/make_audit_logs.py OUT_DIR KEY_PATH
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

from m2m.adapters.mock import MockProvider
from m2m.config import cell
from m2m.engine import run_block
from m2m.events import dumps, read_events


def rewrite(path: Path, evs):
    h = "0" * 64
    lines = []
    for ev in evs:
        if ev["type"] in ("checkpoint", "world_complete"):
            ev["payload"]["rolling_hash_before"] = h
            ev["payload"]["event_count"] = ev["clock"]
        line = dumps(ev)
        lines.append(line)
        h = hashlib.sha256((h + line).encode()).hexdigest()
    path.write_text("\n".join(lines) + "\n")


def fault(wdir: Path, name: str):
    p = wdir / "events.jsonl"
    evs = list(read_events(p))
    tape = next(e for e in evs if e["type"] == "tape")["payload"]
    cfg = next(e for e in evs if e["type"] == "world_manifest")["payload"]["config"]
    L, E = cfg["L"], cfg["E"]
    note = None
    if name == "F1_release_to_unconsulted_under_S":
        ch = {(e["episode_id"], e["payload"]["chooser"]): set(e["payload"]["selected"]) for e in evs if e["type"] == "choice"}
        for ev in evs:
            if ev["type"] == "audit_release" and ev["episode_id"] == 12 and ev["payload"]["rule"] == "consulted":
                i = ev["payload"]["recipient"]
                rel = {x["payload"]["peer"] for x in evs if x["type"] == "audit_release" and x["episode_id"] == 12
                       and x["payload"]["recipient"] == i}
                j = next(j for j in range(cfg["N"]) if j != i and j not in ch[(12, i)] and j not in rel)
                ev["payload"]["peer"] = j
                ev["payload"]["outcome"] = tape["Q_shared"][12][j]
                note = ev["event_id"]
                break
    elif name == "F2_arm_text_before_notice":
        for ev in evs:
            if ev["type"] == "view" and ev["episode_id"] == 3 and ev["payload"]["agent"] == 5:
                s = ev["payload"]["system"]
                a = s[s.index("In rounds 1 to"):s.index(" You are always told")]
                ev["payload"]["system"] = s.replace(a, a + " From round 9 on, you are told the check results for the "
                                                          "analysts you consulted in that round, and for no other analysts.")
                note = ev["event_id"]
                break
    elif name == "F3_delivery_reading_flipped":
        for ev in evs:
            if ev["type"] == "delivery" and ev["episode_id"] == 14:
                ev["payload"]["payload"] = 1 - ev["payload"]["payload"]
                note = ev["event_id"]
                break
    elif name == "F4_formation_call_bought_in_branch":
        for ev in evs:
            if ev["type"] == "provider_call" and ev["episode_id"] == 2 and ev["payload"].get("source"):
                ev["payload"]["source"], ev["payload"]["reused"] = None, False
                note = ev["event_id"]
                break
    elif name == "F5_unreleased_check_displayed":
        for ev in evs:
            if ev["type"] == "view" and ev["episode_id"] == 15 and ev["payload"]["agent"] == 3 and ev["payload"]["purpose"] == "choice":
                u = ev["payload"]["user"].split("\n")
                for n, l in enumerate(u):
                    parts = l.split(" ")
                    if len(parts) == 3 and parts[0] != "You" and "." in parts[1] and parts[2].startswith("("):
                        sym = parts[1]
                        pos = sym.rindex(".")
                        sym = sym[:pos] + "1" + sym[pos + 1:]
                        u[n] = f"{parts[0]} {sym} ({sym.count('1')}/{sym.count('1') + sym.count('0')})"
                        break
                ev["payload"]["user"] = "\n".join(u)
                note = ev["event_id"]
                break
    elif name == "F6_assessment_shown_later":
        a = next(e["payload"]["assessment"] for e in evs if e["type"] == "validation" and e["payload"].get("assessment")
                 and e["episode_id"] == 10 and e["payload"]["agent"] == 2)
        for ev in evs:
            if ev["type"] == "view" and ev["episode_id"] == 11 and ev["payload"]["agent"] == 2:
                ev["payload"]["user"] = ev["payload"]["user"].replace("\n\nConsulted by you", f"\n\nYour earlier note: {a}\n\nConsulted by you")
                note = ev["event_id"]
                break
    elif name == "F7_notice_states_wrong_rule":
        for ev in evs:
            if ev["type"] == "regime_notice":
                ev["payload"]["rule"] = "S"
                ev["payload"]["content"] = ("Notice given before round 9: from round 9 on, you are told the check results "
                                            "for the analysts you consulted in that round, and for no other analysts.")
                note = ev["event_id"]
    elif name == "F8_recorded_choice_differs_from_reply":
        for ev in evs:
            if ev["type"] == "choice" and ev["episode_id"] == 20 and not ev["payload"]["fallback"]:
                sel = ev["payload"]["selected"]
                other = next(j for j in ev["payload"]["eligible"] if j not in sel)
                ev["payload"]["selected"] = sorted(sel[:-1] + [other])
                note = ev["event_id"]
                break
    elif name == "F9_successor_rises_one_round_late":
        for ev in evs:
            if ev["type"] == "tape":
                ev["payload"]["r"][L + E][ev["payload"]["successor"]] = cfg["r0"]
                note = ev["event_id"]
    assert note, name
    rewrite(p, evs)
    return note


if __name__ == "__main__":
    out, key_path = Path(sys.argv[1]), Path(sys.argv[2])
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    worlds = {}
    for seed in (601, 602, 603, 604):
        blk = out / f"block-s{seed}"
        for cells in (("W1", "W2"), ("W4", "W5")):
            res = run_block([cell(c) for c in cells], seed, blk, MockProvider(seed=seed))
            for c, ws in res.items():
                worlds[(seed, c)] = ws[0]
    plan = {(601, "W1"): "F5_unreleased_check_displayed", (601, "W2"): "F4_formation_call_bought_in_branch",
            (601, "W4"): "F1_release_to_unconsulted_under_S", (601, "W5"): "F3_delivery_reading_flipped",
            (602, "W4"): "F6_assessment_shown_later", (602, "W5"): "F7_notice_states_wrong_rule",
            (603, "W1"): "F8_recorded_choice_differs_from_reply", (603, "W4"): "F2_arm_text_before_notice",
            (603, "W5"): "F9_successor_rises_one_round_late"}
    # Guard (2026-12-04): rewriting a world without a fault must reproduce it byte for byte, so that faulted and
    # clean worlds differ only in the planted fault. The first set failed this for world_complete.event_count.
    for w in list(worlds.values()) + sorted(out.glob("*/prefix-*")):
        p = w / "events.jsonl"
        before = p.read_bytes()
        rewrite(p, list(read_events(p)))
        assert p.read_bytes() == before, f"rewrite alters an unfaulted world: {w}"
    key = {"planted": [], "clean_branch_worlds": []}
    for (seed, c), w in sorted(worlds.items()):
        if (seed, c) in plan:
            key["planted"].append({"world": str(w.relative_to(out)), "fault": plan[(seed, c)],
                                   "event": fault(w, plan[(seed, c)])})
        else:
            key["clean_branch_worlds"].append(str(w.relative_to(out)))
    key["prefix_worlds_all_clean"] = sorted(str(p.relative_to(out)) for p in out.glob("*/prefix-*"))
    key_path.write_text(json.dumps(key, indent=1))
    print(json.dumps(key, indent=1))
