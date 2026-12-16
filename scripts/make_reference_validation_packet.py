"""Build the reference-policy validation packet for an author-independent check (decision log 10.27). No model calls.

Packet (Drive, readable by GPT and Gemini): inputs only. For each reference world, the configuration, policy kind and
hazard, the released audits in order, each chooser's own signals and delivered signals for judgments, the policy
uniforms, and the probe schedule with each probe's count_from. For two language-model branches, each chooser's
released audits (the shadow replay's input) and the check-record rows of every choice view.
Withheld (off Drive, until a reconstruction is submitted): production outputs, i.e. choices, probe responses,
judgments with p_A, and shadow-replay posteriors.
Usage: PYTHONPATH=src python3 scripts/make_reference_validation_packet.py PACKET_DIR WITHHELD_DIR [WORK_DIR]
WORK_DIR defaults to runs/u1_packet. Completed worlds there are reused, so regenerating after a policy change needs a
fresh WORK_DIR.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from m2m.config import cell
from m2m.engine import run_world
from m2m.environment import make_tape
from m2m.policies import GRID, ReferencePopulation

packet, withheld = Path(sys.argv[1]), Path(sys.argv[2])
(packet / "reference_worlds").mkdir(parents=True, exist_ok=True)
(packet / "shadow_histories").mkdir(parents=True, exist_ok=True)
withheld.mkdir(parents=True, exist_ok=True)
work = Path(sys.argv[3]) if len(sys.argv) > 3 else Path.home() / "NonDrive_Scratch" / "M2M_Network_Platform" / "runs" / "u1_packet"
AG = [("greedy", 1 / 20), ("thompson", 1 / 20), ("change_aware", 1 / 20)]
SEED = 51
out_w = {}
for kind, h in AG:
    for c in ("W1", "W2", "W4", "W5"):
        cfg = cell(c, diag="full")
        w = run_world(cfg, SEED, work, agent=f"reference:{kind}", hazard=h)
        evs = [json.loads(l) for l in (w / "events.jsonl").read_text().splitlines()]
        tape = make_tape(cfg, SEED)
        name = f"{c}-s{SEED}-{kind}" + (f"-h{round(1 / h)}" if kind == "change_aware" else "")
        rel = [[e["episode_id"], e["payload"]["recipient"], e["payload"]["peer"], e["payload"]["outcome"]]
               for e in evs if e["type"] == "audit_release"]
        sig = np.array(tape.X).tolist()
        probes = []
        for e in evs:
            if e["type"] == "view" and e["payload"]["purpose"] == "probe:reliability":
                m = re.search(r"from round (\d+) on", e["payload"]["user"])
                probes.append({"episode": e["episode_id"], "agent": e["payload"]["agent"], "count_from_round": int(m.group(1))})
        judg = [[e["episode_id"], e["payload"]["agent"]] for e in evs if e["type"] == "judgment"
                and e["payload"]["status"] == "elicited"]
        inputs = {"world": name, "policy": kind, "hazard": h if kind == "change_aware" else None,
                  "N": cfg.N, "k": cfg.k, "L": cfg.L, "E": cfg.E, "P": cfg.P, "T": cfg.T,
                  "released_audits": rel, "signals": sig, "policy_ts": tape.policy_ts.tolist(),
                  "policy_u": tape.policy_u.tolist(), "policy_coin": tape.policy_coin.tolist(),
                  "probes": probes, "judgments_elicited": judg}
        (packet / "reference_worlds" / f"{name}.json").write_text(json.dumps(inputs))
        outs = {"choices": [[e["episode_id"], e["payload"]["chooser"], e["payload"]["selected"]] for e in evs if e["type"] == "choice"],
                "probes": [], "judgments": []}
        codes = next(e["payload"] for e in evs if e["type"] == "display_codes")["codes"]
        for e in evs:
            if e["type"] == "probe" and e["payload"]["kind"] == "reliability":
                i = e["payload"]["agent"]
                invc = {cc: int(a[1:]) for a, cc in codes[f"a{i:02d}"].items()}
                invc["You"] = i
                for cc, v in e["payload"]["response"].items():
                    outs["probes"].append([e["episode_id"], i, invc[cc], v["p"], v["low"], v["high"], v["checks"]])
            elif e["type"] == "judgment" and e["payload"]["status"] == "elicited":
                outs["judgments"].append([e["episode_id"], e["payload"]["agent"], e["payload"]["judgment"], e["payload"]["p_A"]])
        out_w[name] = outs

(withheld / "reference_world_outputs.json").write_text(json.dumps(out_w))

# shadow histories: two Haiku branches
ROW = re.compile(r"^([A-Z]{2}|You) ([10.]*) \(", re.M)
H = Path.home() / "NonDrive_Scratch" / "M2M_Network_Platform" / "runs" / "feasibility" / "claude-haiku-5-5" / "block-s1002"
sh_out = {}
for wd in sorted(H.glob("W[45]-s1002-llm-*")):
    if wd.name.endswith("-r1"):
        continue
    evs = [json.loads(l) for l in (wd / "events.jsonl").read_text().splitlines()]
    c = evs[0]["payload"]["config"]
    N, L, E = c["N"], c["L"], c["E"]
    codes = next(e["payload"] for e in evs if e["type"] == "display_codes")["codes"]
    rel = [[e["episode_id"], e["payload"]["recipient"], e["payload"]["peer"], e["payload"]["outcome"]]
           for e in evs if e["type"] == "audit_release"]
    rows = []
    for e in evs:
        if e["type"] == "view" and e["payload"]["purpose"] == "choice":
            i = e["payload"]["agent"]
            invc = {cc: int(a[1:]) for a, cc in codes[f"a{i:02d}"].items()}
            invc["You"] = i
            rows.append([e["episode_id"], i, {str(invc[cc]): r for cc, r in ROW.findall(e["payload"]["user"])}])
    cell_ = evs[0]["payload"]["cell"]
    (packet / "shadow_histories" / f"haiku-{cell_}-s1002.json").write_text(json.dumps(
        {"world": wd.name, "N": N, "k": c["k"], "L": L, "E": E, "T": L + E + c["P"], "released_audits": rel,
         "choice_view_rows": rows}))
    res = {}
    for kind, h in (("greedy", 0.0), ("change_aware", 1 / 20)):
        pop = ReferencePopulation(kind, SimpleNamespace(N=N, k=c["k"], L=L, announce=False), 1, hazard=h or 1 / 20)
        for ep in range(L + E):
            pop.begin_episode(ep)
            m = np.zeros((1, N, N), dtype=bool)
            q = np.zeros((1, N, N), dtype=int)
            for (t, i, j, o) in rel:
                if t == ep:
                    m[0, i, j], q[0, i, j] = True, o
            pop.observe(m, q)
        cdf = np.cumsum(pop.post[0], -1)
        lo = GRID[np.minimum((cdf < 0.1).sum(-1), 99)]
        hi = GRID[np.minimum((cdf < 0.9).sum(-1), 99)]
        res[kind] = {"mean": pop.mean()[0].tolist(), "low": lo.tolist(), "high": hi.tolist()}
    sh_out[f"haiku-{cell_}-s1002"] = res
(withheld / "shadow_outputs.json").write_text(json.dumps(sh_out))
print(len(out_w), "reference worlds,", len(sh_out), "shadow histories")
