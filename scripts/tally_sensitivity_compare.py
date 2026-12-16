"""Compare the Haiku phase-tally sensitivity blocks with the session-format Haiku blocks (decision log 10.27, 10.28).
Descriptive only: four seeds per format. Session W4 uses replicate 0, the branch matching the phase block's single W4.
Usage: PYTHONPATH=src python3 scripts/tally_sensitivity_compare.py OUT_JSON
"""
import json
import sys
from pathlib import Path

import numpy as np

A = Path("analysis/feasibility")
rows = {}
for fmt, pat in (("session", "claude-haiku-5-5-s{}-report.json"), ("phase", "tally/haiku-phase-s{}-report.json")):
    for s in (1001, 1002, 1003, 1004):
        for r in json.loads((A / pat.format(s)).read_text()):
            if r["world"].startswith("prefix-") or r["world"].endswith("-r1"):
                continue
            rows[(fmt, s, r["world"][:2])] = {"world": r["world"], **r["metrics"], "cost": r["own_cost"],
                                               "acc": r["judgments"]["acc_weighted"]}
dep = json.loads((A / "tally" / "departure_haiku_phase_vs_session.json").read_text())
dep = {d["world"]: d for d in dep}
out = {"per_seed": {}, "means": {}}
keys = ["omit_any", "omit_count_mean", "first_omit_mean", "novel_peers_eq_all", "first_ever_peers_eq_all"]
for fmt in ("session", "phase"):
    ps = []
    for s in (1001, 1002, 1003, 1004):
        G = {c: rows[(fmt, s, c)]["G"] for c in ("W1", "W2", "W4", "W5")}
        rec = {"G": G, "psi_SR": (G["W4"] - G["W1"]) - (G["W5"] - G["W2"]), "psi_A": G["W4"] - G["W5"],
               "displaced": {c: rows[(fmt, s, c)]["displaced"] for c in ("W4", "W5")},
               "regret_V": {c: rows[(fmt, s, c)]["regret_V"] for c in ("W4", "W5")},
               "coverage": {c: rows[(fmt, s, c)]["coverage"] for c in ("W4", "W5")},
               "judgment_acc": {c: rows[(fmt, s, c)]["acc"] for c in ("W4", "W5")}}
        for c in ("W4", "W5"):
            d = dep[rows[(fmt, s, c)]["world"]]
            rec[c] = {k: d.get(k) for k in keys}
        ps.append(rec)
    out["per_seed"][fmt] = ps
    m = lambda f: float(np.mean([f(r) for r in ps]))
    sd = lambda f: float(np.std([f(r) for r in ps], ddof=1))
    out["means"][fmt] = {
        "psi_SR": [m(lambda r: r["psi_SR"]), sd(lambda r: r["psi_SR"])],
        "psi_A": [m(lambda r: r["psi_A"]), sd(lambda r: r["psi_A"])],
        **{f"G_{c}": m(lambda r, c=c: r["G"][c]) for c in ("W1", "W2", "W4", "W5")},
        **{f"{k}_{c}": m(lambda r, c=c, k=k: r[c][k] or 0.0) for c in ("W4", "W5") for k in keys},
        **{f"displaced_{c}": m(lambda r, c=c: r["displaced"][c]) for c in ("W4", "W5")},
        **{f"regret_V_{c}": m(lambda r, c=c: r["regret_V"][c]) for c in ("W4", "W5")},
        **{f"judgment_acc_{c}": m(lambda r, c=c: r["judgment_acc"][c]) for c in ("W4", "W5")},
    }
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
for fmt in ("session", "phase"):
    print(fmt)
    for k, v in out["means"][fmt].items():
        print(f"  {k:28s} {v}")
    print("  psi_SR by seed", [round(r["psi_SR"], 3) for r in out["per_seed"][fmt]])
    print("  omit_count W4/W5 by seed", [(round(r["W4"]["omit_count_mean"] or 0, 2), round(r["W5"]["omit_count_mean"] or 0, 2)) for r in out["per_seed"][fmt]])
