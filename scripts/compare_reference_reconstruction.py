"""Compare an independent reconstruction of the reference learners with the withheld production outputs (log 10.27).

Inputs follow the packet README: reference worlds as {world: {"choices", "probes", "judgments"}}, shadow histories as
{name: {"greedy": {"mean", "low", "high"}, "change_aware": {...}}}. Choices, judgments, probe checks and probe interval
grid points are compared exactly (grid points to 1e-9), posterior means and p_A to an absolute tolerance of 1e-9.
Every difference is listed, and nothing is reconciled automatically.
Usage: python3 -I scripts/compare_reference_reconstruction.py WORLDS_SUBMITTED SHADOW_SUBMITTED WITHHELD_DIR OUT_JSON
"""
import json
import sys
from pathlib import Path

TOL = 1e-9


def close(a, b):
    return abs(float(a) - float(b)) <= TOL


def compare_worlds(sub, ref):
    out = {"missing_worlds": sorted(set(ref) - set(sub)), "extra_worlds": sorted(set(sub) - set(ref)), "worlds": {}}
    for w in sorted(set(ref) & set(sub)):
        r, s, res = ref[w], sub[w], {}
        rc = {(e, i): sorted(js) for e, i, js in r["choices"]}
        sc = {(int(e), int(i)): sorted(int(j) for j in js) for e, i, js in s.get("choices", [])}
        res["choices"] = {"n_production": len(rc), "n_submitted": len(sc), "missing": len(set(rc) - set(sc)),
                          "mismatch": [[*k, rc[k], sc[k]] for k in sorted(set(rc) & set(sc)) if rc[k] != sc[k]][:50]}
        rp = {(e, i, j): (p, lo, hi, c) for e, i, j, p, lo, hi, c in r["probes"]}
        sp = {(int(e), int(i), int(j)): (p, lo, hi, c) for e, i, j, p, lo, hi, c in s.get("probes", [])}
        bad = []
        for k in sorted(set(rp) & set(sp)):
            a, b = rp[k], sp[k]
            fields = [n for n, x, y in zip(("p", "low", "high"), a[:3], b[:3]) if not close(x, y)]
            if int(a[3]) != int(b[3]):
                fields.append("checks")
            if fields:
                bad.append([*k, fields, list(a), list(b)])
        res["probes"] = {"n_production": len(rp), "n_submitted": len(sp), "missing": len(set(rp) - set(sp)),
                         "n_mismatch": len(bad), "mismatch": bad[:50]}
        rj = {(e, i): (j, pa) for e, i, j, pa in r["judgments"]}
        sj = {(int(e), int(i)): (int(j), pa) for e, i, j, pa in s.get("judgments", [])}
        badj = [[*k, list(rj[k]), list(sj[k])] for k in sorted(set(rj) & set(sj))
                if rj[k][0] != sj[k][0] or not close(rj[k][1], sj[k][1])]
        res["judgments"] = {"n_production": len(rj), "n_submitted": len(sj), "missing": len(set(rj) - set(sj)),
                            "n_mismatch": len(badj), "mismatch": badj[:50]}
        res["choices"]["n_mismatch"] = sum(1 for k in set(rc) & set(sc) if rc[k] != sc[k])
        out["worlds"][w] = res
    return out


def compare_shadow(sub, ref):
    out = {"missing": sorted(set(ref) - set(sub)), "histories": {}}
    for h in sorted(set(ref) & set(sub)):
        res = {}
        for pol in ("greedy", "change_aware"):
            for f in ("mean", "low", "high"):
                a, b = ref[h][pol][f], sub[h].get(pol, {}).get(f)
                if b is None:
                    res[f"{pol}.{f}"] = "missing"
                    continue
                cells = [(i, j) for i in range(len(a)) for j in range(len(a[i]))]
                bad = [[i, j, a[i][j], b[i][j]] for i, j in cells if not close(a[i][j], b[i][j])]
                res[f"{pol}.{f}"] = {"n": len(cells), "n_mismatch": len(bad), "mismatch": bad[:20]}
        out["histories"][h] = res
    return out


if __name__ == "__main__":
    ws, ss, wd, outp = sys.argv[1:5]
    wd = Path(wd)
    rw = json.loads((wd / "reference_world_outputs.json").read_text())
    rs = json.loads((wd / "shadow_outputs.json").read_text())
    res = {"worlds": compare_worlds(json.loads(Path(ws).read_text()), rw),
           "shadow": compare_shadow(json.loads(Path(ss).read_text()), rs), "tolerance": TOL}
    tot = {"choices": 0, "probes": 0, "judgments": 0, "missing": 0}
    for r in res["worlds"]["worlds"].values():
        for k in ("choices", "probes", "judgments"):
            tot[k] += r[k]["n_mismatch"]
            tot["missing"] += r[k]["missing"]
    tot["missing_worlds"] = len(res["worlds"]["missing_worlds"])
    tot["shadow_mismatch"] = sum(v["n_mismatch"] if isinstance(v, dict) else 1
                                 for h in res["shadow"]["histories"].values() for v in h.values())
    tot["missing_shadow"] = len(res["shadow"]["missing"])
    res["totals"] = tot
    res["passed"] = all(v == 0 for v in tot.values())
    Path(outp).write_text(json.dumps(res, indent=1))
    print(json.dumps({"totals": tot, "passed": res["passed"]}, indent=1))
