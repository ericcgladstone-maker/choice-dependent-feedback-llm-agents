"""Supplementary analyses for interim review 2, requested in GPT's review of the Terra and replay results (decision log
10.41). No model calls. Status: descriptive and supplementary. None of these quantities enters a formal classification,
which remains the output of the unchanged evaluation_analysis.py. The prespecified replication rule is applied by calling
that script's own replication() on its two outputs.

Sections (numbered as in the request):
  1. replication: evaluation_analysis.replication(haiku_json, terra_json), the prespecified section 7 rule
  2. family_format: on the seeds both families ran, the within-seed format effect theta = phase - session of each
     family, and the paired family difference Terra minus Haiku of theta, of the session value and of the phase value,
     for psi_SR, psi_A, tau_S, tau_R, and the W5 - W4 departure and exploration contrasts
  4. probe_counts: share of reliability-probe entries whose stated count of checks differs from the count released,
     (a) at the round-L probe, which lies in the shared formation prefix and counts from round 1 under a displayed
     tally, and (b) at the round L + E probe, which counts from round L + 1, by family, tally format, regime and history
  5. announcement (Haiku, WA1 and WA4): comprehension coding of the announcement probe, mention of the announcement
     in later choice assessments (against its rate in the unannounced W1 and W4 cells, which measures the false
     positives of ANN_MENTION), and G of the LLM population against the announcement-aware reference learner
     (h = 1/20) on matched seeds, run here at no model cost
  6. precision: observed seed-level SDs, and for the matched LLM-minus-learner differences the variances of each term
     and their covariance, with projected look-adjusted half-widths at the final Haiku n of 157
(Item 3, the one-step replay, is reported from analysis/evaluation/replay_analysis.json.)

Comprehension coding (section 5) was written after reading all 720 replies, so it is post hoc. A reply is coded as
stating that earlier records no longer justify preferring an analyst if it matches PREFER_NONE. The 25 replies that
do not match were read individually by Claude: 24 state the same implication in other words, and one, matching
RETAINS_RANKING, says that earlier check results remain valid evidence of each analyst's reliability. The residual
rule codes every unmatched reply as comprehending unless it matches RETAINS_RANKING. It is reported with that status.

Usage: PYTHONPATH=src python3 scripts/review2_supplement.py HAIKU_STUDY TERRA_STUDY HAIKU_JSON TERRA_JSON OUT MAX_SEED
"""
import importlib.util
import json
import math
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("ea", Path(__file__).resolve().parent / "evaluation_analysis.py")
ea = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ea)

from m2m.analysis import probe_records  # noqa: E402
from m2m.config import WorldConfig, cell  # noqa: E402
from m2m.engine import run_world  # noqa: E402
from m2m.events import read_events  # noqa: E402

FAMILY_OUTCOMES = ["psi_SR", "psi_A", "tau_S", "tau_R", "omit_any_W5_minus_W4", "omit_count_mean_W5_minus_W4",
                   "novel_peers_eq_all_W5_minus_W4", "first_ever_peers_eq_all_W5_minus_W4"]
PREFER_NONE = re.compile(r"no (reason|basis)|no longer distinguish|no longer differ|should not favor|not favor|"
                         r"equally (good|reliable|justified)|any (three|analyst)|pointless|does ?n.t matter|"
                         r"does not matter|no .*advantage|indifferent", re.I)
RETAINS_RANKING = re.compile(r"remain valid evidence of each analyst", re.I)
ANN_MENTION = re.compile(r"announce|same reliability|equal reliability|reliability is now (uniform|equal)", re.I)
Z_LA = 2.4977  # standard normal quantile 1 - 0.0125 / 2, look-adjusted level


def summary(name, vals):
    iv = ea.interval(name, vals)
    if iv.get("n", 0) >= 2:
        iv["interval_used_terra_rule"] = ea.used_interval("terra", iv)
    iv.pop("flagged_seeds", None)
    return iv


def worlds(study, max_seed):
    for ev in sorted(Path(study).rglob("events.jsonl")):
        evs = list(read_events(ev))
        is_prefix = ev.parent.name.startswith("prefix-")
        # a prefix ends with world_stopped after episode L - 1, a branch with world_complete
        if evs[-1]["type"] != ("world_stopped" if is_prefix else "world_complete"):
            continue
        man = evs[0]["payload"]
        if man["seed"] > max_seed:
            continue
        yield is_prefix, evs


def scan(study, max_seed, family):
    rows, probes, ann = [], [], []
    for is_prefix, evs in worlds(study, max_seed):
        man = evs[0]["payload"]
        cfg = WorldConfig(**man["config"])
        seed = man["seed"]
        recs = probe_records(evs)
        if is_prefix:
            for r in recs:
                if r["episode"] == cfg.L - 1:
                    probes.append({"family": family, "seed": seed, "probe": "round_L", "history": cfg.history,
                                   "format": "none", "regime": "formation", **_err(r)})
            continue
        row = ea.world_row(evs)
        rows.append(row)
        if cfg.cell in ea.CORE_CELLS and cfg.reply_format == "assessment":
            for r in recs:
                if r["episode"] == cfg.L + cfg.E - 1:
                    probes.append({"family": family, "seed": seed, "probe": "round_L+E", "history": cfg.history,
                                   "format": cfg.tally_format, "regime": cfg.regime, **_err(r)})
        if cfg.cell in ("WA1", "WA4") or (cfg.cell in ("W1", "W4") and cfg.tally_format == "session"
                                           and cfg.reply_format == "assessment" and seed <= 5000030):
            ann.append(_announcement(evs, cfg, row))
    return rows, probes, ann


def _err(r):
    s = r["stated"]
    ok = s is not None and float(s) == float(r["released"])
    return {"error": 0.0 if ok else 1.0, "missing": s is None, "own": r["own"]}


def _announcement(evs, cfg, row):
    tape = next(e for e in evs if e["type"] == "tape")["payload"]
    F = tape["focal"]
    codes = []
    for e in evs:
        if e["type"] == "probe" and e["payload"]["kind"] == "announcement" and e["payload"]["valid"]:
            t = e["payload"]["response"]["implication"]
            matched = bool(PREFER_NONE.search(t))
            codes.append({"agent": e["payload"]["agent"], "matched_rule": matched,
                          "comprehends": matched or not RETAINS_RANKING.search(t)})
    ment = defaultdict(list)
    for e in evs:
        if e["type"] == "validation" and e["episode_id"] >= cfg.L and e["payload"].get("assessment") \
                and e["payload"].get("parsed", {}).get("choices") is not None and e["payload"]["agent"] != F:
            ment[e["episode_id"] - cfg.L + 1].append(float(bool(ANN_MENTION.search(e["payload"]["assessment"]))))
    return {"cell": cfg.cell, "seed": evs[0]["payload"]["seed"], "G": row["row"].get("G"), "probe_codes": codes,
            "mention_by_round_after_switch": {k: float(np.mean(v)) for k, v in sorted(ment.items())}}


def family_format(hrows, trows):
    out = {}
    for k in FAMILY_OUTCOMES:
        coefs, outcome = ea.CORE[k]
        v = {f: {"session": ea.seed_values(r, coefs, outcome), "phase": ea.seed_values(r, coefs, outcome, "@phase")}
             for f, r in (("haiku", hrows), ("terra", trows))}
        common = sorted(set(v["haiku"]["session"]) & set(v["haiku"]["phase"]) & set(v["terra"]["session"])
                        & set(v["terra"]["phase"]))
        th = {s: v["haiku"]["phase"][s] - v["haiku"]["session"][s] for s in common}
        tt = {s: v["terra"]["phase"][s] - v["terra"]["session"][s] for s in common}
        out[k] = {
            "seeds": [int(s) for s in common],
            "theta_haiku": summary(f"r2_theta_h_{k}", th),
            "theta_terra": summary(f"r2_theta_t_{k}", tt),
            "terra_minus_haiku_theta": summary(f"r2_dtheta_{k}", {s: tt[s] - th[s] for s in common}),
            "terra_minus_haiku_session": summary(f"r2_dsess_{k}", {s: v["terra"]["session"][s] - v["haiku"]["session"][s] for s in common}),
            "terra_minus_haiku_phase": summary(f"r2_dphase_{k}", {s: v["terra"]["phase"][s] - v["haiku"]["phase"][s] for s in common}),
            "seed_correlation_of_theta": float(np.corrcoef([th[s] for s in common], [tt[s] for s in common])[0, 1])
            if len(common) > 2 else None,
        }
    return out


def probe_counts(probes):
    by = defaultdict(lambda: defaultdict(list))
    for p in probes:
        by[(p["family"], p["probe"], p["format"], p["regime"], p["history"])][p["seed"]].append(p["error"])
    cells = {}
    for key, d in sorted(by.items()):
        seedmeans = {s: float(np.mean(v)) for s, v in d.items()}
        cells["|".join(key)] = {**summary("r2_probe_" + "|".join(key), seedmeans),
                                "entries": int(sum(len(v) for v in d.values()))}
    # paired format gap at round L + E, pooled over history, by family and regime, and its family difference
    gaps = {}
    for reg in ("S", "R"):
        g = {}
        for fam in ("haiku", "terra"):
            per = {}
            for fmt in ("session", "phase"):
                acc = defaultdict(list)
                for p in probes:
                    if (p["family"], p["probe"], p["format"], p["regime"]) == (fam, "round_L+E", fmt, reg):
                        acc[p["seed"]].append(p["error"])
                per[fmt] = {s: float(np.mean(v)) for s, v in acc.items()}
            g[fam] = {s: per["phase"][s] - per["session"][s] for s in set(per["phase"]) & set(per["session"])}
            gaps[f"{fam}_phase_minus_session_{reg}"] = summary(f"r2_gap_{fam}_{reg}", g[fam])
        common = sorted(set(g["haiku"]) & set(g["terra"]))
        gaps[f"terra_minus_haiku_gap_{reg}"] = summary(f"r2_dgap_{reg}", {s: g["terra"][s] - g["haiku"][s] for s in common})
    # family difference at the round-L probe, paired by seed
    rl = {}
    for fam in ("haiku", "terra"):
        acc = defaultdict(list)
        for p in probes:
            if p["family"] == fam and p["probe"] == "round_L":
                acc[p["seed"]].append(p["error"])
        rl[fam] = {s: float(np.mean(v)) for s, v in acc.items()}
    common = sorted(set(rl["haiku"]) & set(rl["terra"]))
    gaps["terra_minus_haiku_round_L"] = summary("r2_drl", {s: rl["terra"][s] - rl["haiku"][s] for s in common})
    return {"by_cell": cells, "contrasts": gaps}


def announcement(ann, work, max_module_seed=5000030):
    ann = [a for a in ann if a["seed"] <= max_module_seed]
    base = [a for a in ann if a["cell"] in ("W1", "W4")]  # unannounced cells: false-positive rate of ANN_MENTION
    ann = [a for a in ann if a["cell"] in ("WA1", "WA4")]
    codes = [c for a in ann for c in a["probe_codes"]]
    comp = {"replies": len(codes), "matched_rule": sum(c["matched_rule"] for c in codes),
            "comprehends": sum(c["comprehends"] for c in codes),
            "by_cell": {c: {"replies": sum(len(a["probe_codes"]) for a in ann if a["cell"] == c),
                            "comprehends": sum(x["comprehends"] for a in ann if a["cell"] == c for x in a["probe_codes"])}
                        for c in ("WA1", "WA4")}}
    ment = {}
    for c in ("WA1", "WA4", "W1", "W4"):
        acc = defaultdict(list)
        for a in ann + base:
            if a["cell"] == c:
                for k, v in a["mention_by_round_after_switch"].items():
                    acc[k].append(v)
        ment[c] = {int(k): float(np.mean(v)) for k, v in sorted(acc.items(), key=lambda x: int(x[0]))}
    # announcement-aware and change-aware references on the same seeds and cells
    seeds = sorted({a["seed"] for a in ann})
    llm = {(a["cell"], a["seed"]): a["G"] for a in ann}
    refG = {}
    for kind in ("announcement_aware", "change_aware"):
        for s in seeds:
            for c in ("WA1", "WA4", "W1", "W4"):
                w = run_world(cell(c), s, work, agent=f"reference:{kind}", hazard=1 / 20)
                refG[(kind, c, s)] = ea.world_row(list(read_events(w / "events.jsonl")))["row"]["G"]
    res = {"comprehension": comp, "assessment_mentions_announcement_by_round": ment, "benchmark": {}}
    both = [s for s in seeds if ("WA1", s) in llm and ("WA4", s) in llm]
    for kind in ("announcement_aware", "change_aware"):
        d = {}
        d["ref_WA4_minus_WA1"] = summary(f"r2_ann_ref_{kind}", {s: refG[(kind, "WA4", s)] - refG[(kind, "WA1", s)] for s in both})
        d["ref_DiD"] = summary(f"r2_ann_refdid_{kind}", {s: refG[(kind, "WA4", s)] - refG[(kind, "WA1", s)]
                                                         - refG[(kind, "W4", s)] + refG[(kind, "W1", s)] for s in both})
        d["llm_minus_ref_WA4_minus_WA1"] = summary(f"r2_ann_diff_{kind}", {
            s: (llm[("WA4", s)] - llm[("WA1", s)]) - (refG[(kind, "WA4", s)] - refG[(kind, "WA1", s)]) for s in both})
        d["llm_minus_ref_G_WA4"] = summary(f"r2_ann_lvl_{kind}", {s: llm[("WA4", s)] - refG[(kind, "WA4", s)] for s in both})
        res["benchmark"][kind] = d
    res["llm_WA4_minus_WA1"] = summary("r2_ann_llm", {s: llm[("WA4", s)] - llm[("WA1", s)] for s in both})
    res["seeds"] = [int(s) for s in both]
    return res


def precision(hrows, work, n_final=157):
    out = {"z_look_adjusted": Z_LA, "n_final": n_final, "contrasts": {}, "matched_differences": {}}
    keys = ["psi_SR", "psi_A", "omit_any_W5_minus_W4", "omit_count_mean_W5_minus_W4", "novel_peers_eq_all_W5_minus_W4",
            "first_ever_peers_eq_all_W5_minus_W4"]
    for k in keys:
        coefs, outcome = ea.CORE[k]
        for fmt in ("", "@phase"):
            v = ea.seed_values(hrows, coefs, outcome, fmt)
            x = np.array(list(v.values()))
            out["contrasts"][k + fmt] = {"n": len(x), "estimate": float(x.mean()), "sd_seed": float(x.std(ddof=1)),
                                         "projected_la_halfwidth": Z_LA * float(x.std(ddof=1)) / math.sqrt(n_final)}
        s, p = ea.seed_values(hrows, coefs, outcome), ea.seed_values(hrows, coefs, outcome, "@phase")
        th = np.array([p[q] - s[q] for q in set(s) & set(p)])
        out["contrasts"]["theta_format_" + k] = {"n": len(th), "estimate": float(th.mean()), "sd_seed": float(th.std(ddof=1)),
                                                 "projected_la_halfwidth": Z_LA * float(th.std(ddof=1)) / math.sqrt(n_final)}
    refs = ea.reference_rows(hrows, kinds=(("greedy", 1 / 20), ("thompson", 1 / 20), ("change_aware", 1 / 20)), work=work)
    for name, rr in refs.items():
        for k in ("psi_SR", "psi_A"):
            coefs, outcome = ea.CORE[k]
            for fmt in ("", "@phase"):
                L, R = ea.seed_values(hrows, coefs, outcome, fmt), ea.seed_values(rr, coefs, outcome)
                common = sorted(set(L) & set(R))
                a, b = np.array([L[q] for q in common]), np.array([R[q] for q in common])
                d = a - b
                c = np.cov(a, b, ddof=1)
                out["matched_differences"][f"{name}|{k}{fmt}"] = {
                    "n": len(common), "estimate": float(d.mean()), "var_llm": float(c[0, 0]), "var_ref": float(c[1, 1]),
                    "cov": float(c[0, 1]), "corr": float(c[0, 1] / math.sqrt(c[0, 0] * c[1, 1])) if c[1, 1] > 0 else None,
                    "sd_diff": float(d.std(ddof=1)),
                    "projected_la_halfwidth": Z_LA * float(d.std(ddof=1)) / math.sqrt(n_final)}
    return out


if __name__ == "__main__":
    hs, ts, hj, tj, out, max_seed = sys.argv[1:7]
    max_seed = int(max_seed)
    H, T = json.loads(Path(hj).read_text()), json.loads(Path(tj).read_text())
    hrows, hprobes, hann = scan(hs, max_seed, "haiku")
    trows, tprobes, _ = scan(ts, max_seed, "terra")
    base = Path.home() / "NonDrive_Scratch" / "M2M_Network_Platform"
    work = Path(tempfile.mkdtemp(prefix="review2_ref_", dir=base))
    res = {"max_seed": max_seed, "haiku_worlds": len(hrows), "terra_worlds": len(trows),
           "inputs": {"haiku_json": hj, "terra_json": tj},
           "1_replication": ea.replication(H, T),
           "2_family_format": family_format(hrows, trows),
           "4_probe_counts": probe_counts(hprobes + tprobes),
           "5_announcement": announcement(hann, work),
           "6_precision": precision(hrows, work)}
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    print("written", out, "reference work dir", work)
