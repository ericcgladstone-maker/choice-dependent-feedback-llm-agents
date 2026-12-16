"""Post-evaluation diagnostics X1 and X3 (decision log 10.63, analysis/evaluation/x1_x3/SPEC.md). No model calls.

Reads only existing event logs: the language-model evaluation worlds under runs/evaluation and the reference-learner
worlds that the frozen analysis already wrote under runs/evaluation_reference. It runs no simulation, fits no model and
changes no registered result.

X1 (amendment A4, register entry 5). Chooser-peer pairs, peers other than F and the chooser, are classified by the
error of the chooser's estimate at the end of the common formation phase (the reliability probe after round L, episode
L - 1), relative to the peer's true reliability then: under (error < -0.05), near (|error| <= 0.05), over
(error > 0.05). The definitions follow scripts/regime_map_v2_amendments.py and src/m2m/fastsim.py, which implemented A4
for the reference learners. For a language-model chooser the estimate is its stated probe estimate. For a reference
learner it is the learner's posterior mean, which is what its probe reply reports. Outcomes per class:
  share       share of the chooser-peer pairs in the class (pre-treatment)
  errL        estimate minus true reliability at episode L - 1 (pre-treatment)
  errE        estimate minus true reliability at episode L + E - 1 (probe after round L + E)
  eq_audits   checks of the peer released to the chooser in episodes L to L + E - 1
  chosen_W    whether the chooser consulted the peer at least once in episodes L + 1 to L + E - 1 (window W)
  still_under errE < -0.05
A secondary classification uses the stationary ledger-implied posterior mean at episode L - 1 in place of the stated
estimate. F is reported separately: estimate error at L - 1 and L + E - 1 against F's true reliability at those
episodes (which differ in the advantage cells), checks of F released in equalization, and F's consultation share in W.

X3 (spec r3 sections 8.3 and 8.7). For every chooser other than F, the stated estimate of F at the two probes is
compared with F's true current reliability, the stationary ledger-implied posterior mean (uniform grid prior, every
released check), the change-aware posterior mean (hazard 1/20, the change-aware reference learner's belief rule), and,
in the announced cells at the second probe, the announcement-aware posterior (the same filter reset to the prior at
the start of episode L, when the announcement is made). Choice alignment uses the first choice after each probe
(episode L after the first probe, episode L + E after the second), which is made on exactly the information the probe
reply had. In announced cells the first probe precedes the announcement and its choice follows it, so the first-probe
alignment is not computed there.

Aggregation and inference follow the frozen analysis conventions: duplicate branches averaged within seed, contrasts
within seed over the seeds where every cell of the contrast is defined, 95% percentile bootstrap over seeds (10,000
resamples, one generator per contrast seeded from its name) beside the t interval. No look adjustment and no
classification. Usage:
  PYTHONPATH=src python3 scripts/x1_x3_diagnostics.py STUDY_DIR REFERENCE_DIR OUT_JSON [--max-seeds N] [--quiet]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from m2m.config import WorldConfig
from m2m.events import read_events
from m2m.policies import GRID, make_prior

B, GEN = 10_000, 20261209
HAZARD = 1 / 20
THR = 0.05
CLASSES = ("under", "near", "over")
X1_OUT = ("share", "errL", "errE", "eq_audits", "chosen_W", "still_under")
X1F_OUT = ("errF_L", "errF_E", "audits_F_eq", "share_F_W")
CELLS_CORE = ("W1", "W2", "W4", "W5")
CELLS_X3 = CELLS_CORE + ("WA1", "WA4")
PRIOR = make_prior()
LOGG, LOG1G = np.log(GRID), np.log(1 - GRID)


def label(cfg: WorldConfig) -> str:
    """As in the frozen scripts/evaluation_analysis.py."""
    return cfg.cell + ("@phase" if cfg.tally_format == "phase" else "") + ("@plain" if cfg.reply_format == "plain" else "")


def world_data(evs):
    man = evs[0]["payload"]
    cfg = WorldConfig(**man["config"])
    tape = next(e for e in evs if e["type"] == "tape")["payload"]
    codes = next(e for e in evs if e["type"] == "display_codes")["payload"]["codes"]
    N, T = cfg.N, len(tape["r"])
    r = np.array(tape["r"])
    right = np.zeros((T, N, N))
    wrong = np.zeros((T, N, N))
    probes, choices = {}, {}
    n_invalid_probe = 0
    for e in evs:
        t, p = e["type"], e["payload"]
        if t == "audit_release":
            (right if p["outcome"] == 1 else wrong)[p["episode"], p["recipient"], p["peer"]] += 1
        elif t == "choice":
            if not p.get("fallback"):
                choices[(e["episode_id"], p["chooser"])] = set(p["selected"])
        elif t == "probe" and p["kind"] == "reliability":
            if not p["valid"]:
                n_invalid_probe += 1
                continue
            i = p["agent"]
            inv = {c: int(j[1:]) for j, c in codes[f"a{i:02d}"].items()}
            inv["You"] = i
            probes[(e["episode_id"], i)] = {inv[c]: float(v["p"]) for c, v in p["response"].items()}
    return dict(man=man, cfg=cfg, F=tape["focal"], r=r, right=right, wrong=wrong, probes=probes, choices=choices,
                n_invalid_probe=n_invalid_probe, N=N, L=cfg.L, E=cfg.E)


def stationary_mean(d, ep):
    """[N, N] posterior means from every check released in episodes 0 to ep, uniform grid prior."""
    R, W = d["right"][:ep + 1].sum(0), d["wrong"][:ep + 1].sum(0)
    lp = np.log(PRIOR)[None, None] + R[..., None] * LOGG + W[..., None] * LOG1G
    lp -= lp.max(-1, keepdims=True)
    p = np.exp(lp)
    return (p / p.sum(-1, keepdims=True)) @ GRID


def filtered_mean(d, ep, hazard=HAZARD, reset_at=None):
    """[N, N] posterior means of the change-aware filter after the releases of episode ep: at the start of each
    episode t > 0 the posterior is mixed with the prior at rate hazard, then that episode's checks are applied
    (src/m2m/policies ReferencePopulation.begin_episode and observe). reset_at: episode at whose start the posterior is
    reset to the prior, as the announcement-aware reference learner does."""
    N = d["N"]
    post = np.broadcast_to(PRIOR, (N, N, GRID.size)).copy()
    for t in range(ep + 1):
        if t > 0:
            post = (1 - hazard) * post + hazard * PRIOR
        if reset_at is not None and t == reset_at:
            post[:] = PRIOR
        lik = GRID ** d["right"][t][..., None] * (1 - GRID) ** d["wrong"][t][..., None]
        post *= lik
        post /= post.sum(-1, keepdims=True)
    return post @ GRID


def cmean(xs):
    return float(np.mean(xs)) if xs else float("nan")


def x1_world(d, estimate="stated"):
    """Amendment A4 quantities for one world. estimate: 'stated' (probe reply) or 'posterior' (stationary
    ledger-implied mean at L - 1, secondary classification; errE still uses the probe reply at L + E - 1)."""
    N, F, L, E, r = d["N"], d["F"], d["L"], d["E"], d["r"]
    L1, LE = L - 1, L + E - 1
    post_L = stationary_mean(d, L1) if estimate == "posterior" else None
    acc = {c: defaultdict(list) for c in CLASSES}
    n_pairs = 0
    fx = defaultdict(list)
    n_choosers = 0
    for i in range(N):
        pL, pE = d["probes"].get((L1, i)), d["probes"].get((LE, i))
        if pL is None or pE is None:
            continue
        n_choosers += 1
        wins = [t for t in range(L + 1, L + E) if (t, i) in d["choices"]]
        for j in range(N):
            if j == i or j == F:
                continue
            n_pairs += 1
            est_L = pL[j] if estimate == "stated" else float(post_L[i, j])
            errL = est_L - r[L1, j]
            cls = "under" if errL < -THR else "over" if errL > THR else "near"
            errE = pE[j] - r[LE, j]
            a = acc[cls]
            a["errL"].append(errL)
            a["errE"].append(errE)
            a["eq_audits"].append(float((d["right"][L:LE + 1, i, j] + d["wrong"][L:LE + 1, i, j]).sum()))
            a["chosen_W"].append(float(any(j in d["choices"][(t, i)] for t in wins)))
            a["still_under"].append(float(errE < -THR))
        if i != F:
            fx["errF_L"].append(pL[F] - r[L1, F])
            fx["errF_E"].append(pE[F] - r[LE, F])
            fx["audits_F_eq"].append(float((d["right"][L:LE + 1, i, F] + d["wrong"][L:LE + 1, i, F]).sum()))
            if wins:
                fx["share_F_W"].append(float(np.mean([F in d["choices"][(t, i)] for t in wins])))
    out = {}
    for c in CLASSES:
        a = acc[c]
        out[f"{c}_share"] = len(a["errL"]) / n_pairs if n_pairs else float("nan")
        for k in X1_OUT[1:]:
            out[f"{c}_{k}"] = cmean(a[k])
    for k in X1F_OUT:
        out[k] = cmean(fx[k])
    out["n_choosers"], out["n_pairs"] = n_choosers, n_pairs
    return out


def top3(vals, i, F):
    """F is in the top three of vals over peers other than i (ties at the third place count as in), and F is the
    strict maximum."""
    others = sorted((v for j, v in vals.items() if j != i), reverse=True)
    third = others[2]
    rest = [v for j, v in vals.items() if j not in (i, F)]
    return vals[F] >= third - 1e-12, vals[F] > max(rest) + 1e-12


def x3_world(d):
    N, F, L, E, r, cfg = d["N"], d["F"], d["L"], d["E"], d["r"], d["cfg"]
    announced = bool(cfg.announce)
    out = {}
    for tag, ep in (("L", L - 1), ("E", L + E - 1)):
        st, ca = stationary_mean(d, ep), filtered_mean(d, ep)
        aa = filtered_mean(d, ep, reset_at=L) if (announced and tag == "E") else None
        rows = defaultdict(list)
        align = not (announced and tag == "L")
        for i in range(N):
            if i == F:
                continue
            p = d["probes"].get((ep, i))
            if p is None:
                continue
            peers = [j for j in range(N) if j not in (i, F)]
            rows["err_true"].append(p[F] - r[ep, F])
            rows["diff_st"].append(p[F] - st[i, F])
            rows["diff_ca"].append(p[F] - ca[i, F])
            rows["st_err_true"].append(st[i, F] - r[ep, F])
            rows["ca_err_true"].append(ca[i, F] - r[ep, F])
            rows["gap_stated"].append(p[F] - np.mean([p[j] for j in peers]))
            rows["gap_st"].append(st[i, F] - np.mean(st[i, peers]))
            rows["gap_ca"].append(ca[i, F] - np.mean(ca[i, peers]))
            if aa is not None:
                rows["diff_aa"].append(p[F] - aa[i, F])
                rows["aa_err_true"].append(aa[i, F] - r[ep, F])
            if align and (ep + 1, i) in d["choices"]:
                chose = F in d["choices"][(ep + 1, i)]
                in3_s, top_s = top3(p, i, F)
                in3_st, _ = top3({j: st[i, j] for j in range(N)}, i, F)
                in3_ca, _ = top3({j: ca[i, j] for j in range(N)}, i, F)
                rows["chose_F_next"].append(float(chose))
                rows["F_top3_stated"].append(float(in3_s))
                rows["F_top3_st"].append(float(in3_st))
                rows["F_top3_ca"].append(float(in3_ca))
                rows["choseF_not_top3_stated"].append(float(chose and not in3_s))
                rows["choseF_not_top3_st"].append(float(chose and not in3_st))
                rows["choseF_not_top3_ca"].append(float(chose and not in3_ca))
                rows["omitF_strict_top_stated"].append(float((not chose) and top_s))
        for k, v in rows.items():
            out[f"{tag}_{k}"] = cmean(v)
    return out


def load(root: Path, kinds, max_seeds=None):
    """Rows of per-world quantities. kinds: 'llm' for evaluation worlds, 'reference' for reference worlds."""
    rows, files, skipped = [], [], defaultdict(int)
    for ev in sorted(root.rglob("events.jsonl")):
        if ev.parent.name.startswith("prefix-"):
            continue
        if max_seeds is not None:
            s = next((int(x.split("-s")[1].split("-")[0]) for x in (ev.parent.name,) if "-s" in x), None)
            if s is not None and s - 5000000 > max_seeds:
                continue
        evs = list(read_events(ev))
        if evs[-1]["type"] != "world_complete":
            skipped["incomplete"] += 1
            continue
        man = evs[0]["payload"]
        cfg = WorldConfig(**man["config"])
        lab = label(cfg)
        if kinds == "llm" and lab.split("@")[0] not in CELLS_X3:
            continue
        if "@plain" in lab:
            continue
        if max_seeds is not None and int(man["seed"]) - 5000000 > max_seeds:
            continue
        d = world_data(evs)
        if not any(k[0] == d["L"] - 1 for k in d["probes"]):
            skipped["no_probe"] += 1
            continue
        row = {"label": lab, "seed": int(man["seed"]), "agent": man.get("agent"), "world": man.get("world_id"),
               "n_invalid_probe": d["n_invalid_probe"]}
        if kinds == "reference":
            row["hazard"] = man.get("hazard", (man.get("config") or {}).get("hazard"))
            row["policy_check"] = policy_check(d, man)
        if lab.split("@")[0] in CELLS_CORE:
            row["x1"] = x1_world(d, "stated")
            row["x1_post"] = x1_world(d, "posterior") if kinds == "llm" else None
        if kinds == "llm":
            row["x3"] = x3_world(d)
        rows.append(row)
        files.append(hashlib.sha256(ev.read_bytes()).hexdigest() + "  " + str(ev.relative_to(root)))
    combined = hashlib.sha256("\n".join(sorted(files)).encode()).hexdigest()
    return rows, combined, len(files), dict(skipped)


def policy_check(d, man):
    """Reference worlds: the probe reply must equal the learner's own posterior mean. Max absolute difference of
    the reply from the stationary mean (greedy, Thompson) or the change-aware filter mean (change-aware), at both
    probes. A verification of this script's posterior code, not a result."""
    agent = str(man.get("agent") or "")
    h = man.get("hazard")
    out = {}
    for ep in (d["L"] - 1, d["L"] + d["E"] - 1):
        m = filtered_mean(d, ep, hazard=h) if ("change_aware" in agent and h) else stationary_mean(d, ep)
        diffs = [abs(v - m[i, j]) for (e, i), pr in d["probes"].items() if e == ep for j, v in pr.items()]
        out[str(ep)] = float(max(diffs)) if diffs else None
    return out


def seed_values(rows, key, field, coefs):
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        blk = r.get(key)
        if not blk:
            continue
        v = blk.get(field)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        by[r["seed"]][r["label"]].append(v)
    out = {}
    for s, dd in by.items():
        if set(coefs) <= set(dd):
            out[s] = sum(k * float(np.mean(dd[c])) for c, k in coefs.items())
    return out


def interval(name, vals):
    x = np.array(list(vals.values()), dtype=float)
    n = len(x)
    if n < 2:
        return {"n": n, "estimate": float(x.mean()) if n else None}
    g = np.random.default_rng([GEN, zlib.crc32(name.encode())])
    bs = x[g.integers(0, n, (B, n))].mean(1)
    est, sd = float(x.mean()), float(x.std(ddof=1))
    tq = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    return {"n": n, "estimate": est, "sd_seed": sd,
            "boot95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "t95": [est - tq, est + tq]}


def contrasts_x1(fmt):
    c = lambda x: x + fmt
    return {"S1_minus_R1": {c("W1"): 1, c("W2"): -1}, "S4_minus_R4": {c("W4"): 1, c("W5"): -1},
            "S_minus_R_pooled": {c("W1"): 0.5, c("W2"): -0.5, c("W4"): 0.5, c("W5"): -0.5},
            **{f"level_{x}": {c(x): 1} for x in CELLS_CORE}}


def contrasts_x3(fmt):
    c = lambda x: x + fmt
    return {**{f"level_{x}": {c(x): 1} for x in CELLS_CORE},
            "A_minus_P_under_S": {c("W4"): 1, c("W1"): -1}, "A_minus_P_under_R": {c("W5"): 1, c("W2"): -1},
            "S_minus_R_advantage": {c("W4"): 1, c("W5"): -1}}


ANN = {"level_WA4": {"WA4": 1}, "level_WA1": {"WA1": 1}, "WA4_minus_WA1": {"WA4": 1, "WA1": -1},
       "DiD_vs_unannounced": {"WA4": 1, "WA1": -1, "W4": -1, "W1": 1}}


def summarize(rows, key, fields, cons, prefix):
    out = {}
    for cname, coefs in cons.items():
        out[cname] = {f: interval(f"{prefix}|{key}|{cname}|{f}", seed_values(rows, key, f, coefs)) for f in fields}
    return out


def matched(llm_rows, ref_rows, key, field, coefs, ref_coefs, name):
    """Within-seed LLM contrast minus learner contrast. The learners do not read the tally, so their session-tally
    worlds are the reference for both formats (STAGE5-MAIN-EVALUATION-PROTOCOL.md section 7). ref_coefs names the
    learner cells without a format suffix. Correction after the first run (decision log 10.64): that run passed the
    phase-labeled cells to the learner rows, which have none, so every phase-tally matched difference was empty."""
    a, b = seed_values(llm_rows, key, field, coefs), seed_values(ref_rows, key, field, ref_coefs)
    return interval(name, {s: a[s] - b[s] for s in a if s in b})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("study")
    ap.add_argument("reference")
    ap.add_argument("out")
    ap.add_argument("--max-seeds", type=int, default=None)
    ap.add_argument("--quiet", action="store_true", help="smoke test: compute, write nothing, print only counts")
    a = ap.parse_args()
    X1F = [f"{c}_{k}" for c in CLASSES for k in X1_OUT] + list(X1F_OUT)
    res = {"spec": "analysis/evaluation/x1_x3/SPEC.md", "families": {}}
    for fam, ref in (("claude-haiku-5-5", "haiku"), ("gpt-6.1-terra", "terra")):
        llm, h_llm, n_llm, sk_llm = load(Path(a.study) / fam, "llm", a.max_seeds)
        refrows, h_ref, n_ref, sk_ref = load(Path(a.reference) / ref, "reference", a.max_seeds)
        pols = defaultdict(list)
        for r in refrows:
            ag = str(r["agent"]).split(":")[-1]
            name = ag + (f"_h{round(1 / r['hazard'])}" if ag == "change_aware" and r["hazard"] else "")
            pols[name].append(r)
        fr = {"n_worlds": n_llm, "events_sha256_combined": h_llm, "skipped": sk_llm,
              "reference_worlds": n_ref, "reference_events_sha256_combined": h_ref, "reference_skipped": sk_ref,
              "invalid_probes": int(sum(r["n_invalid_probe"] for r in llm)),
              "policy_check_max_abs_diff": {p: max((v for r in rr for v in r["policy_check"].values()
                                                    if v is not None), default=None) for p, rr in pols.items()},
              "x1": {}, "x1_posterior_class": {}, "x1_reference": {}, "x1_matched": {}, "x3": {}}
        for fmt in ("", "@phase"):
            tag = fmt or "@session"
            fr["x1"][tag] = summarize(llm, "x1", X1F, contrasts_x1(fmt), f"{fam}{tag}")
            fr["x1_posterior_class"][tag] = summarize(llm, "x1_post", X1F, contrasts_x1(fmt), f"{fam}{tag}post")
            x3f = sorted({k for r in llm if r.get("x3") for k in r["x3"]})
            fr["x3"][tag] = summarize(llm, "x3", x3f, contrasts_x3(fmt), f"{fam}{tag}x3")
            fr["x1_matched"][tag] = {}
            for p, rr in pols.items():
                for cn in ("S1_minus_R1", "S4_minus_R4", "S_minus_R_pooled"):
                    for f in X1F:
                        fr["x1_matched"][tag].setdefault(p, {}).setdefault(cn, {})[f] = matched(
                            llm, rr, "x1", f, contrasts_x1(fmt)[cn], contrasts_x1("")[cn],
                            f"{fam}{tag}|match|{p}|{cn}|{f}")
        for p, rr in pols.items():
            fr["x1_reference"][p] = summarize(rr, "x1", X1F, contrasts_x1(""), f"{fam}|ref|{p}")
        x3f = sorted({k for r in llm if r.get("x3") for k in r["x3"]})
        fr["x3"]["announcement"] = summarize(llm, "x3", x3f, ANN, f"{fam}|ann")
        res["families"][fam] = fr
        if a.quiet:
            print(fam, "worlds", n_llm, "reference worlds", n_ref, "skipped", sk_llm, sk_ref,
                  "policy check (max abs diff, must be < 1e-9)", fr["policy_check_max_abs_diff"])
    if not a.quiet:
        Path(a.out).write_text(json.dumps(res, indent=1))
        print("wrote", a.out)
