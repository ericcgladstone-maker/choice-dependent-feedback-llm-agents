"""Prespecified main-evaluation analysis (STAGE5-MAIN-EVALUATION-PROTOCOL.md, sections 5 to 8 and 10). No model calls.

Committed, with its hash recorded in the decision log, before any evaluation world exists. It is run unchanged at
each interim review (Haiku seed indices 20, 53, 100) and at completion (157). Anything computed by other code is
exploratory or post hoc and is labeled so.

For each family it reads every completed world under the study directory and computes, per seed, the outcomes of
each cell (cells are labeled by name, with @phase for the phase tally and @plain for the reason-free arm). Contrasts
are within-seed linear combinations, over the seeds on which every cell of the contrast is present. Duplicate
branches, if any, are averaged within seed. Intervals:
  - percentile bootstrap over seeds, 10,000 resamples, numpy generator seed 20261206 (one generator per contrast,
    seeded from the contrast name, so results do not depend on the order of computation)
  - t interval, mean +/- t(n-1) * SD / sqrt(n)
  - look-adjusted: percentile bootstrap at the Bonferroni level for four planned analyses (alpha 0.0125 two-sided)
Formal classifications (protocol section 7, decision log 10.34) use, for Haiku, the look-adjusted bootstrap interval
at every planned analysis including the last, and for Terra the union of the 95% bootstrap and t intervals (the wider).
Ordinary 95% intervals are reported alongside for estimation.
Comparisons with the reference learners are matched by seed: each learner (greedy, Thompson, change-aware h = 1/40,
1/20, 1/10) is run on the same seeds and cells, at no model cost, and the LLM-minus-learner difference is computed
within seed. The benchmark classes use the three primary learners (greedy, Thompson, change-aware h = 1/20). The other
hazards are reported as sensitivity. --no-reference skips the learners, and then no benchmark class is computed.
Usage: PYTHONPATH=src python3 scripts/evaluation_analysis.py FAMILY STUDY_DIR OUT_JSON [--no-reference] [--look N]
"""
from __future__ import annotations

import argparse
import json
import math
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from m2m.analysis import departure_outcomes, interval_coverage, switch_round_outcomes, world_from_events
from m2m.config import WorldConfig
from m2m.engine import run_world
from m2m.events import read_events

B, GEN = 10_000, 20261206
LOOKS = (20, 53, 100, 157)
REF_MAPPING = {"greedy": -0.0138, "thompson": -0.0171, "change_aware": -0.0119}  # r3 9.1, for description only
PRIMARY_REFS = ("greedy", "thompson", "change_aware_h20")
MARGIN = 0.006  # psi units: half the smallest reference effect in r3 9.1
MARGIN_G = 1 / 48  # G units: a quarter of F's chance-level share 1/N (decision log 10.34)
CORE_CELLS = ("W1", "W2", "W4", "W5")
DEP = ["omit_any", "first_omit_mean", "omit_count_mean", "novel_share_eq_pop", "novel_peers_eq_all",
       "first_ever_peers_eq_all"]
CORE = {"psi_SR": ({"W4": 1, "W1": -1, "W5": -1, "W2": 1}, "G"), "psi_A": ({"W4": 1, "W5": -1}, "G"),
        "tau_S": ({"W4": 1, "W1": -1}, "G"), "tau_R": ({"W5": 1, "W2": -1}, "G"),
        "manip_L1_S": ({"W4": 1, "W1": -1}, "F_share_L1"), "manip_L1_R": ({"W5": 1, "W2": -1}, "F_share_L1"),
        **{f"{k}_W5_minus_W4": ({"W5": 1, "W4": -1}, k) for k in DEP}}
MODULES = {
    "psi_SF": ({"W4": 1, "W1": -1, "W6": -1, "W3": 1}, "G"),
    "tau_F": ({"W6": 1, "W3": -1}, "G"),
    "announce_direct_WA4_minus_WA1": ({"WA4": 1, "WA1": -1}, "G"),
    "announce_DiD": ({"WA4": 1, "WA1": -1, "W4": -1, "W1": 1}, "G"),
    "specific_audits_DiD": ({"WI4": 1, "WI1": -1, "W4": -1, "W1": 1}, "G"),
    "popularity_S": ({"WP4S": 1, "W4": -1}, "G"),
    "popularity_F": ({"WP4F": 1, "W6": -1}, "G"),
    "eta_U": ({"W4": 1, "W4n": -1, "W1": -1, "W1n": 1}, "U"),
    "eta_displaced": ({"W4": 1, "W4n": -1, "W1": -1, "W1n": 1}, "displaced"),
    "reversal_abs_U_A": ({"W4": 1, "W4n": -1}, "U"),
    "hysteresis_U": ({"W4": 1, "W1": -1}, "U"),
    "hysteresis_displaced": ({"W4": 1, "W1": -1}, "displaced"),
    "reason_free_G": ({"W4@plain": 1, "W4": -1}, "G"),
    # protocol 8a names G, departure and exploration as the outcomes of this check. The frozen script computed G
    # only. Departure and exploration added on Eric's approval of interim review 1 (decision log 10.37).
    **{f"reason_free_{k}": ({"W4@plain": 1, "W4": -1}, k) for k in DEP},
}


def label(cfg: WorldConfig) -> str:
    return cfg.cell + ("@phase" if cfg.tally_format == "phase" else "") + ("@plain" if cfg.reply_format == "plain" else "")


def world_row(evs):
    man = evs[0]["payload"]
    cfg = WorldConfig(**man["config"])
    w = world_from_events(evs)
    tape = next(e for e in evs if e["type"] == "tape")["payload"]
    F, L = tape["focal"], cfg.L
    ch = [(e["payload"]["chooser"], e["payload"]["selected"]) for e in evs if e["type"] == "choice"
          and e["episode_id"] == L and not e["payload"].get("fallback") and e["payload"]["chooser"] != F]
    row = dict(w["metrics"])
    row["F_share_L1"] = float(np.mean([F in s for _, s in ch])) if ch else float("nan")
    d = departure_outcomes(evs)
    for k in DEP:
        row[k] = d.get(k)
    # amendments B6 (round L + 1) and B7 (probe interval coverage), reported by cell
    for k, v in switch_round_outcomes(evs).items():
        if isinstance(v, (int, float)):
            row[f"B6_{k}"] = float(v)
    for k, v in interval_coverage(evs).items():
        if isinstance(v, (int, float)):
            row[f"B7_{k}"] = float(v)
    calls = [e["payload"] for e in evs if e["type"] == "provider_call"]
    own = [c for c in calls if not str(c.get("source") or "").startswith("prefix:")]
    first = [c for c in own if c.get("attempt", 0) == 0]
    return {"label": label(cfg), "seed": man["seed"], "row": row, "fallbacks": w["fallback_choices"],
            "cost": w["nominal_cost"], "n_own_calls": len(own), "n_first": len(first),
            "rerequests": sum(1 for c in own if c.get("attempt", 0) > 0),
            "models": sorted({c.get("model") for c in calls if c.get("model")}), "world": man.get("world_id")}


def load(study: Path):
    rows = []
    for ev in sorted(study.rglob("events.jsonl")):
        if ev.parent.name.startswith("prefix-"):
            continue
        evs = list(read_events(ev))
        if evs[-1]["type"] != "world_complete":
            continue
        rows.append(world_row(evs))
    return rows


def seed_values(rows, coefs, outcome, fmt=""):
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        v = r["row"].get(outcome)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            by[r["seed"]][r["label"]].append(v)
    cells = {c + fmt if "@" not in c else c: k for c, k in coefs.items()}
    out = {}
    for s, d in by.items():
        if set(cells) <= set(d):
            out[s] = sum(k * float(np.mean(d[c])) for c, k in cells.items())
    return out


def interval(name, vals):
    x = np.array(list(vals.values()))
    n = len(x)
    if n < 2:
        return {"n": n, "estimate": float(x.mean()) if n else None}
    g = np.random.default_rng([GEN, zlib.crc32(name.encode())])
    bs = x[g.integers(0, n, (B, n))].mean(1)
    est, sd = float(x.mean()), float(x.std(ddof=1))
    t = float(stats.t.ppf(0.975, n - 1))
    a4 = 0.05 / len(LOOKS)
    return {"n": n, "estimate": est, "sd_seed": sd,
            "boot95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "t95": [est - t * sd / math.sqrt(n), est + t * sd / math.sqrt(n)],
            "boot_look_adjusted": [float(np.percentile(bs, 100 * a4 / 2)), float(np.percentile(bs, 100 * (1 - a4 / 2)))],
            "loo_range": [float((x.sum() - x.max()) / (n - 1)), float((x.sum() - x.min()) / (n - 1))],
            "flagged_seeds": [int(s) for s, v in vals.items()
                              if abs(v - np.median(x)) > 4 * 1.4826 * max(np.median(np.abs(x - np.median(x))), 1e-12)]}


def benchmark_class(psi_ci, diffs: dict) -> dict:
    """Interaction classes of protocol section 7 (decision log 10.34). psi_ci is the interval used for the contrast,
    diffs maps each primary learner to the interval used for the matched-seed LLM-minus-learner difference.
    Directional classes take precedence over equivalence: A, then B (B0 if psi_ci includes 0, B- if below 0), D, C."""
    lo, hi = psi_ci
    dl, dh = [d[0] for d in diffs.values()], [d[1] for d in diffs.values()]
    eq = all(l >= -MARGIN and h <= MARGIN for l, h in diffs.values())
    if lo > 0:
        cls = "A"
    elif min(dl) > 0:
        cls = "B0" if hi >= 0 else "B-"
    elif max(dh) < 0:
        cls = "D"
    elif eq:
        cls = "C"
    else:
        cls = "inconclusive"
    per = {k: ("above" if l > 0 else "below" if h < 0 else "equivalent" if l >= -MARGIN and h <= MARGIN
               else "inconclusive") for k, (l, h) in diffs.items()}
    return {"class": cls, "also_equivalent": eq and cls != "C", "by_learner": per, "psi_interval": list(psi_ci),
            "diff_intervals": diffs, "margin": MARGIN}


def satisfies(cls, psi_ci, diffs):
    lo, hi = psi_ci
    cls = "B" if cls in ("B0", "B-") else cls
    d = list(diffs.values())
    return {"A": lo > 0, "B": all(l > 0 for l, _ in d), "D": all(h < 0 for _, h in d),
            "C": all(l >= -MARGIN and h <= MARGIN for l, h in d)}.get(cls, False)


def excludes(cls, psi_ci, diffs):
    lo, hi = psi_ci
    cls = "B" if cls in ("B0", "B-") else cls
    d = list(diffs.values())
    return {"A": hi <= 0, "B": any(h <= 0 for _, h in d), "D": any(l >= 0 for l, _ in d),
            "C": any(l > MARGIN or h < -MARGIN for l, h in d)}.get(cls, False)


def persistence_class(diffs: dict) -> dict:
    """Overall persistence (decision log 10.32): G of the LLM population minus G of each learner, matched seeds.
    diffs maps learner -> interval used. Directional classes take precedence over equivalence."""
    los, his = [d[0] for d in diffs.values()], [d[1] for d in diffs.values()]
    if min(los) > 0:
        cls = "above every learner"
    elif max(his) < 0:
        cls = "below every learner"
    elif min(los) >= -MARGIN_G and max(his) <= MARGIN_G:
        cls = "equivalent to every learner within the margin"
    else:
        cls = "inconclusive"
    per = {k: ("above" if lo > 0 else "below" if hi < 0 else "equivalent" if lo >= -MARGIN_G and hi <= MARGIN_G
               else "inconclusive") for k, (lo, hi) in diffs.items()}
    return {"class": cls, "by_learner": per, "margin": MARGIN_G}


def used_interval(family, iv):
    """Formal classification interval. Haiku: look-adjusted bootstrap at every planned analysis. Terra: union of the
    95% bootstrap and t intervals."""
    if family == "haiku":
        return iv["boot_look_adjusted"]
    return [min(iv["boot95"][0], iv["t95"][0]), max(iv["boot95"][1], iv["t95"][1])]


def reference_rows(rows, kinds=(("greedy", 1 / 20), ("thompson", 1 / 20), ("change_aware", 1 / 40),
                                ("change_aware", 1 / 20), ("change_aware", 1 / 10)), work=None):
    out = {}
    seeds = sorted({r["seed"] for r in rows})
    for kind, h in kinds:
        name = kind + (f"_h{round(1 / h)}" if kind == "change_aware" else "")
        rr = []
        for s in seeds:
            for c in ("W1", "W2", "W4", "W5"):
                from m2m.config import cell
                w = run_world(cell(c), s, work, agent=f"reference:{kind}", hazard=h)
                rr.append(world_row(list(read_events(w / "events.jsonl"))))
        out[name] = rr
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=["haiku", "terra"])
    ap.add_argument("study")
    ap.add_argument("out")
    ap.add_argument("--no-reference", action="store_true")
    ap.add_argument("--look", type=int, default=None)
    a = ap.parse_args()
    rows = load(Path(a.study))
    res = {"family": a.family, "look": a.look, "n_worlds": len(rows), "estimands": {}, "format": {}, "modules": {}}
    for name, (coefs, outc) in CORE.items():
        for fmt in ("", "@phase"):
            v = seed_values(rows, coefs, outc, fmt)
            res["estimands"][name + fmt] = interval(name + fmt, v)
        s, p = seed_values(rows, coefs, outc, ""), seed_values(rows, coefs, outc, "@phase")
        common = set(s) & set(p)
        res["format"][f"theta_format_{name}"] = interval(f"theta_{name}", {k: p[k] - s[k] for k in common})
    for name, (coefs, outc) in MODULES.items():
        res["modules"][name] = interval(name, seed_values(rows, coefs, outc))
    # per-seed values, kept for seed-paired cross-family contrasts (decision log 10.32)
    res["seed_values"] = {k + fmt: {str(sd): v for sd, v in seed_values(rows, *CORE[k], fmt).items()}
                          for k in ("psi_SR", "psi_A", "manip_L1_S", "manip_L1_R", "omit_any_W5_minus_W4",
                                    "novel_peers_eq_all_W5_minus_W4") for fmt in ("", "@phase")}
    for c in CORE_CELLS:
        for fmt in ("", "@phase"):
            res["seed_values"][f"G_{c}{fmt}"] = {str(sd): v for sd, v in seed_values(rows, {c: 1}, "G", fmt).items()}
    res["validity"] = {
        "first_attempt_valid": 1 - sum(r["rerequests"] for r in rows) / max(1, sum(r["n_first"] for r in rows)),
        "fallback_choices": sum(r["fallbacks"] for r in rows), "models": sorted({m for r in rows for m in r["models"]}),
        "nominal_cost_branches": sum(r["cost"] for r in rows), "worlds_by_label": dict(sorted(
            {lab: sum(1 for r in rows if r["label"] == lab) for lab in {r["label"] for r in rows}}.items()))}
    labs = sorted({r["label"] for r in rows})
    keys = sorted({k for r in rows for k, v in r["row"].items() if isinstance(v, (int, float))})
    res["descriptive_by_cell"] = {lab: {k: float(np.nanmean([r["row"][k] for r in rows if r["label"] == lab
                                                             and isinstance(r["row"].get(k), (int, float))] or [np.nan]))
                                        for k in keys} for lab in labs}
    if not a.no_reference:
        work = Path.home() / "NonDrive_Scratch" / "M2M_Network_Platform" / "runs" / "evaluation_reference" / a.family
        refs = reference_rows(rows, work=work)
        res["reference"] = {}
        for name, rr in refs.items():
            res["reference"][name] = {"psi_SR": interval(f"ref_{name}", seed_values(rr, *CORE["psi_SR"])),
                                      "psi_A": interval(f"ref_{name}_psi_A", seed_values(rr, *CORE["psi_A"])),
                                      **{f"{k}_W5_minus_W4": interval(f"ref_{name}_{k}", seed_values(rr, {"W5": 1, "W4": -1}, k))
                                         for k in ("omit_any", "omit_count_mean", "novel_peers_eq_all")}}
            for k in ("psi_SR", "psi_A"):
                for fmt in ("", "@phase"):  # learners do not read the tally, so the session reference serves both
                    lv, rv = seed_values(rows, *CORE[k], fmt), seed_values(rr, *CORE[k])
                    cm = set(lv) & set(rv)
                    res["reference"][name][f"llm_minus_ref_{k}{fmt}"] = interval(f"diff_{name}_{k}{fmt}",
                                                                              {s: lv[s] - rv[s] for s in cm})
            for c in CORE_CELLS:
                for fmt in ("", "@phase"):
                    lg, rg = seed_values(rows, {c: 1}, "G", fmt), seed_values(rr, {c: 1}, "G")
                    cm = set(lg) & set(rg)
                    res["reference"][name][f"llm_minus_ref_G_{c}{fmt}"] = interval(f"diffG_{name}_{c}{fmt}",
                                                                                {s: lg[s] - rg[s] for s in cm})
        for k in ("psi_SR", "psi_A", "psi_SR@phase", "psi_A@phase"):
            est = res["estimands"][k]
            d = {n: used_interval(a.family, res["reference"][n][f"llm_minus_ref_{k}"]) for n in PRIMARY_REFS
                 if res["reference"][n][f"llm_minus_ref_{k}"].get("n", 0) >= 2}
            if est.get("n", 0) >= 2 and len(d) == len(PRIMARY_REFS):
                res[f"classification_{k}"] = benchmark_class(used_interval(a.family, est), d)
        res["classification_persistence"] = {}
        for c in [c + fmt for c in CORE_CELLS for fmt in ("", "@phase")]:
            d = {n: used_interval(a.family, res["reference"][n][f"llm_minus_ref_G_{c}"]) for n in PRIMARY_REFS
                 if res["reference"][n][f"llm_minus_ref_G_{c}"].get("n", 0) >= 2}
            if len(d) == len(PRIMARY_REFS):
                res["classification_persistence"][c] = persistence_class(d)
                res["classification_persistence"][c]["sensitivity_other_hazards"] = {
                    n: used_interval(a.family, res["reference"][n][f"llm_minus_ref_G_{c}"]) for n in refs
                    if n not in PRIMARY_REFS and res["reference"][n][f"llm_minus_ref_G_{c}"].get("n", 0) >= 2}
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in res if k.startswith("classification")}, indent=1))
    print(json.dumps({k: {kk: res["estimands"][k].get(kk) for kk in ("n", "estimate", "boot95")} for k in
                      ("psi_SR", "psi_A", "psi_SR@phase", "manip_L1_S", "omit_any_W5_minus_W4")}, indent=1))


def replication(haiku: dict, terra: dict) -> dict:
    """Section 7 replication rule and the narrower cross-family claims (C1 to C5), from two analysis outputs.
    Haiku establishes a claim with its look-adjusted interval. Terra uses the union of its 95% bootstrap and t
    intervals. Benchmark claims use the matched-seed LLM-minus-learner differences of the three primary learners."""
    out = {}
    H, T = haiku["classification_psi_SR"], terra["classification_psi_SR"]
    hc = H["class"]
    if hc == "inconclusive":
        v = "not applicable: the Haiku class is inconclusive"
    elif satisfies(hc, T["psi_interval"], T["diff_intervals"]):
        v = "replicated"
    else:
        v = "not replicated" if excludes(hc, T["psi_interval"], T["diff_intervals"]) else "inconclusive"
    out["psi_SR_class"] = {"haiku_class": hc, "terra_class": T["class"], "verdict": v}
    for cname, key in (("C2_psi_SR_above_benchmarks", "psi_SR"), ("C3a_psi_A_above_benchmarks", "psi_A")):
        hd, td = haiku[f"classification_{key}"]["diff_intervals"], terra[f"classification_{key}"]["diff_intervals"]
        out[cname] = _claim(all(l > 0 for l, _ in hd.values()), all(l > 0 for l, _ in td.values()),
                            any(h <= 0 for _, h in td.values()))
    ha, ta = haiku["classification_psi_A"]["psi_interval"], terra["classification_psi_A"]["psi_interval"]
    out["C3b_psi_A_positive"] = _claim(ha[0] > 0, ta[0] > 0, ta[1] <= 0)
    for cname, key in (("C1_manipulation_S", "manip_L1_S"), ("C1_manipulation_R", "manip_L1_R"),
                       ("C4_departure_omit_any", "omit_any_W5_minus_W4"), ("C4_departure_omit_count", "omit_count_mean_W5_minus_W4"),
                       ("C5_exploration_novel_peers", "novel_peers_eq_all_W5_minus_W4"),
                       ("C5_exploration_first_ever", "first_ever_peers_eq_all_W5_minus_W4")):
        h, t = haiku["estimands"][key], terra["estimands"][key]
        tci = used_interval("terra", t)
        out[cname] = _claim(used_interval("haiku", h)[0] > 0, tci[0] > 0, tci[1] <= 0)
    out["paired_family_contrasts"] = paired_family_contrasts(haiku, terra)
    return out


def paired_family_contrasts(haiku: dict, terra: dict) -> dict:
    """Terra minus Haiku on the seeds both families ran (indices 1 to 20, the same world seeds). Descriptive. An interval
    that includes 0 is reported as no difference detected at this precision, never as equivalence."""
    out = {}
    for k, tv in terra.get("seed_values", {}).items():
        hv = haiku.get("seed_values", {}).get(k, {})
        common = sorted(set(tv) & set(hv))
        if len(common) < 2:
            continue
        iv = interval(f"family_{k}", {s: tv[s] - hv[s] for s in common})
        ci = used_interval("terra", iv)
        iv["interval_used"] = ci
        iv["seeds"] = [int(s) for s in common]
        iv["verdict"] = ("Terra higher" if ci[0] > 0 else "Terra lower" if ci[1] < 0
                         else "inconclusive: no difference detected at this precision")
        out[k] = iv
    return out


def _claim(haiku_holds, terra_holds, terra_excludes):
    if not haiku_holds:
        return "not applicable: the Haiku result does not establish the claim"
    return "replicated" if terra_holds else ("not replicated" if terra_excludes else "inconclusive")
