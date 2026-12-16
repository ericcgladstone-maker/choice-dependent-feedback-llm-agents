"""Learner-prior sensitivity (EXTENSION-EXECUTION-PLAN-2026-12-11.md, Part 1; decision log 10.82 and 10.83). No model calls.

A subsequent extension designed after the original results. It reruns the reference learners of the frozen analysis on
the same seeds and cells under one alternative, baseline-centered prior, beta:0.70:2, and reruns the frozen analysis
scripts unchanged on those worlds. The frozen scripts (scripts/evaluation_analysis.py, scripts/x1_x3_diagnostics.py)
are not edited. They are executed with runpy after one explicit substitution each:
  evaluation_analysis.py  run_world is replaced by a function that passes prior=PRIOR and writes to a new directory.
                          The function refuses any out_root other than the frozen script's original reference path, so
                          it can only redirect the frozen call. The frozen script itself never passes a prior, so without
                          the substitution it could only reuse the original uniform-prior worlds.
  x1_x3_diagnostics.py    make_prior() with no argument returns PRIOR. The frozen script uses it for its module-level
                          PRIOR (the stationary record-implied posterior, the change-aware filter and the learners'
                          policy check). It runs no simulation.
Regression first: with PRIOR = uniform, the reruns must reproduce the recorded learner worlds (every event, apart from
wall-clock time stamps, the code commit and the rolling hashes that include the time stamps) and the recorded analysis
JSON (every value, apart from the combined event-file hashes, which include the time stamps). Any other difference stops
the work.

Usage (PYTHONPATH=src):
  python3 scripts/prior_sensitivity.py selftest
  python3 scripts/prior_sensitivity.py simulate PRIOR FAMILY WORK [--jobs 10]
  python3 scripts/prior_sensitivity.py compare-worlds ORIGINAL_DIR NEW_DIR
  python3 scripts/prior_sensitivity.py analysis PRIOR FAMILY STUDY WORK OUT [--look N]
  python3 scripts/prior_sensitivity.py x1x3 PRIOR STUDY REFERENCE_ROOT OUT
  python3 scripts/prior_sensitivity.py compare-json RECORDED NEW
  python3 scripts/prior_sensitivity.py summarize ORIGINAL_DIR ALTERNATIVE_DIR OUT
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import runpy
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FROZEN_EA = HERE / "evaluation_analysis.py"
FROZEN_X = HERE / "x1_x3_diagnostics.py"
ORIGINAL_REF = Path.home() / "NonDrive_Scratch" / "M2M_Network_Platform" / "runs" / "evaluation_reference"
ALT = "beta:0.70:2"
LEARNERS = (("greedy", 1 / 20), ("thompson", 1 / 20), ("change_aware", 1 / 40), ("change_aware", 1 / 20),
            ("change_aware", 1 / 10))
CELLS = ("W1", "W2", "W4", "W5")
VOLATILE_PAYLOAD = {"world_manifest": ("code_commit",), "checkpoint": ("rolling_hash_before",),
                    "world_complete": ("rolling_hash_before",)}
VOLATILE_JSON = ("events_sha256_combined", "reference_events_sha256_combined")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# --- prior description and unit checks -----------------------------------------------------------------------------

def prior_summary(kind: str) -> dict:
    from m2m.policies import GRID, make_prior
    p = make_prior(kind)
    m = float(p @ GRID)
    return {"prior": kind, "grid_mean": m, "grid_sd": float(math.sqrt(p @ (GRID - m) ** 2)),
            "P_r_below_0.6": float(p[GRID < 0.6].sum()), "P_r_above_0.9": float(p[GRID > 0.9].sum()),
            "max_over_min_weight": float(p.max() / p.min()), "argmax_r": float(GRID[p.argmax()]),
            "monotone_decreasing": bool(np.all(np.diff(p) < 0)),
            "weights_sha256": hashlib.sha256(np.round(p, 15).tobytes()).hexdigest()}


def selftest() -> dict:
    """Independent checks of the alternative prior and of one learner update, in plain Python arithmetic."""
    from m2m.config import cell
    from m2m.policies import GRID, ReferencePopulation, make_prior
    out = {}
    # 1. grid weights of beta:0.70:2 from first principles: Beta(a, b) with a = 0.4 * 2, b = 0.6 * 2 on x = (r - .5)/.5
    a, b = 0.8, 1.2
    grid = [0.5025 + 0.005 * i for i in range(100)]
    w = [((g - 0.5) / 0.5) ** (a - 1) * (1 - (g - 0.5) / 0.5) ** (b - 1) for g in grid]
    s = sum(w)
    w = [x / s for x in w]
    p = make_prior(ALT)
    out["grid_matches_platform"] = bool(max(abs(x - y) for x, y in zip(w, p)) < 1e-15)
    assert out["grid_matches_platform"], "grid weights differ"
    mean = sum(x * g for x, g in zip(w, grid))
    sd = math.sqrt(sum(x * (g - mean) ** 2 for x, g in zip(w, grid)))
    out["mean_sd_hand"] = [mean, sd]
    u = make_prior("uniform")
    out["uniform_equals_beta_0.75_2"] = bool(np.allclose(u, make_prior("beta:0.75:2"), atol=1e-15))
    assert out["uniform_equals_beta_0.75_2"]
    # 2. one learner after a hand-specified history: chooser 0 sees peer 1 checked right, right, wrong
    cfg = cell("W4")
    pop = ReferencePopulation("greedy", cfg, 1, prior=ALT)
    N = cfg.N
    for q in (1, 1, 0):
        rel = np.zeros((1, N, N), dtype=bool)
        rel[0, 0, 1] = True
        Q = np.zeros((1, N, N), dtype=int)
        Q[0, 0, 1] = q
        pop.observe(rel, Q)
    post = [x * g * g * (1 - g) for x, g in zip(w, grid)]
    z = sum(post)
    hand = sum(x * g for x, g in zip(post, grid)) / z
    out["posterior_mean_hand"] = hand
    out["posterior_mean_platform"] = float(pop.mean()[0, 0, 1])
    assert abs(hand - out["posterior_mean_platform"]) < 1e-12
    out["unobserved_pair_equals_prior_mean"] = abs(float(pop.mean()[0, 0, 2]) - mean) < 1e-12
    assert out["unobserved_pair_equals_prior_mean"]
    # 3. change-aware redraw: after one episode boundary with h = 1/20 the posterior is (19/20) post + (1/20) prior
    ca = ReferencePopulation("change_aware", cfg, 1, hazard=1 / 20, prior=ALT)
    rel = np.zeros((1, N, N), dtype=bool)
    rel[0, 0, 1] = True
    Q = np.ones((1, N, N), dtype=int)
    ca.observe(rel, Q)
    before = ca.post[0, 0, 1].copy()
    ca.begin_episode(1)
    hand_mix = [0.95 * x + 0.05 * y for x, y in zip(before, w)]
    out["change_aware_redraw_uses_prior"] = bool(max(abs(x - y) for x, y in zip(hand_mix, ca.post[0, 0, 1])) < 1e-15)
    assert out["change_aware_redraw_uses_prior"]
    out["summary_uniform"] = prior_summary("uniform")
    out["summary_alternative"] = prior_summary(ALT)
    return out


# --- simulation ----------------------------------------------------------------------------------------------------

def original_seeds(family: str) -> list:
    seeds = sorted({int(m.group(1)) for d in (ORIGINAL_REF / family).iterdir()
                    if (m := re.match(r"W\d-s(\d+)-reference_", d.name))})
    return seeds


def _one(args):
    from m2m.config import cell
    from m2m.engine import run_world
    c, s, kind, h, prior, work = args
    return str(run_world(cell(c), s, Path(work), agent=f"reference:{kind}", hazard=h, prior=prior))


def simulate(prior: str, family: str, work: Path, jobs: int) -> dict:
    work = Path(work)
    if work.resolve() == (ORIGINAL_REF / family).resolve():
        raise SystemExit("refusing to write into the original reference directory")
    work.mkdir(parents=True, exist_ok=True)
    seeds = original_seeds(family)
    tasks = [(c, s, k, h, prior, str(work)) for s in seeds for c in CELLS for k, h in LEARNERS]
    with ProcessPoolExecutor(jobs) as ex:
        done = list(ex.map(_one, tasks, chunksize=8))
    return {"family": family, "prior": prior, "seeds": len(seeds), "worlds": len(done)}


# --- world comparison ----------------------------------------------------------------------------------------------

def canonical(ev: dict) -> dict:
    ev = dict(ev)
    ev.pop("ts", None)
    drop = VOLATILE_PAYLOAD.get(ev["type"])
    if drop:
        ev["payload"] = {k: v for k, v in ev["payload"].items() if k not in drop}
    return ev


def compare_worlds(orig: Path, new: Path) -> dict:
    from m2m.events import read_events
    a = {d.name for d in Path(orig).iterdir() if d.is_dir()}
    b = {d.name for d in Path(new).iterdir() if d.is_dir()}
    out = {"original": len(a), "new": len(b), "only_original": sorted(a - b)[:10], "only_new": sorted(b - a)[:10],
           "identical_bytes": 0, "identical_canonical": 0, "different": []}
    volatile_keys = set()
    for name in sorted(a & b):
        pa, pb = Path(orig) / name / "events.jsonl", Path(new) / name / "events.jsonl"
        if sha(pa) == sha(pb):
            out["identical_bytes"] += 1
            out["identical_canonical"] += 1
            continue
        ea, eb = list(read_events(pa)), list(read_events(pb))
        if len(ea) == len(eb) and all(canonical(x) == canonical(y) for x, y in zip(ea, eb)):
            out["identical_canonical"] += 1
            for x, y in zip(ea, eb):
                if x != y:
                    volatile_keys |= {"ts"} if x.get("ts") != y.get("ts") else set()
                    volatile_keys |= {f"{x['type']}.{k}" for k in VOLATILE_PAYLOAD.get(x["type"], ())
                                      if x["payload"].get(k) != y["payload"].get(k)}
        else:
            out["different"].append(name)
        cb = Path(new) / name / "calls.jsonl"
        if cb.exists() and cb.stat().st_size:
            out["different"].append(name + " (non-empty calls.jsonl)")
    out["volatile_fields_that_differed"] = sorted(volatile_keys)
    out["pass"] = (not out["different"] and a == b and out["identical_canonical"] == len(a))
    return out


# --- frozen analyses under the substitution ------------------------------------------------------------------------

def run_frozen_analysis(prior: str, family: str, study: str, work: Path, out: str, look=None) -> dict:
    import m2m.engine as eng
    real = eng.run_world
    expected = ORIGINAL_REF / family
    calls = {"n": 0}
    work = Path(work)

    def redirected(cfg, seed, out_root, **kw):
        if Path(out_root) != expected:
            raise RuntimeError(f"unexpected out_root {out_root}")
        if "prior" in kw:
            raise RuntimeError("frozen script passed a prior")
        calls["n"] += 1
        return real(cfg, seed, work, prior=prior, **kw)

    before = sorted(p.name for p in expected.iterdir())
    eng.run_world = redirected
    argv = sys.argv
    sys.argv = [str(FROZEN_EA), family, study, out] + ([] if look is None else ["--look", str(look)])
    try:
        runpy.run_path(str(FROZEN_EA), run_name="__main__")
    finally:
        sys.argv = argv
        eng.run_world = real
    after = sorted(p.name for p in expected.iterdir())
    if before != after:
        raise RuntimeError("the original reference directory changed")
    return {"redirected_calls": calls["n"], "original_dir_unchanged": True, "frozen_sha256": sha(FROZEN_EA)}


def run_frozen_x1x3(prior: str, study: str, reference_root: str, out: str) -> dict:
    import m2m.policies as pol
    real = pol.make_prior

    def default_prior(kind: str = prior):
        return real(kind)

    pol.make_prior = default_prior
    argv = sys.argv
    sys.argv = [str(FROZEN_X), study, reference_root, out]
    try:
        g = runpy.run_path(str(FROZEN_X), run_name="__main__")
    finally:
        sys.argv = argv
        pol.make_prior = real
    if not np.array_equal(g["PRIOR"], real(prior)):
        raise RuntimeError("frozen X1/X3 PRIOR is not the requested prior")
    return {"frozen_sha256": sha(FROZEN_X), "prior_checked": True}


# --- JSON comparison -----------------------------------------------------------------------------------------------

def _walk(a, b, path, diffs, skipped):
    if path and path[-1] in VOLATILE_JSON:
        if a != b:
            skipped.append("/".join(path))
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                diffs.append("/".join(path + [k]) + " missing on one side")
            else:
                _walk(a[k], b[k], path + [k], diffs, skipped)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append("/".join(path) + " length")
        for i, (x, y) in enumerate(zip(a, b)):
            _walk(x, y, path + [str(i)], diffs, skipped)
    elif isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return
    elif a != b:
        diffs.append("/".join(path))


def compare_json(recorded: str, new: str) -> dict:
    a, b = json.loads(Path(recorded).read_text()), json.loads(Path(new).read_text())
    diffs, skipped = [], []
    _walk(a, b, [], diffs, skipped)
    return {"recorded": recorded, "new": new, "n_value_differences": len(diffs), "differences": diffs[:50],
            "volatile_hash_fields_differing": skipped, "pass": not diffs}


# --- side-by-side summary ------------------------------------------------------------------------------------------

PRIMARY = ("greedy", "thompson", "change_aware_h20")
ALL_L = PRIMARY + ("change_aware_h40", "change_aware_h10")
FAM = {"haiku": ("haiku_final157.json", "claude-haiku-5-5"), "terra": ("terra_20.json", "gpt-6.1-terra")}


def _used(fam, iv):
    if not iv or iv.get("n", 0) < 2:
        return None
    if fam == "haiku":
        return iv["boot_look_adjusted"]
    return [min(iv["boot95"][0], iv["t95"][0]), max(iv["boot95"][1], iv["t95"][1])]


def _e(iv):
    """Estimate, 95% bootstrap and t intervals, and their union (the convention of the X1/X3 results note for Terra)."""
    if not iv or iv.get("n", 0) < 2:
        return None
    b, t = iv["boot95"], iv["t95"]
    return {"estimate": iv["estimate"], "boot95": b, "t95": t, "union95": [min(b[0], t[0]), max(b[1], t[1])], "n": iv["n"]}


def summarize(orig_dir: Path, alt_dir: Path) -> dict:
    out = {}
    for fam, (fn, xf) in FAM.items():
        res = {}
        for tag, d in (("uniform", orig_dir), ("alternative", alt_dir)):
            ea = json.loads((d / fn).read_text())
            xx = json.loads((d / "x1_x3_results.json").read_text())["families"][xf]
            r = {"learner_psi_SR": {}, "matched_psi_SR": {}, "matched_psi_A": {}, "classes": {}, "persistence": {},
                 "x1_learner": {}, "x1_matched_still_under": {}, "x1_errF": {}, "x3": {}, "x1_posterior_class": {}}
            for n in ALL_L:
                ref = ea["reference"][n]
                r["learner_psi_SR"][n] = dict(_e(ref["psi_SR"]), interval_used=_used(fam, ref["psi_SR"]))
                for k, dst in (("psi_SR", "matched_psi_SR"), ("psi_A", "matched_psi_A")):
                    for fmt in ("", "@phase"):
                        iv = ref[f"llm_minus_ref_{k}{fmt}"]
                        r[dst][n + (fmt or "@session")] = {"estimate": iv["estimate"], "interval_used": _used(fam, iv),
                                                           "boot95": iv["boot95"], "n": iv["n"]}
            for k in ("psi_SR", "psi_SR@phase", "psi_A", "psi_A@phase"):
                c = ea.get(f"classification_{k}")
                r["classes"][k] = None if c is None else {"class": c["class"], "by_learner": c["by_learner"]}
            r["persistence"] = {c: v["class"] for c, v in ea.get("classification_persistence", {}).items()}
            for n in ALL_L:
                xr = xx["x1_reference"][n]
                r["x1_learner"][n] = {"still_under_SR_pooled": _e(xr["S_minus_R_pooled"]["under_still_under"]),
                                      "errE_SR_pooled": _e(xr["S_minus_R_pooled"]["under_errE"]),
                                      "under_share_W4": xr["level_W4"]["under_share"]["estimate"],
                                      "still_under_S4_R4": _e(xr["S4_minus_R4"]["under_still_under"]),
                                      "errF_E_S4_R4": _e(xr["S4_minus_R4"]["errF_E"])}
                for t in ("@session", "@phase"):
                    m = xx["x1_matched"][t][n]
                    r["x1_matched_still_under"][n + t] = _e(m["S_minus_R_pooled"]["under_still_under"])
                    r["x1_errF"][n + t] = _e(m["S4_minus_R4"]["errF_E"])
            for t in ("@session", "@phase"):
                x3 = xx["x3"][t]
                q = {}
                for f in ("E_err_true", "E_st_err_true", "E_ca_err_true", "E_diff_st", "E_diff_ca", "E_gap_st"):
                    q[f] = {"W4": x3["level_W4"][f]["estimate"], "W5": x3["level_W5"][f]["estimate"],
                            "S_minus_R": _e(x3["S_minus_R_advantage"][f])}
                q["share_of_stationary_correction"] = (q["E_err_true"]["S_minus_R"]["estimate"]
                                                       / q["E_st_err_true"]["S_minus_R"]["estimate"])
                r["x3"][t] = q
                r["x1_posterior_class"][t] = {"still_under_SR_pooled": _e(
                    xx["x1_posterior_class"][t]["S_minus_R_pooled"]["under_still_under"]),
                    "under_share_W4": xx["x1_posterior_class"][t]["level_W4"]["under_share"]["estimate"]}
            res[tag] = r
        out[fam] = res
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    s = sub.add_parser("simulate"); s.add_argument("prior"); s.add_argument("family"); s.add_argument("work")
    s.add_argument("--jobs", type=int, default=10)
    s = sub.add_parser("compare-worlds"); s.add_argument("orig"); s.add_argument("new")
    s = sub.add_parser("analysis"); [s.add_argument(x) for x in ("prior", "family", "study", "work", "out")]
    s.add_argument("--look", type=int, default=None)
    s = sub.add_parser("x1x3"); [s.add_argument(x) for x in ("prior", "study", "reference_root", "out")]
    s = sub.add_parser("compare-json"); s.add_argument("recorded"); s.add_argument("new")
    s = sub.add_parser("summarize"); s.add_argument("orig_dir"); s.add_argument("alt_dir"); s.add_argument("out")
    a = ap.parse_args()
    if a.cmd == "selftest":
        r = selftest()
    elif a.cmd == "simulate":
        r = simulate(a.prior, a.family, Path(a.work), a.jobs)
    elif a.cmd == "compare-worlds":
        r = compare_worlds(Path(a.orig), Path(a.new))
    elif a.cmd == "analysis":
        r = run_frozen_analysis(a.prior, a.family, a.study, Path(a.work), a.out, a.look)
    elif a.cmd == "x1x3":
        r = run_frozen_x1x3(a.prior, a.study, a.reference_root, a.out)
    elif a.cmd == "summarize":
        r = summarize(Path(a.orig_dir), Path(a.alt_dir))
        Path(a.out).write_text(json.dumps(r, indent=1))
        r = {"wrote": a.out}
    else:
        r = compare_json(a.recorded, a.new)
    print(json.dumps(r, indent=1, default=float))
