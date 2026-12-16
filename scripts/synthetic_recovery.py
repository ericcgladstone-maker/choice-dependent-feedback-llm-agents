"""Post-evaluation synthetic recovery and coverage check of the frozen primary estimator (decision log 10.54).
No model calls. Specification: analysis/evaluation/synthetic_recovery/SPEC.md. Everything that determines the result
(fixtures, scenarios, parameters, seeds, repetitions, thresholds) is fixed in this file and the committed
calibration.json before any execution.

Part 1, known-answer fixtures: synthetic world rows are passed through the frozen seed_values and interval functions
of evaluation_analysis.py, and psi_SR and psi_A must equal the stipulated values within 1e-12.
Part 2, interval calibration: each simulated experiment draws one sequence of 157 independent seed blocks (G of W1,
W2, W4, W5), and the frozen interval function is applied to its nested prefixes of 20, 53, 100 and 157 seeds.

Usage:
  PYTHONPATH=src:scripts python3 scripts/synthetic_recovery.py CALIBRATION_JSON OUT_JSON          (full run)
  PYTHONPATH=src:scripts python3 scripts/synthetic_recovery.py CALIBRATION_JSON - --smoke         (execution test:
      3 repetitions per scenario, prints nothing about fixture or coverage results, writes nothing)
"""
import json
import math
import sys
import zlib
from fractions import Fraction as Q
from pathlib import Path

import numpy as np

from evaluation_analysis import CORE, LOOKS, interval, seed_values

CELLS = ("W1", "W2", "W4", "W5")
REPS = 2000
MASTER = 20261208
PSI_TRUE = 0.010              # stipulated mean interaction in every stochastic scenario
TOL = 1e-12
NOMINAL_MARGINAL = 1 - 0.05 / len(LOOKS)   # 0.9875
NOMINAL_JOINT = 0.95
MATERIAL_JOINT = 0.93
MATERIAL_MARGINAL = 0.975     # twice the nominal miss rate at a single look
W_SR = np.array([CORE["psi_SR"][0][c] for c in CELLS], float)   # W1 -1, W2 +1, W4 +1, W5 -1


# ---------------------------------------------------------------- Part 1: known-answer fixtures

def fixture_blocks():
    """Each fixture: list of (seed, {cell: [G values, one per branch]}), and the stipulated mean psi_SR and psi_A as
    exact fractions. Values are exact rationals converted to float only when passed to the frozen code."""
    base = [(Q(1, 10), Q(2, 25)), (Q(-1, 20), Q(-3, 50)), (Q(0), Q(1, 100)), (Q(3, 20), Q(7, 50)), (Q(-1, 50), Q(0))]
    fx = {}

    def make(fn):
        return [(5000001 + i, {c: [v] for c, v in fn(a, b, i).items()}) for i, (a, b) in enumerate(base)]

    # K1 zero interaction: equal history effect h under S and R
    fx["K1_zero"] = (make(lambda a, b, i: {"W1": a, "W2": b, "W4": a + Q(3, 20), "W5": b + Q(3, 20)}), Q(0), None)
    # K2 positive interaction 1/20, carried by W4
    fx["K2_positive"] = (make(lambda a, b, i: {"W1": a, "W2": b, "W4": a + Q(3, 20) + Q(1, 20), "W5": b + Q(3, 20)}),
                         Q(1, 20), None)
    # K3 negative interaction -1/25, carried by W5
    fx["K3_negative"] = (make(lambda a, b, i: {"W1": a, "W2": b, "W4": a + Q(3, 20), "W5": b + Q(3, 20) + Q(1, 25)}),
                         Q(-1, 25), None)
    # K4 strong history effect 2/5 and regime effect 1/5 in both histories, no interaction
    fx["K4_history_no_interaction"] = (
        make(lambda a, b, i: {"W1": a, "W2": a + Q(1, 5), "W4": a + Q(2, 5), "W5": a + Q(2, 5) + Q(1, 5)}),
        Q(0), Q(-1, 5))
    # K5 interaction spread over all four cells (+1/100 W4, -1/100 W1, -1/100 W5, +1/100 W2), seed-varying extra
    # i/200 on W4: psi_s = 1/25 + i/200, mean 1/25 + 1/100
    fx["K5_spread_interaction"] = (
        make(lambda a, b, i: {"W1": a - Q(1, 100), "W2": b + Q(1, 100), "W4": a + Q(3, 20) + Q(1, 100) + Q(i, 200),
                              "W5": b + Q(3, 20) - Q(1, 100)}),
        Q(1, 25) + Q(1, 100), None)
    # K6 duplicate branches averaged within seed: seed 1 has two W4 branches (+1/10 and +3/10 over a), mean +1/5
    k6 = make(lambda a, b, i: {"W1": a, "W2": b, "W4": a + Q(1, 5), "W5": b + Q(1, 5)})
    a0 = base[0][0]
    k6[0][1]["W4"] = [a0 + Q(1, 10), a0 + Q(3, 10)]
    fx["K6_duplicate_branches"] = (k6, Q(0), None)
    # K7 a seed lacking W5 is excluded: remaining four seeds carry psi 1/20, the incomplete seed would carry 1
    k7 = make(lambda a, b, i: {"W1": a, "W2": b, "W4": a + Q(3, 20) + Q(1, 20), "W5": b + Q(3, 20)})
    k7[2][1]["W4"] = [base[2][0] + Q(1)]
    del k7[2][1]["W5"]
    fx["K7_incomplete_seed_excluded"] = (k7, Q(1, 20), None)
    return fx


def run_fixtures():
    out = {}
    for name, (blocks, psi_sr, psi_a) in fixture_blocks().items():
        rows = [{"seed": s, "label": c, "row": {"G": float(v)}} for s, d in blocks for c, vs in d.items() for v in vs]
        got = {}
        for k in ("psi_SR", "psi_A"):
            vals = seed_values(rows, *CORE[k])
            got[k] = interval(k, vals)
        exp_a = psi_a
        if exp_a is None:   # psi_A = W4 - W5, exact mean over complete seeds
            comp = [d for _, d in blocks if set(CELLS) <= set(d)]
            exp_a = sum((sum(d["W4"]) / len(d["W4"]) - sum(d["W5"]) / len(d["W5"])) for d in comp) / len(comp)
        err_sr = abs(got["psi_SR"]["estimate"] - float(psi_sr))
        err_a = abs(got["psi_A"]["estimate"] - float(exp_a))
        out[name] = {"expected_psi_SR": str(psi_sr), "expected_psi_A": str(exp_a), "n_seeds": got["psi_SR"]["n"],
                     "abs_error_psi_SR": err_sr, "abs_error_psi_A": err_a, "pass": err_sr <= TOL and err_a <= TOL}
    # constant psi across seeds: every interval must collapse to the value
    rows = [{"seed": 5000001 + i, "label": c, "row": {"G": v}} for i in range(20)
            for c, v in zip(CELLS, (0.3 + i / 100, 0.2, 0.33 + i / 100, 0.2))]
    iv = interval("psi_SR", seed_values(rows, *CORE["psi_SR"]))
    ends = iv["boot95"] + iv["t95"] + iv["boot_look_adjusted"]
    err = max(abs(e - 0.03) for e in ends + [iv["estimate"]])
    out["K8_constant_psi_degenerate_intervals"] = {"expected_psi_SR": "3/100", "max_abs_error": err, "pass": err <= TOL}
    return out


# ---------------------------------------------------------------- Part 2: coverage simulation

def scenarios(cal):
    mu = np.array(cal["cell_means"], float)
    mu[2] += PSI_TRUE - float(W_SR @ mu)            # shift W4 so the generating mean psi_SR equals PSI_TRUE
    cov = np.array(cal["cell_cov"], float)
    obs = np.array(cal["blocks"], float)
    centered = obs - obs.mean(0)
    chol = np.linalg.cholesky(cov)
    sd_psi = float(cal["psi_SR_sd"])

    def gauss(rng, n):
        return mu + rng.standard_normal((n, 4)) @ chol.T

    def empirical(rng, n):
        return mu + centered[rng.integers(0, len(centered), n)]

    def t3(rng, n, df=3):
        z = rng.standard_normal((n, 4)) @ chol.T * math.sqrt((df - 2) / df)
        return mu + z / np.sqrt(rng.chisquare(df, n) / df)[:, None]

    def skewed(rng, n, k=0.5):
        u = (rng.gamma(k, 1.0, n) - k) / math.sqrt(k) * 0.5 * sd_psi
        x = gauss(rng, n)
        x[:, 2] += u
        return x

    return {"S1_gaussian": gauss, "S2_empirical_blocks": empirical, "S3_multivariate_t3": t3,
            "S4_skewed_heterogeneous_interaction": skewed}


def simulate(gen, name, reps):
    rng = np.random.default_rng([MASTER, zlib.crc32(name.encode())])
    kinds = ("boot_look_adjusted", "boot95", "t95")
    hit = {k: np.zeros((reps, len(LOOKS)), bool) for k in kinds}
    half = np.zeros((reps, len(LOOKS)))
    for r in range(reps):
        X = gen(rng, max(LOOKS))
        psi = X @ W_SR
        for j, n in enumerate(LOOKS):
            iv = interval("psi_SR", {5000001 + i: float(psi[i]) for i in range(n)})
            for k in kinds:
                hit[k][r, j] = iv[k][0] <= PSI_TRUE <= iv[k][1]
            half[r, j] = (iv["boot_look_adjusted"][1] - iv["boot_look_adjusted"][0]) / 2

    def p(x):
        m = float(x.mean())
        return {"coverage": m, "mc_se": math.sqrt(m * (1 - m) / len(x))}

    la = hit["boot_look_adjusted"]
    return {"reps": reps,
            "look_adjusted_marginal": {str(n): p(la[:, j]) for j, n in enumerate(LOOKS)},
            "look_adjusted_joint": p(la.all(1)),
            "boot95_marginal_descriptive": {str(n): p(hit["boot95"][:, j]) for j, n in enumerate(LOOKS)},
            "t95_marginal_descriptive": {str(n): p(hit["t95"][:, j]) for j, n in enumerate(LOOKS)},
            "mean_look_adjusted_half_width": {str(n): float(half[:, j].mean()) for j, n in enumerate(LOOKS)}}


def classify(res):
    j = res["look_adjusted_joint"]
    near = abs(j["coverage"] - MATERIAL_JOINT) < 2 * j["mc_se"]
    joint = ("material undercoverage" if j["coverage"] < MATERIAL_JOINT and not near else
             "near threshold, unresolved at this Monte Carlo precision" if near else
             "meets joint target" if j["coverage"] >= NOMINAL_JOINT else "below target, not material")
    marg = {}
    for n, m in res["look_adjusted_marginal"].items():
        nr = abs(m["coverage"] - MATERIAL_MARGINAL) < 2 * m["mc_se"]
        marg[n] = ("material undercoverage" if m["coverage"] < MATERIAL_MARGINAL and not nr else
                   "near threshold, unresolved at this Monte Carlo precision" if nr else
                   "meets marginal target" if m["coverage"] >= NOMINAL_MARGINAL else "below target, not material")
    return {"joint": joint, "marginal": marg}


if __name__ == "__main__":
    cal_path, out_path = sys.argv[1], sys.argv[2]
    smoke = "--smoke" in sys.argv
    cal = json.loads(Path(cal_path).read_text())
    if smoke:
        run_fixtures()
        for name, gen in scenarios(cal).items():
            simulate(gen, name, 3)
        print("smoke: executed, results not displayed")
        sys.exit(0)
    import hashlib
    res = {"status": "post-evaluation diagnostic (decision log 10.54). Does not satisfy the original G1 timing "
                     "requirement and does not revise any registered interval or classification.",
           "calibration_sha256": hashlib.sha256(Path(cal_path).read_bytes()).hexdigest(),
           "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "psi_true": PSI_TRUE, "reps": REPS, "master_seed": MASTER, "looks": list(LOOKS),
           "targets": {"marginal": NOMINAL_MARGINAL, "joint": NOMINAL_JOINT, "material_joint": MATERIAL_JOINT,
                       "material_marginal": MATERIAL_MARGINAL},
           "fixtures": run_fixtures(), "scenarios": {}}
    for name, gen in scenarios(cal).items():
        r = simulate(gen, name, REPS)
        r["interpretation"] = classify(r)
        res["scenarios"][name] = r
    Path(out_path).write_text(json.dumps(res, indent=1))
    print("written", out_path)
