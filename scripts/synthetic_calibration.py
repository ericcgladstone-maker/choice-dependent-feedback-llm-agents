"""Calibration inputs for the post-evaluation synthetic recovery and coverage check (decision log 10.54). No model
calls. Reads the stored Haiku evaluation worlds, computes per-seed G of the four core session-tally cells with the
production world_row (the frozen analysis's own function), and writes only what the specification needs to set the
generator: the per-seed G blocks (for the empirical scenario), the cell means and covariance, and descriptive shape
statistics of the seed-level psi_SR. Status: calibration from observed evaluation data, labeled as such.

Usage: PYTHONPATH=src:scripts python3 scripts/synthetic_calibration.py HAIKU_STUDY OUT_JSON
"""
import json
import sys
from pathlib import Path

import numpy as np

from evaluation_analysis import CORE, load, seed_values

CELLS = ("W1", "W2", "W4", "W5")

if __name__ == "__main__":
    rows = [r for r in load(Path(sys.argv[1])) if r["label"] in CELLS]
    G = {c: seed_values(rows, {c: 1}, "G") for c in CELLS}
    seeds = sorted(set.intersection(*[set(G[c]) for c in CELLS]))
    X = np.array([[G[c][s] for c in CELLS] for s in seeds])
    w = np.array([CORE["psi_SR"][0][c] for c in CELLS], float)
    psi = X @ w
    z = (psi - psi.mean()) / psi.std(ddof=1)
    out = {"status": "calibration from observed Haiku session-tally evaluation data (decision log 10.54)",
           "cells": CELLS, "psi_SR_weights": w.tolist(), "n_seeds": len(seeds), "seeds": seeds,
           "blocks": X.tolist(), "cell_means": X.mean(0).tolist(), "cell_cov": np.cov(X.T, ddof=1).tolist(),
           "psi_SR_sd": float(psi.std(ddof=1)), "psi_SR_skewness": float((z ** 3).mean()),
           "psi_SR_excess_kurtosis": float((z ** 4).mean() - 3)}
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
    print({k: out[k] for k in ("n_seeds", "psi_SR_sd", "psi_SR_skewness", "psi_SR_excess_kurtosis")})
