"""Manuscript Figure 1 data: F's excess consultation share by round, from frozen per-world event logs.

Descriptive reporting authorized by Eric, relayed from GPT, 2026-12-08 (decision log 10.72). No model calls, no
simulation, no new estimand, no hypothesis test.

Outcome. The registered per-round quantity behind G (src/m2m/metrics.py, world_metrics): C_Ft = D_Ft / (N k), where
D_Ft counts the choosers that selected F in round t, minus the chance share 1/N. G is the mean of C_Ft - 1/N over the
equalization window (0-based indices L+1 .. L+E-1, rounds 10 to 20). Every choice event counts, as in world_metrics.

Worlds.
  - LLM worlds: every completed world under runs/evaluation/<model>/ whose label (evaluation_analysis.label) is
    W1, W2, W4 or W5, with or without @phase. Prefix worlds and the @plain arm are excluded.
  - Reference learners: the stored worlds under runs/evaluation_reference/<family>/ that the frozen analysis
    generated (greedy, Thompson, change-aware h = 1/20). Learners do not read the tally, so one learner series
    serves both tally formats, as in the frozen analysis.

Aggregation, as in evaluation_analysis.seed_values. Duplicate branches are averaged within seed and cell. A seed
enters a panel only if all four core cells are present for it. The plotted value is the mean over those seeds. The
band is a pointwise 95% percentile bootstrap over seeds (10,000 resamples, numpy seed 20261208), descriptive only.

Check. For each panel, the mean over rounds 10 to 20 of the plotted series must equal the mean of the production
G (world_from_events) over the same seeds, to 1e-12. The script stops otherwise.

Usage: PYTHONPATH=src:scripts python3 scripts/figure1_series.py RUNS_ROOT OUT_DIR
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluation_analysis import label
from m2m.analysis import world_from_events
from m2m.config import WorldConfig
from m2m.events import read_events

CORE = ("W1", "W2", "W4", "W5")
LEARNERS = {("reference:greedy", None): "greedy", ("reference:thompson", None): "thompson",
            ("reference:change_aware", 0.05): "change_aware_h20"}


def series(evs):
    man = evs[0]["payload"]
    cfg = WorldConfig(**man["config"])
    tape = next(e for e in evs if e["type"] == "tape")["payload"]
    F = tape["focal"]
    D = np.zeros(cfg.T)
    for e in evs:
        if e["type"] == "choice" and F in e["payload"]["selected"]:
            D[e["episode_id"]] += 1
    return cfg, man, D / (cfg.N * cfg.k) - 1 / cfg.N


def collect(paths, keyfn):
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))   # panel -> seed -> cell -> [(series, G)]
    hashes = {}
    for p in paths:
        if p.parent.name.startswith("prefix-"):
            continue
        evs = list(read_events(p))
        if evs[-1]["type"] != "world_complete":
            continue
        cfg, man, s = series(evs)
        key = keyfn(cfg, man)
        if key is None:
            continue
        panel, cell = key
        G = world_from_events(evs)["metrics"]["G"]
        by[panel][man["seed"]][cell].append((s, G))
        hashes[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return by, hashes


def summarize(by, L, E, rng_seed=20261208, B=10000):
    out, checks = {}, {}
    for panel, seeds in sorted(by.items()):
        keep = sorted(s for s, d in seeds.items() if set(CORE) <= set(d))
        for cell in CORE:
            X = np.array([np.mean([x[0] for x in seeds[s][cell]], axis=0) for s in keep])     # [n, T]
            Gp = np.array([np.mean([x[1] for x in seeds[s][cell]]) for s in keep])
            mean = X.mean(0)
            rng = np.random.default_rng(rng_seed)
            idx = rng.integers(0, len(keep), size=(B, len(keep)))
            boot = X[idx].mean(1)                                                              # [B, T]
            lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
            win = float(mean[L + 1:L + E].mean())
            dev = abs(win - float(Gp.mean()))
            if dev > 1e-12:
                raise SystemExit(f"check failed: {panel} {cell} window mean {win} vs production G {Gp.mean()}")
            out[(panel, cell)] = (mean, lo, hi, len(keep))
            checks[f"{panel}|{cell}"] = {"n_seeds": len(keep), "window_mean": win, "production_G_mean": float(Gp.mean())}
    return out, checks


def main(root: Path, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    fam = {"haiku": "claude-haiku-5-5", "terra": "gpt-6.1-terra"}
    allres, allchecks, allhashes = {}, {}, {}
    for f, model in fam.items():
        def llm_key(cfg, man, f=f):
            lab = label(cfg)
            base = lab.split("@")[0]
            if base not in CORE or "@plain" in lab:
                return None
            return (f"{f}|llm|{'phase' if '@phase' in lab else 'session'}", base)

        def ref_key(cfg, man, f=f):
            k = (man["agent"], None if man["agent"] != "reference:change_aware" else round(man["hazard"], 6))
            name = LEARNERS.get(k)
            if name is None or cfg.cell not in CORE:
                return None
            return (f"{f}|{name}|both", cfg.cell)

        for paths, kf in ((sorted((root / "evaluation" / model).rglob("events.jsonl")), llm_key),
                          (sorted((root / "evaluation_reference" / f).rglob("events.jsonl")), ref_key)):
            by, hs = collect(paths, kf)
            res, ch = summarize(by, L=8, E=12)
            allres.update(res); allchecks.update(ch); allhashes.update(hs)
    with open(outdir / "figure1_series.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "agent", "tally", "cell", "round", "mean_excess_share", "pointwise_lo95",
                    "pointwise_hi95", "n_seeds"])
        for (panel, cell), (m, lo, hi, n) in sorted(allres.items()):
            fa, ag, ta = panel.split("|")
            for t in range(len(m)):
                w.writerow([fa, ag, ta, cell, t + 1, f"{m[t]:.6f}", f"{lo[t]:.6f}", f"{hi[t]:.6f}", n])
    combined = hashlib.sha256("".join(f"{p}  {h}\n" for p, h in sorted(allhashes.items())).encode()).hexdigest()
    json.dump({"checks": allchecks, "n_logs": len(allhashes), "combined_logs_sha256": combined,
               "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
              open(outdir / "figure1_manifest.json", "w"), indent=1)
    print(json.dumps(allchecks, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
