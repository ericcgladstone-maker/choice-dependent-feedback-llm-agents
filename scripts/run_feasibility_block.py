"""Feasibility block runner (r3 stage 4, amendment A5, decision log 10.22). Paid.

One block is the four phase-switch cells W1, W2, W4 and W5 at one seed. W1 and W2 (history P) branch from one
formation prefix and W4 and W5 (history A) from another, on the same tape. One duplicate branch of W4 (amendment A2). Every call reserves its worst-case cost in the persistent spend
ledger (ceiling $25, the combined feasibility cap) before it is sent. Worlds are written off Drive.
Feasibility seeds are 1001 to 1004. They are never reused in evaluation. The second family's first block uses seed 1001,
the tape of the first Haiku block, so the two families can be compared on one tape.
Usage: PYTHONPATH=src python3 scripts/run_feasibility_block.py SEED [--model claude-haiku-5-5]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from m2m.adapters.anthropic_provider import AnthropicProvider
from m2m.adapters.ledger import Price, SpendLedger
from m2m.adapters.openai_provider import OpenAIProvider
from m2m.config import cell
from m2m.engine import run_block

OFF = Path.home() / "NonDrive_Scratch" / "M2M_Network_Platform"
LEDGER = OFF / "spend_ledger.jsonl"
STUDY = OFF / "runs" / "feasibility"
MODELS = {
    # price verified 2026-12-04 (gate report); thinking disabled as in the gate
    "claude-haiku-5-5": lambda: AnthropicProvider("claude-haiku-5-5", Price(0.10, 0.50, cached_input=0.01), thinking="disabled"),
    # second family (decision log 10.25): passed the gate on the fresh draw (gate report). Standard price $1 / $5 per
    # million tokens as verified by GPT on 2026-12-05. No cached rate was verified, so cached input is billed at the
    # full input rate, which overstates cost if the provider caches. Reasoning effort none, as in the gate.
    "gpt-6.1-terra": lambda: OpenAIProvider("gpt-6.1-terra", Price(1.00, 5.00), reasoning_effort="none"),
}
CELLS = ("W1", "W2", "W4", "W5")
FEAS_SEEDS = (1001, 1002, 1003, 1004)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int)
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--tally", default="session", choices=["session", "phase"],
                    help="phase: tally-format sensitivity (decision log 10.27), fresh prefixes, no duplicate branch")
    a = ap.parse_args()
    if a.seed not in FEAS_SEEDS:
        raise SystemExit(f"seed {a.seed} is not a feasibility seed {FEAS_SEEDS}")
    prov = MODELS[a.model]()
    led = SpendLedger(LEDGER, ceiling=25.0, label=f"feasibility-{a.model}-{a.tally}-s{a.seed}")
    before = led.committed
    sub = a.model if a.tally == "session" else f"{a.model}-phase-tally"
    out = STUDY / sub / f"block-s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {}
    for group in (("W4", "W5"), ("W1", "W2")):
        kw = {} if a.tally == "session" else {"tally_format": "phase"}
        res.update(run_block([cell(c, **kw) for c in group], a.seed, out, prov, ledger=led,
                             replicates={"W4": 2} if a.tally == "session" else None, study_root=STUDY))
    summary = {"model": a.model, "seed": a.seed, "cells": CELLS, "tally_format": a.tally,
               "duplicate": "W4" if a.tally == "session" else None,
               "worlds": {k: [str(p) for p in v] for k, v in res.items()},
               "spent": round(led.committed - before, 4), "ledger_committed_after": round(led.committed, 4),
               "minutes": round((time.time() - t0) / 60, 1), "date": time.strftime("%Y-%m-%d %H:%M")}
    (out / "block_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
