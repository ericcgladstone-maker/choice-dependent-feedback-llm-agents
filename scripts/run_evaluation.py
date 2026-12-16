"""Main-evaluation runner (stage 5 protocol, STAGE5-MAIN-EVALUATION-PROTOCOL.md; decision log 10.31). Paid.

Seed index i (1-based) maps to world seed 5000000 + i. The allocation per index is fixed by the protocol:
  Haiku (claude-haiku-5-5), i = 1..157:
    core, session:  (W4, W5) and (W1, W2), each sharing one prefix; with W6 and W3 added to those blocks for i <= 20
    core, phase:    (W4, W5) and (W1, W2) with tally_format "phase"
    modules, i <= 30:  W1n, W4n, WA1, WA4, WI1, WI4, and WP4S; WP4F for i <= 20, sharing WP4S's prefix
    validation, i <= 10: W4 with reply_format "plain" (reason-free arm)
  Terra (gpt-6.1-terra), i = 1..20: core in both formats, as for Haiku without F cells
The interim-review gate: an index above the family's authorized_through value in
analysis/evaluation/authorization.json is refused. That file is written only on Eric's recorded approval.
Each provider has its own spend ledger and ceiling. A returned model identifier other than the expected one stops
the run. Feasibility and mapping seeds cannot occur, since every seed is above 5000000.
Usage: M2M_ENV_FILE=... PYTHONPATH=src python3 scripts/run_evaluation.py FAMILY FIRST LAST [--parallel 4] [--dry]
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from m2m.adapters.anthropic_provider import AnthropicProvider
from m2m.adapters.gemini_provider import GeminiProvider
from m2m.adapters.ledger import Price, SpendLedger
from m2m.adapters.openai_provider import OpenAIProvider
from m2m.config import cell
from m2m.engine import run_block
from m2m.events import read_events

ROOT = Path(__file__).resolve().parents[1]
OFF = Path.home() / "NonDrive_Scratch" / "M2M_Network_Platform"
STUDY = OFF / "runs" / "evaluation"
AUTH = ROOT / "analysis" / "evaluation" / "authorization.json"
SEED0 = 5_000_000
FAMILIES = {
    "haiku": {"model": "claude-haiku-5-5", "n": 157, "ledger": "spend_ledger_eval_anthropic.jsonl",
              "make": lambda: AnthropicProvider("claude-haiku-5-5", Price(0.10, 0.50, cached_input=0.01), thinking="disabled")},
    "terra": {"model": "gpt-6.1-terra", "n": 20, "ledger": "spend_ledger_eval_openai.jsonl",
              "make": lambda: OpenAIProvider("gpt-6.1-terra", Price(1.00, 5.00), reasoning_effort="none")},
    # extension Part 2 (decision log 10.84): core in both formats, as for Terra, 60 indices
    "gemini": {"model": "gemini-2.5-flash-lite", "n": 60, "ledger": "spend_ledger_eval_google.jsonl",
               "make": lambda: GeminiProvider("gemini-2.5-flash-lite", Price(0.10, 0.40), thinking={"thinkingBudget": 0})},
}


def plan(family: str, i: int):
    """Blocks for seed index i: list of (label, [cells with overrides])."""
    ph = {"tally_format": "phase"}
    out = []
    if family == "haiku":
        out.append(("core-session-A", [cell(c) for c in (("W4", "W5", "W6") if i <= 20 else ("W4", "W5"))]))
        out.append(("core-session-P", [cell(c) for c in (("W1", "W2", "W3") if i <= 20 else ("W1", "W2"))]))
        out.append(("core-phase-A", [cell(c, **ph) for c in ("W4", "W5")]))
        out.append(("core-phase-P", [cell(c, **ph) for c in ("W1", "W2")]))
        if i <= 30:
            for c in ("W1n", "W4n", "WA1", "WA4", "WI1", "WI4"):
                out.append((f"module-{c}", [cell(c)]))
            # WP4F is compared with W6, which runs on indices 1 to 20 only (decision log 10.34)
            out.append(("module-WP", [cell("WP4S"), cell("WP4F")] if i <= 20 else [cell("WP4S")]))
        if i <= 10:
            out.append(("validation-plain-W4", [cell("W4", reply_format="plain")]))
    else:
        for lab, cs, kw in (("core-session-A", ("W4", "W5"), {}), ("core-session-P", ("W1", "W2"), {}),
                            ("core-phase-A", ("W4", "W5"), ph), ("core-phase-P", ("W1", "W2"), ph)):
            out.append((lab, [cell(c, **kw) for c in cs]))
    return out


def returned_models(world: Path):
    return {e["payload"].get("model") for e in read_events(world / "events.jsonl")
            if e["type"] == "provider_call" and e["payload"].get("model")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=list(FAMILIES))
    ap.add_argument("first", type=int)
    ap.add_argument("last", type=int)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--mock", action="store_true", help="mock provider, separate study root, no cost, no gate")
    a = ap.parse_args()
    F = FAMILIES[a.family]
    auth = json.loads(AUTH.read_text()) if AUTH.exists() else {}
    fa = auth.get(a.family, {})
    if not (1 <= a.first <= a.last <= F["n"]):
        raise SystemExit(f"indices must lie in 1..{F['n']}")
    if a.dry:
        for i in range(a.first, a.last + 1):
            print(i, SEED0 + i, [(lab, [c.cell + ("-ph" if c.tally_format == "phase" else "") +
                                        ("-plain" if c.reply_format == "plain" else "") for c in cs]) for lab, cs in plan(a.family, i)])
        raise SystemExit(0)
    if a.mock:
        from m2m.adapters.mock import MockProvider
        STUDY = OFF / "runs" / "evaluation_mock" / a.family
        F = dict(F, make=lambda: MockProvider(seed=a.first), ledger="mock_ledger.jsonl", model=f"mock-{a.family}")
        fa = {"authorized_through": F["n"], "ceiling": 1e9}
    if a.last > fa.get("authorized_through", 0):
        raise SystemExit(f"index {a.last} exceeds authorized_through={fa.get('authorized_through', 0)} for {a.family} "
                         f"({AUTH})")
    prov = F["make"]()
    led = SpendLedger((STUDY if a.mock else OFF) / F["ledger"], ceiling=float(fa["ceiling"]), label=f"evaluation-{a.family}")
    stop = threading.Event()
    log = open(STUDY / f"{a.family}-run-log.jsonl", "a") if STUDY.exists() else None

    def one(i):
        # Complete-seed-block rule (decision log 10.83, item 3): any failure in a block (ceiling, QuotaStop, model
        # change, withdrawal) stops new blocks from starting; blocks in flight end at their checkpoints.
        try:
            return _one(i)
        except BaseException:
            stop.set()
            raise

    def _one(i):
        if stop.is_set():
            return None
        seed = SEED0 + i
        out = STUDY / F["model"] / f"seed-{seed}"
        out.mkdir(parents=True, exist_ok=True)
        t0, before = time.time(), led.committed
        res = {}
        for lab, cs in plan(a.family, i):
            if stop.is_set():
                return None
            r = run_block(cs, seed, out, prov, ledger=led, study_root=STUDY)
            for c, ws in r.items():
                for w in ws:
                    got = returned_models(w)
                    if not a.mock and got - {F["model"]}:
                        stop.set()
                        raise RuntimeError(f"returned model {sorted(got)} differs from {F['model']} in {w}")
                res.setdefault(f"{lab}:{c}", []).extend(str(w) for w in ws)
        summ = {"family": a.family, "index": i, "seed": seed, "worlds": res, "minutes": round((time.time() - t0) / 60, 1),
                "ledger_after": round(led.committed, 4), "date": time.strftime("%Y-%m-%d %H:%M")}
        (out / "seed_summary.json").write_text(json.dumps(summ, indent=1))
        return summ

    STUDY.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=a.parallel) as pool:
        for s in pool.map(one, range(a.first, a.last + 1)):
            if s:
                print(json.dumps({k: s[k] for k in ("index", "seed", "minutes", "ledger_after")}), flush=True)
