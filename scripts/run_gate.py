"""Capability gate runner (stage 3). Paid. Every call reserves its worst-case cost in the persistent spend ledger
(ceiling $25, the combined feasibility cap) before it is sent. Raw responses go off Drive; the summary goes to
analysis/gate/. Usage: PYTHONPATH=src python3 scripts/run_gate.py MODEL [--n-schema N] [--smoke]
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

from m2m.adapters.anthropic_provider import AnthropicProvider
from m2m.adapters.gemini_provider import GeminiProvider
from m2m.adapters.ledger import Price, SpendLedger, worst_case
from m2m.adapters.openai_provider import OpenAIProvider
from m2m.gate import build_items, cap_for, run_gate
from m2m.schemas import reply_schema

ROOT = Path(__file__).resolve().parents[1]
OFF = Path.home() / "NonDrive_Scratch" / "M2M_Network_Platform"
LEDGER = OFF / "spend_ledger.jsonl"
# Prices verified 2026-12-04 from platform.claude.com/docs/en/about-claude/pricing and
# developers.openai.com/api/docs/pricing (standard tier, prompts under 100K tokens).
MODELS = {
    "claude-haiku-5-5": lambda: AnthropicProvider("claude-haiku-5-5", Price(0.10, 0.50, cached_input=0.01), thinking="disabled"),
    "claude-haiku-5-5:adaptive-low": lambda: AnthropicProvider("claude-haiku-5-5", Price(0.10, 0.50, cached_input=0.01),
                                                                thinking="adaptive", effort="low"),
    "claude-sonnet-5-5": lambda: AnthropicProvider("claude-sonnet-5-5", Price(2.0, 10.0, cached_input=0.10), thinking="between_tools"),
    "gpt-4.1-mini": lambda: OpenAIProvider("gpt-4.1-mini", Price(0.40, 1.60, cached_input=0.10)),
    # configurable reasoning explicitly disabled (amendment B2), not left at the model's default
    "gpt-6-luna": lambda: OpenAIProvider("gpt-6-luna", Price(0.10, 0.50, cached_input=0.01), reasoning_effort="none"),
    # second-family screen (2026-12-04). Prices as reported by GPT from OpenAI's model pages, not yet checked here.
    "gpt-5.6-luna": lambda: OpenAIProvider("gpt-5.6-luna", Price(0.20, 1.20), reasoning_effort="none"),
    "gpt-5.4-mini-2026-03-17": lambda: OpenAIProvider("gpt-5.4-mini-2026-03-17", Price(0.75, 4.50), reasoning_effort="none"),
    "gpt-6.1-terra": lambda: OpenAIProvider("gpt-6.1-terra", Price(1.00, 5.00), reasoning_effort="none"),
    # extension Part 2 (decision log 10.84). Price from ai.google.dev pricing, Standard paid tier, read 2026-12-11.
    "gemini-2.5-flash-lite": lambda: GeminiProvider("gemini-2.5-flash-lite", Price(0.10, 0.40), thinking={"thinkingBudget": 0}),
}
# Extension gates are charged to the configuration's own evaluation ledger, shared with production
# (ceiling from analysis/evaluation/authorization.json), not to the feasibility ledger.
EXT_LEDGER = {"gemini-2.5-flash-lite": ("spend_ledger_eval_google.jsonl", "gemini")}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--format", default="assessment", choices=["assessment", "plain"])
    ap.add_argument("--n-schema", type=int, default=100)
    ap.add_argument("--n-reading", type=int, default=200)
    ap.add_argument("--n-notice", type=int, default=60)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--item-seed", type=int, default=0, help="item draw; a fresh draw also uses fresh harvest worlds")
    ap.add_argument("--kinds", default=None, help="comma-separated item kinds to run, e.g. reading,unchecked_vs_wrong")
    a = ap.parse_args()
    prov = MODELS[a.model]()
    if a.model in EXT_LEDGER:
        fname, fam = EXT_LEDGER[a.model]
        auth = json.loads((ROOT / "analysis" / "evaluation" / "authorization.json").read_text()).get(fam, {})
        if "ceiling" not in auth:
            raise SystemExit(f"no authorized ceiling for {fam}")
        led = SpendLedger(OFF / fname, ceiling=float(auth["ceiling"]), label=f"evaluation-{fam}")
    else:
        led = SpendLedger(LEDGER, ceiling=25.0, label="feasibility")
    tag = f"{a.model.replace(':', '_')}-{a.format}"
    out = OFF / "runs" / "gate" / tag
    out.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    raw = open(out / f"calls-{int(time.time())}.jsonl", "a")

    def call(it):
        c = cap_for(prov, it)
        est = (len(it["msg"]["system"]) + len(it["msg"]["user"])) // 2 + 64
        rid = led.reserve(worst_case(prov.price, est, c, prov.reasoning_allowance, rerequests=0), meta={"gate": tag})
        try:
            r = prov.call(it["msg"]["system"], it["msg"]["user"], c,
                          {"purpose": it["purpose"], "attempt": 0, "episode": -1, "agent": -1},
                          schema=reply_schema(it["purpose"], a.format))
        except Exception:
            led.commit(rid, led.open[rid], meta={"gate": tag, "assumed": True})
            raise
        led.commit(rid, prov.price.cost(r.usage), meta={"gate": tag, "usage": r.usage})
        return r

    def log(rec):
        with lock:
            raw.write(json.dumps(rec) + "\n"); raw.flush()

    n = (2, 5, 2, 1) if a.smoke else (a.n_schema, a.n_reading, a.n_notice, 40)
    from m2m.gate import harvest
    H = harvest(a.format) if a.item_seed == 0 else harvest(a.format, seeds=(901 + 10 * a.item_seed, 902 + 10 * a.item_seed))
    items = build_items(a.format, n_schema=n[0], n_reading=n[1], n_notice=n[2], n_agg=n[3], seed=a.item_seed, H=H)
    if a.item_seed:
        tag += f"-draw{a.item_seed}"
    if a.kinds:
        items = [it for it in items if it["kind"] in a.kinds.split(",")]
        tag += "-" + a.kinds.replace(",", "+")
    res = run_gate(prov, fmt=a.format, items=items, call=call, log=log, workers=8)
    res.update(model_requested=a.model, reply_format=a.format, provider=prov.identity(),
               price_per_mtok=[prov.price.input, prov.price.output], ledger_committed_after=led.committed,
               smoke=a.smoke, date=time.strftime("%Y-%m-%d"))
    if not a.smoke:
        (ROOT / "analysis" / "gate").mkdir(parents=True, exist_ok=True)
        (ROOT / "analysis" / "gate" / f"{tag}-n{len(items)}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
