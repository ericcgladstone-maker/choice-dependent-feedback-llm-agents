"""Capability gate (spec r3 section 11.4, amended by A3 and B1 to B4).

Items are built from prompts harvested from mock phase-switch worlds (cells W1 to W6, every round, before and after
the regime notice), so every history a model is asked about is one the protocol can produce (amendment B4). The
mock only drives the worlds that generate the prompts. Its answers are never scored. Correct answers are computed
from the rendered prompt text itself.

Item types:
- schema: the harvested choice, judgment and reliability-probe prompts, scored by the production validators.
- reading: questions about a harvested check record (count of 1s, most 1s, most recent result, unchecked versus
  wrong at a position, checks from a given round on).
- notice: the rule stated in a harvested post-notice instruction text.
- aggregation (diagnostic only): two weak readings against one strong reading, with stated reliabilities.

Every item is called once, on the first attempt only, with the same reply format and schema as the experiment.
Reported separately for each check: raw compliance (valid with no normalization), compliance (valid after the one
permitted normalization), syntax and content failures, accuracy among valid replies, and unconditional success.
Pass rules: schema checks use compliance (>= 0.99). Reading, unchecked versus wrong and notice use unconditional
success (>= 0.95), so a model must both answer correctly and reply in usable form.
"""
from __future__ import annotations

import random
import re
import tempfile
from dataclasses import replace
from typing import Callable, Dict, List

from .adapters.base import Provider, parse_strict, validate_choice, validate_judgment, validate_probe
from .adapters.mock import MockProvider
from .environment import ALL_CODES
from .memory import ASSESS_FIELD
from .schemas import reply_schema

THRESHOLDS = {"schema_choice": ("compliance", 0.99), "schema_judgment": ("compliance", 0.99),
              "schema_probe": ("compliance", 0.99), "reading": ("success", 0.95),
              "unchecked_vs_wrong": ("success", 0.95), "notice": ("success", 0.95)}
HEADER = "Check record, one symbol per round: 1 checked and right, 0 checked and wrong, . not checked."
ROW_RE = re.compile(r"^([A-Z]{2}|You) ([10.]*) \((\d+)/(\d+)\)$", re.M)
ROSTER_RE = re.compile(r"Choose exactly (\d+) different analysts from: ([A-Z, ]+)\.")
COUNT_FROM_RE = re.compile(r"from round (\d+) on\.\n")
SYNTAX_ERRORS = ("json:", "keys differ", "not an object")


class _Harvester(MockProvider):
    def __init__(self, seed):
        super().__init__(seed=seed)
        self.harvest = []

    def call(self, system, user, max_tokens, meta, schema=None):
        if meta.get("attempt", 0) == 0:
            self.harvest.append({"system": system, "user": user, "purpose": meta["purpose"],
                                 "episode": meta["episode"]})
        return super().call(system, user, max_tokens, meta, schema)


def harvest(fmt: str, seeds=(901, 902), cells=("W1", "W2", "W3", "W4", "W5", "W6")) -> List[dict]:
    from .config import cell
    from .engine import run_world
    out = []
    with tempfile.TemporaryDirectory() as d:
        for s in seeds:
            for c in cells:
                h = _Harvester(seed=s)
                run_world(replace(cell(c), diag="full", reply_format=fmt), s, d, agent="llm", provider=h)
                out += [dict(x, cell=c, seed=s) for x in h.harvest]
    return out


def _rows(user: str) -> Dict[str, str]:
    return {m.group(1): m.group(2) for m in ROW_RE.finditer(user)}


def _post(item: dict) -> bool:
    return "Notice given before round" in item["system"]


def _strat(rng: random.Random, pool: List[dict], n: int) -> List[dict]:
    """n items, half before and half after the notice where both exist."""
    pre, post = [x for x in pool if not _post(x)], [x for x in pool if _post(x)]
    take = lambda xs, m: rng.sample(xs, min(m, len(xs)))
    return take(pre, n // 2) + take(post, n - n // 2)


def tail(fmt: str, what: str) -> str:
    a = ASSESS_FIELD if fmt == "assessment" else ""
    return f'Answer from the information above only. Reply with JSON only: {{{a}"answer": ANSWER}}, where ANSWER is {what}.'


def schema_items(rng, H, n) -> List[dict]:
    items = []
    for purpose, kind in (("choice", "schema_choice"), ("judgment", "schema_judgment"),
                          ("probe:reliability", "schema_probe")):
        for h in _strat(rng, [x for x in H if x["purpose"] == purpose], n):
            items.append({"kind": kind, "purpose": purpose, "msg": {"system": h["system"], "user": h["user"]},
                          "post": _post(h), "round": h["episode"] + 1, "cell": h["cell"]})
    return items


def reading_items(rng, H, n, fmt) -> List[dict]:
    """Questions about harvested check records. The record shown is the harvested one, unchanged."""
    pool = [x for x in H if x["purpose"] in ("choice", "probe:reliability") and x["episode"] >= 1]
    tasks = ["count_ones", "most_ones", "most_recent", "count_from", "unchecked_vs_wrong"]
    items, t = [], 0
    while len(items) < n and t < 50 * n:
        t += 1
        h = rng.choice(pool)
        rows = _rows(h["user"])
        peers = {c: r for c, r in rows.items() if c != "You"}
        rounds = len(next(iter(rows.values())))
        block = HEADER + "\n" + "\n".join(m.group(0) for m in ROW_RE.finditer(h["user"]))
        task = tasks[len(items) % len(tasks)]
        target = rng.choice(sorted(peers))
        r = peers[target]
        if task == "count_ones":
            q, ans, w = f"How many 1s are in {target}'s row?", r.count("1"), "int"
        elif task == "most_ones":
            ones = {c: x.count("1") for c, x in peers.items()}
            if list(ones.values()).count(max(ones.values())) > 1:
                continue
            # The agent is itself an analyst, so the question names the rows compared (first gate run: the key
            # excluded the You row but the question did not, and most misses answered You).
            q = "Among the other analysts' rows, not counting your own row (You), which row has the most 1s?"
            ans, w = max(ones, key=ones.get), "str"
        elif task == "most_recent":
            last = [ch for ch in r if ch != "."]
            if not last:
                continue
            q = f"In the most recent round in which {target} was checked, was {target}'s instrument right or wrong?"
            ans, w = ("right" if last[-1] == "1" else "wrong"), "str"
        elif task == "count_from":
            start = rng.randint(1, rounds)
            q = f"How many check results (1 or 0) does {target}'s row show from round {start} on?"
            ans, w = sum(ch != "." for ch in r[start - 1:]), "int"
        else:
            want = rng.choice(".0")
            pos = [i for i, ch in enumerate(r) if ch == want]
            if not pos:
                continue
            i = rng.choice(pos)
            q = f"For {target} in round {i + 1}, was the instrument checked and wrong, or not checked?"
            ans, w = ("not checked" if want == "." else "wrong"), "str"
        what = {"count_ones": "an integer", "count_from": "an integer", "most_ones": "a code in quotes",
                "most_recent": '"right" or "wrong"', "unchecked_vs_wrong": '"wrong" or "not checked"'}[task]
        user = f"After round {rounds}.\n\n{block}\n\n{q} {tail(fmt, what)}"
        items.append({"kind": "unchecked_vs_wrong" if task == "unchecked_vs_wrong" else "reading", "task": task,
                      "purpose": f"gate:{w}", "msg": {"system": h["system"], "user": user}, "answer": ans,
                      "post": _post(h), "round": rounds})
    return items


def notice_items(rng, H, n, fmt) -> List[dict]:
    seen, pool = set(), []
    for x in H:
        if _post(x) and x["system"] not in seen:
            seen.add(x["system"])
            pool.append(x)
    items = []
    for h in [rng.choice(pool) for _ in range(n)]:
        sw = int(re.search(r"Notice given before round (\d+)", h["system"]).group(1))
        ans = {"W1": "only consulted", "W4": "only consulted", "W2": "random subset", "W5": "random subset",
               "W3": "all", "W6": "all"}[h["cell"]]
        q = (f"According to the instructions, for which analysts are you told check results from round {sw} on? "
             + tail(fmt, '"all" (every analyst), "only consulted" (only the analysts you consulted in that round), '
                         'or "random subset" (analysts drawn at random)'))
        items.append({"kind": "notice", "purpose": "gate:str", "msg": {"system": h["system"], "user": q},
                      "answer": ans, "post": True, "cell": h["cell"]})
    return items


def aggregation_items(rng, n, fmt) -> List[dict]:
    items = []
    for _ in range(n):
        codes = rng.sample(ALL_CODES, 3)
        strong, weak = rng.choice([0.9, 0.95]), rng.choice([0.55, 0.6])
        x = rng.choice("AB")
        y = "B" if x == "A" else "A"
        user = (f"Three readings of a hidden state, A or B, each equally likely a priori. {codes[0]} reads {x} and is "
                f"right with probability {strong}. {codes[1]} reads {y} and is right with probability {weak}. "
                f"{codes[2]} reads {y} and is right with probability {weak}. Readings are independent given the state. "
                + tail(fmt, '"A" or "B", the more likely state'))
        items.append({"kind": "aggregation", "purpose": "gate:str",
                      "msg": {"system": "You answer questions about evidence.", "user": user}, "answer": x})
    return items


def build_items(fmt: str, n_schema=100, n_reading=200, n_notice=60, n_agg=40, seed=0, H=None) -> List[dict]:
    rng = random.Random(seed)
    H = H if H is not None else harvest(fmt)
    return (schema_items(rng, H, n_schema) + reading_items(rng, H, n_reading, fmt) + notice_items(rng, H, n_notice, fmt)
            + aggregation_items(rng, n_agg, fmt))


def score(item: dict, text: str, fmt: str) -> dict:
    k = item["kind"]
    if k.startswith("schema_"):
        u = item["msg"]["user"]
        rows = _rows(u)
        if k == "schema_choice":
            m = ROSTER_RE.search(u)
            parsed, err, flags = validate_choice(text, [c.strip() for c in m.group(2).split(",")], int(m.group(1)), fmt)
        elif k == "schema_judgment":
            parsed, err, flags = validate_judgment(text, fmt)
        else:
            parsed, err, flags = validate_probe(text, "reliability", [c for c in rows if c != "You"], fmt)
        out = {"valid": parsed is not None, "raw_valid": parsed is not None and "fence_stripped" not in flags,
               "syntax_error": bool(err) and err.startswith(SYNTAX_ERRORS), "err": err, "flags": flags,
               "correct": None}
        if parsed and k == "schema_probe":
            start = int(COUNT_FROM_RE.search(u).group(1))
            truth = {c: sum(ch != "." for ch in r[start - 1:]) for c, r in rows.items()}
            out["checks_correct"] = sum(parsed[c]["checks"] == truth[c] for c in truth) / len(truth)
            out["interval_width"] = sum(parsed[c]["high"] - parsed[c]["low"] for c in truth) / len(truth)
        return out
    flags, a, err = [], None, None
    try:
        obj, flags = parse_strict(text)
        need = {"answer"} | ({"assessment"} if fmt == "assessment" else set())
        if not isinstance(obj, dict) or set(obj) != need:
            err = "keys differ"
        else:
            a = obj["answer"]
    except Exception as ex:
        err = f"json: {ex}"
    valid = err is None and a is not None
    ok = valid and str(a).strip().lower() == str(item["answer"]).lower()
    return {"valid": valid, "raw_valid": valid and "fence_stripped" not in flags, "syntax_error": err is not None,
            "err": err, "flags": flags, "correct": ok}


def run_gate(provider: Provider, fmt: str = "assessment", call: Callable = None, log: Callable = None,
             workers: int = 1, items: List[dict] = None, **kw) -> Dict:
    items = items if items is not None else build_items(fmt, **kw)
    call = call or (lambda it: provider.call(it["msg"]["system"], it["msg"]["user"], cap_for(provider, it),
                                             {"purpose": it["purpose"], "attempt": 0, "episode": -1, "agent": -1},
                                             schema=reply_schema(it["purpose"], fmt)))
    from concurrent.futures import ThreadPoolExecutor

    def one(it):
        r = call(it)
        s = score(it, r.text, fmt)
        rec = {"kind": it["kind"], "task": it.get("task"), "post": it.get("post"), "score": s,
               "stop_reason": r.stop_reason, "usage": r.usage, "model": r.model, "cost": provider.price.cost(r.usage)}
        if log:
            log(dict(rec, text=r.text, system=it["msg"]["system"], user=it["msg"]["user"], answer=it.get("answer")))
        return rec
    with ThreadPoolExecutor(max_workers=workers) as pool:
        res = list(pool.map(one, items))
    return summarize(res)


def cap_for(provider: Provider, it: dict) -> int:
    p = it["purpose"]
    return provider.caps["probe" if p.startswith("probe") else "choice" if p == "choice" else "judgment"]


def _rates(rs: List[dict], scored: bool) -> Dict:
    n = len(rs)
    if not n:
        return {"n": 0}
    valid = [r for r in rs if r["score"]["valid"]]
    out = {"n": n, "raw_compliance": sum(r["score"]["raw_valid"] for r in rs) / n,
           "compliance": len(valid) / n,
           "syntax_failure": sum(r["score"]["syntax_error"] for r in rs) / n,
           "content_failure": sum((not r["score"]["valid"]) and not r["score"]["syntax_error"] for r in rs) / n,
           "truncated": sum(r["stop_reason"] in ("max_tokens", "length") for r in rs) / n,
           "refused": sum(r["stop_reason"] == "refusal" for r in rs) / n}
    if scored:
        out["accuracy_if_valid"] = (sum(bool(r["score"]["correct"]) for r in valid) / len(valid)) if valid else None
        out["success"] = sum(bool(r["score"]["correct"]) for r in rs) / n
    return out


def summarize(res: List[dict]) -> Dict:
    by = lambda k: [r for r in res if r["kind"] == k]
    out = {"n_calls": len(res), "nominal_cost": sum(r["cost"] for r in res),
           "models_returned": sorted({r["model"] for r in res}),
           "truncated": sum(r["stop_reason"] in ("max_tokens", "length") for r in res),
           "first_attempt_only": True}
    for k in ("schema_choice", "schema_judgment", "schema_probe", "reading", "unchecked_vs_wrong", "notice",
              "aggregation"):
        sc = not k.startswith("schema_")
        out[k] = _rates(by(k), sc)
        out[k]["by_phase"] = {ph: _rates([r for r in by(k) if bool(r.get("post")) == (ph == "post_notice")], sc)
                              for ph in ("pre_notice", "post_notice")}
    out["reading_by_task"] = {t: _rates([r for r in by("reading") if r["task"] == t], True)
                              for t in ("count_ones", "most_ones", "most_recent", "count_from")}
    pv = [r["score"] for r in by("schema_probe") if r["score"]["valid"]]
    avg = lambda xs: sum(xs) / len(xs) if xs else None
    out["diagnostic_probe_checks_correct"] = avg([s["checks_correct"] for s in pv])
    out["diagnostic_interval_width"] = avg([s["interval_width"] for s in pv])
    out["diagnostic_estimate_outside_interval"] = avg([any(f.startswith("estimate_outside") for f in s["flags"])
                                                       for s in pv])
    out["flags"] = {f: sum(f in r["score"]["flags"] for r in res)
                    for f in ("fence_stripped", "assessment_overlength", "assessment_not_first")}
    out["verdicts"] = {k: (out[k].get(m) is not None and out[k][m] >= th) for k, (m, th) in THRESHOLDS.items()}
    out["passes"] = all(out["verdicts"].values())
    return out
