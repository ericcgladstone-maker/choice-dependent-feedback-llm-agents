"""Provider interface, schema validation, re-requests and fallbacks (spec r2 section 11)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .ledger import Price


class QuotaStop(RuntimeError):
    """Daily limit, exhausted credit or a billing refusal: retrying cannot help. Worlds stop cleanly."""


@dataclass
class ProviderResponse:
    text: str
    stop_reason: str
    usage: Dict[str, int]
    model: str
    request_id: str
    latency: float
    metadata: Dict = field(default_factory=dict)


class Provider:
    """Stateless: each call sends only the given system and user text."""
    name = "base"
    model = "none"
    price = Price(0.0, 0.0)
    max_input_tokens = 4000
    caps = {"choice": 1024, "judgment": 512, "probe": 1536}
    reasoning_allowance = 0
    decoding: Dict = {}

    def identity(self) -> Dict:
        """Everything about the provider that can change a response. Part of the run fingerprint."""
        return {"provider": self.name, "model": self.model, "decoding": self.decoding,
                "caps": self.caps, "reasoning_allowance": self.reasoning_allowance,
                "structured": self.structured}

    structured = False          # True when the provider enforces the reply's JSON schema (amendment B2)

    def call(self, system: str, user: str, max_tokens: int, meta: Dict, schema: Optional[Dict] = None) -> ProviderResponse:
        """schema: the reply's JSON schema. Providers with structured output enforce it, others ignore it."""
        raise NotImplementedError


WORD_RE = re.compile(r"\S+")
ASSESSMENT_WORDS = 100
FENCE_RE = re.compile(r"\A```(?:json)?[ \t]*\n(.*)\n```\Z", re.S)


class StrictJSONError(ValueError):
    pass


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise StrictJSONError(f"duplicate keys {sorted({k for k in keys if keys.count(k) > 1})}")
    return dict(pairs)


def _no_constants(name):
    raise StrictJSONError(f"nonstandard number {name}")


def parse_strict(text: str) -> Tuple[object, List[str]]:
    """No free-text extraction or repair (amendment B3). The reply, stripped of surrounding whitespace, must be one
    JSON value. The only permitted normalization removes exactly one Markdown code fence enclosing the whole reply,
    and it is flagged. Duplicate keys and NaN or Infinity are rejected."""
    t = text.strip()
    flags: List[str] = []
    m = FENCE_RE.match(t)
    if m:
        t, flags = m.group(1).strip(), ["fence_stripped"]
    return json.loads(t, object_pairs_hook=_no_duplicates, parse_constant=_no_constants), flags


def _isnum(x) -> bool:
    return not isinstance(x, bool) and isinstance(x, (int, float))


def _assessment(obj: dict, fmt: str, flags: List[str], payload: set) -> Optional[str]:
    """Checks the reply's keys for the reply format and the assessment field. Returns an error or None."""
    need = payload | ({"assessment"} if fmt == "assessment" else set())
    if set(obj) != need:
        return f"keys differ: missing {sorted(need - set(obj))}, extra {sorted(set(obj) - need)}"
    if fmt == "assessment":
        a = obj["assessment"]
        if not isinstance(a, str):
            return "assessment not a string"
        if len(WORD_RE.findall(a)) > ASSESSMENT_WORDS:
            flags.append("assessment_overlength")
        if list(obj)[0] != "assessment":
            flags.append("assessment_not_first")
    return None


def _load(text: str):
    try:
        obj, flags = parse_strict(text)
    except Exception as ex:
        return None, f"json: {ex}", []
    if not isinstance(obj, dict):
        return None, "not an object", flags
    return obj, None, flags


def validate_choice(text: str, roster: List[str], k: int, fmt: str = "assessment"):
    obj, err, flags = _load(text)
    if err:
        return None, err, flags
    err = _assessment(obj, fmt, flags, {"choices"})
    if err:
        return None, err, flags
    ch = obj["choices"]
    if not isinstance(ch, list) or len(ch) != k or not all(isinstance(c, str) for c in ch):
        return None, "choices not a list of k strings", flags
    if len(set(ch)) != k:
        return None, "duplicate choices", flags
    bad = [c for c in ch if c not in roster]
    if bad:
        return None, f"ineligible choices {bad}", flags
    return {"choices": ch}, None, flags


def validate_judgment(text: str, fmt: str = "assessment"):
    obj, err, flags = _load(text)
    if err:
        return None, err, flags
    err = _assessment(obj, fmt, flags, {"judgment", "p_A"})
    if err:
        return None, err, flags
    if obj["judgment"] not in ("A", "B"):
        return None, "judgment not A or B", flags
    p = obj["p_A"]
    if not _isnum(p) or not 0 <= p <= 1:
        return None, "p_A not a probability", flags
    if (p > 0.5 and obj["judgment"] == "B") or (p < 0.5 and obj["judgment"] == "A"):
        flags.append("judgment_probability_inconsistent")
    return {"judgment": obj["judgment"], "p_A": float(p)}, None, flags


def validate_probe(text: str, kind: str, codes: List[str], fmt: str = "assessment"):
    obj, err, flags = _load(text)
    if err:
        return None, err, flags
    if kind == "reliability":
        # Amendments A3 and B1: one entry per instrument, each with an estimate, an 80% interval and a count of
        # checks shown in the current phase. Required: one entry for every code and You, no others, numeric fields
        # in range, low <= high, checks a non-negative integer. Flagged: an estimate outside its own interval.
        err = _assessment(obj, fmt, flags, {"estimates"})
        if err:
            return None, err, flags
        est = obj["estimates"]
        if not isinstance(est, list) or not all(isinstance(v, dict) for v in est):
            return None, "estimates not a list of objects", flags
        need = list(codes) + ["You"]
        seen = [v.get("code") for v in est]
        if sorted(map(str, seen)) != sorted(need) or len(seen) != len(set(seen)):
            return None, f"codes differ: missing {sorted(set(need) - set(map(str, seen)))}, extra or repeated " \
                         f"{sorted(c for c in map(str, seen) if c not in need or seen.count(c) > 1)}", flags
        out = {}
        for v in est:
            c = v["code"]
            if set(v) != {"code", "p", "low", "high", "checks"}:
                return None, f"{c}: entry must have exactly code, p, low, high, checks", flags
            if not all(_isnum(v[f]) and 0 <= v[f] <= 1 for f in ("p", "low", "high")):
                return None, f"{c}: p, low or high not a probability", flags
            if v["low"] > v["high"]:
                return None, f"{c}: low above high", flags
            n = v["checks"]
            if not _isnum(n) or n < 0 or float(n) != int(n):
                return None, f"{c}: checks not a non-negative integer", flags
            if not v["low"] <= v["p"] <= v["high"]:
                flags.append(f"estimate_outside_interval:{c}")
            out[c] = {"p": float(v["p"]), "low": float(v["low"]), "high": float(v["high"]), "checks": int(n)}
        return out, None, flags
    if kind == "change":
        err = _assessment(obj, fmt, flags, {"changed", "which", "when"})
        if err:
            return None, err, flags
        if not isinstance(obj["changed"], bool) or not isinstance(obj["which"], list) or not isinstance(obj["when"], str):
            return None, "change probe malformed", flags
        bad = [c for c in obj["which"] if c not in set(codes) | {"You"}]
        if bad:
            return None, f"unknown codes {bad}", flags
        return {k: obj[k] for k in ("changed", "which", "when")}, None, flags
    if kind == "announcement":
        if set(obj) != {"implication"} or not isinstance(obj["implication"], str):
            return None, "implication missing", flags
        return obj, None, flags
    raise ValueError(kind)


def assessment_of(text: str) -> Optional[str]:
    """The assessment of a reply that has passed validation. Logged for analysis, never shown to any agent."""
    obj, _ = parse_strict(text)
    a = obj.get("assessment") if isinstance(obj, dict) else None
    return a if isinstance(a, str) else None
