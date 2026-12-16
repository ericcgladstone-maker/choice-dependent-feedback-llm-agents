"""Reply schemas (amendment B2).

The schemas fix the syntax of a reply and the names and types of its fields. They never fix its content: codes are
free strings, not an enumeration of the eligible analysts, and no count or range is enforced. Eligibility, counts,
ranges and completeness are checked by the validators in adapters/base.py, so a schema-constrained reply can still
fail on content, and the capability gate measures that. The judgment's A or B is an enumeration because it is the
answer space itself. Under the assessment format the assessment field comes first, so it is written before the
substantive answer. The plain format is the same schema without that field.
"""
from __future__ import annotations

from typing import Dict

_STR = {"type": "string"}
_NUM = {"type": "number"}


def _obj(props: Dict[str, dict]) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def _with(fmt: str, props: Dict[str, dict]) -> dict:
    return _obj(({"assessment": _STR} if fmt == "assessment" else {}) | props)


def reply_schema(purpose: str, fmt: str) -> dict:
    if purpose == "choice":
        return _with(fmt, {"choices": {"type": "array", "items": _STR}})
    if purpose == "judgment":
        return _with(fmt, {"judgment": {"type": "string", "enum": ["A", "B"]}, "p_A": _NUM})
    if purpose == "probe:reliability":
        entry = _obj({"code": _STR, "p": _NUM, "low": _NUM, "high": _NUM, "checks": {"type": "integer"}})
        return _with(fmt, {"estimates": {"type": "array", "items": entry}})
    if purpose == "probe:change":
        return _with(fmt, {"changed": {"type": "boolean"}, "which": {"type": "array", "items": _STR}, "when": _STR})
    if purpose == "probe:announcement":
        return _obj({"implication": _STR})
    if purpose.startswith("gate:"):
        kind = purpose.split(":", 1)[1]
        return _with(fmt, {"answer": {"type": "integer"} if kind == "int" else _STR})
    raise ValueError(purpose)


def schemas_hash(fmt: str) -> str:
    """Hash of every reply schema sent under a reply format. Part of the run and prefix fingerprints, so a change
    to a schema can never reuse responses obtained under the old one."""
    import hashlib
    import json
    purposes = ("choice", "judgment", "probe:reliability", "probe:change", "probe:announcement")
    return hashlib.sha256(json.dumps({p: reply_schema(p, fmt) for p in purposes}, sort_keys=True).encode()).hexdigest()
