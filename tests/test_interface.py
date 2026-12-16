"""Re-requests, fallbacks, budget stops and context limits (spec r2 sections 11.1, 11.2, 14)."""
from pathlib import Path

import pytest

from m2m.adapters.base import validate_choice, validate_judgment
from m2m.adapters.ledger import BudgetExceeded, Price, SpendLedger
from m2m.adapters.mock import MockProvider
from m2m.config import cell
from m2m.engine import ContextTooLong, run_world
from m2m.events import read_events
from m2m.verify import verify_world


def test_rerequest_and_fallback_logged(tmp_path):
    w = run_world(cell("C4"), 1, tmp_path, agent="llm", provider=MockProvider(seed=1, invalid_rate=0.3))
    evs = list(read_events(Path(w) / "events.jsonl"))
    rereq = [e for e in evs if e["type"] == "validation" and e["payload"]["rerequest"]]
    fb = [e for e in evs if e["type"] == "fallback"]
    assert rereq and fb
    assert verify_world(w) == []
    ch = [e for e in evs if e["type"] == "choice" and e["payload"]["fallback"]]
    assert len(ch) == len([f for f in fb if f["payload"]["call"] == "choice"])


def test_budget_stop_then_resume(tmp_path):
    price = Price(0.40, 1.60)
    led = SpendLedger(tmp_path / "s.jsonl", ceiling=0.01)
    with pytest.raises(BudgetExceeded):
        run_world(cell("C4"), 2, tmp_path, agent="llm", provider=MockProvider(seed=2, price=price), ledger=led, world_id="w")
    evs = list(read_events(tmp_path / "w" / "events.jsonl"))
    assert evs[-1]["type"] == "world_stopped"
    assert led.committed <= 0.01
    led2 = SpendLedger(tmp_path / "s.jsonl", ceiling=1.0)
    w = run_world(cell("C4"), 2, tmp_path, agent="llm", provider=MockProvider(seed=2, price=price), ledger=led2, world_id="w")
    assert verify_world(w) == []


def test_context_limit_stops_world(tmp_path):
    p = MockProvider(seed=3)
    p.max_input_tokens = 500
    with pytest.raises(ContextTooLong):
        run_world(cell("C4"), 3, tmp_path, agent="llm", provider=p)


def test_validators():
    """Amendment B3: strict JSON, one permitted and flagged normalization (a single enclosing code fence)."""
    roster = ["KQ", "TA", "MB", "ZZ"]
    long = " ".join(["w"] * 101)
    ok, err, flags = validate_choice('{"assessment": "%s", "choices": ["KQ", "TA", "MB"]}' % long, roster, 3)
    assert ok == {"choices": ["KQ", "TA", "MB"]} and flags == ["assessment_overlength"]
    ok, err, flags = validate_choice('```json\n{"assessment": "", "choices": ["KQ","TA","MB"]}\n```', roster, 3)
    assert ok and flags == ["fence_stripped"]                       # empty assessment allowed, fence flagged
    ok, err, flags = validate_choice('{"choices": ["KQ","TA","MB"], "assessment": "a"}', roster, 3)
    assert ok and flags == ["assessment_not_first"]
    assert validate_choice('{"choices": ["KQ","TA","MB"]}', roster, 3, "plain")[0]
    for bad in ('{"choices": ["KQ","TA","MB"]}',                                     # assessment missing
                '{"assessment": "a", "choices": ["KQ","TA","MB"], "reasons": {}}',   # extra key
                'Thinking first.\n{"assessment": "a", "choices": ["KQ","TA","MB"]}',  # prose before JSON
                '```\n{"assessment": "a", "choices": ["KQ","TA","MB"]}\n```\nDone.',  # text after the fence
                '```\n```json\n{"assessment": "a", "choices": ["KQ","TA","MB"]}\n```\n```',  # two fences
                '{"assessment": "a", "assessment": "b", "choices": ["KQ","TA","MB"]}',  # duplicate key
                '{"assessment": "a", "choices": ["KQ","KQ","MB"]}', '{"assessment": "a", "choices": ["KQ","XX","MB"]}'):
        assert validate_choice(bad, roster, 3)[0] is None, bad
    assert validate_choice('{"assessment": "a", "choices": ["KQ","TA","MB"]}', roster, 3, "plain")[0] is None
    assert validate_judgment('{"assessment": "a", "judgment": "A", "p_A": 0.7}')[0]
    assert validate_judgment('{"judgment": "A", "p_A": 0.7}', "plain")[0]
    for bad in ('{"assessment": "a", "judgment": "C", "p_A": 0.7}', '{"assessment": "a", "judgment": "A", "p_A": 1.7}',
                '{"assessment": "a", "judgment": "A", "p_A": NaN}', '{"assessment": "a", "judgment": "A", "p_A": Infinity}',
                '{"assessment": "a", "judgment": "A", "p_A": true}'):
        assert validate_judgment(bad)[0] is None, bad
