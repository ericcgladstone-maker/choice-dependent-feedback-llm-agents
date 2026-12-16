"""Tally-format sensitivity (decision log 10.27)."""
import json

from m2m.adapters.mock import MockProvider
from m2m.config import cell
from m2m.engine import run_block, run_world
from m2m.memory import tally
from m2m.verify import check_tallies, verify_world


def _evs(w):
    return [json.loads(l) for l in (w / "events.jsonl").read_text().splitlines()]


def test_tally_strings():
    r = "11101111.1..0...1."
    assert tally(r) == "(9/11)"
    assert tally(r, 9) == "(rounds 1-8: 7 of 8 | rounds 9-18: 2 of 3)"
    assert tally(r[:8], 9) == "(rounds 1-8: 7 of 8)"
    assert tally("", 9) == "(0 of 0)"


def test_session_config_unchanged():
    # the primary format leaves configurations and hashes of earlier worlds unchanged
    assert "tally_format" not in cell("W4").to_dict()
    assert cell("W4").hash() != cell("W4", tally_format="phase").hash()


def test_phase_world_verifies(tmp_path):
    for c in ("W1", "W4"):
        w = run_world(cell(c, tally_format="phase"), 14, tmp_path, agent="llm", provider=MockProvider(seed=3))
        assert verify_world(w) == []
        users = [e["payload"]["user"] for e in _evs(w) if e["type"] == "view"]
        assert any("| rounds 9-" in u for u in users)


def test_phase_block_uses_fresh_prefix(tmp_path):
    a = run_block([cell("W4"), cell("W5")], 15, tmp_path / "s", provider=MockProvider(seed=2))
    b = run_block([cell("W4", tally_format="phase"), cell("W5", tally_format="phase")], 15, tmp_path / "p",
                  provider=MockProvider(seed=2))
    pa = {e["payload"]["prefix_fingerprint"] for p in a["W4"] for e in _evs(p)[:1]}
    pb = {e["payload"]["prefix_fingerprint"] for p in b["W4"] for e in _evs(p)[:1]}
    assert pa.isdisjoint(pb)


def test_tally_mutant_detected(tmp_path):
    w = run_world(cell("W4", tally_format="phase"), 16, tmp_path, agent="llm", provider=MockProvider(seed=4))
    evs = _evs(w)
    for e in evs:
        if e["type"] == "view" and e["episode_id"] == 12 and "| rounds 9-" in e["payload"]["user"]:
            u = e["payload"]["user"]
            i = u.index("| rounds 9-12: ") + len("| rounds 9-12: ")
            e["payload"]["user"] = u[:i] + str(int(u[i]) + 1) + u[i + 1:]
            break
    assert check_tallies(evs, cell("W4", tally_format="phase"))
    assert check_tallies(_evs(w), cell("W4", tally_format="phase")) == []
    # a session-format world checked as phase fails, and as session passes
    s = run_world(cell("W4"), 16, tmp_path, agent="llm", provider=MockProvider(seed=4))
    assert check_tallies(_evs(s), cell("W4", tally_format="phase"))
    assert check_tallies(_evs(s), cell("W4")) == []
