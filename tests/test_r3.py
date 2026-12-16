"""Tests added for spec r3: counterfactual leakage, run identity, phase-switch design, verifier coverage."""
import copy
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from m2m.adapters.mock import MockProvider
from m2m.config import cell
from m2m.engine import run_world
from m2m.environment import make_tape
from m2m.events import read_events
from m2m.fastsim import simulate
from m2m.verify import verify_world


def events(w):
    return list(read_events(Path(w) / "events.jsonl"))


def choice_side(evs):
    out = []
    for e in evs:
        if e["type"] == "view" and e["payload"]["purpose"] == "choice":
            out.append(("view", e["episode_id"], e["payload"]["agent"], e["payload"]["system"], e["payload"]["user"]))
        elif e["type"] in ("choice", "audit_release", "popularity_release"):
            out.append((e["type"], e["episode_id"], json.dumps(e["payload"], sort_keys=True)))
    return out


@pytest.mark.parametrize("c,agent", [("C4", "llm"), ("C5", "llm"), ("W4", "llm"), ("C4", "reference:thompson"),
                                     ("P4S", "llm"), ("I4", "llm"), ("I5", "llm"), ("I4", "reference:greedy")])
def test_counterfactual_hidden_information_changes_nothing_visible(tmp_path, c, agent):
    """Perturb truths, every task signal, and every audit outcome that no chooser ever received.
    Choice views, choices and releases must be byte-identical (GPT review, 2026-12-03)."""
    cfg = cell(c)
    prov = lambda: MockProvider(seed=4) if agent == "llm" else None
    a = run_world(cfg, 31, tmp_path / "a", agent=agent, provider=prov())
    evs = events(a)
    released = {(e["payload"]["peer"], e["payload"]["episode"]) for e in evs if e["type"] == "audit_release"}
    rel_i = {(e["payload"]["recipient"], e["payload"]["peer"], e["payload"]["episode"]) for e in evs
             if e["type"] == "audit_release"}
    t = make_tape(cfg, 31)
    t2 = copy.deepcopy(t)
    t2.Y = 1 - t2.Y
    t2.X = 1 - t2.X
    for e in range(cfg.T):
        for j in range(cfg.N):
            if (j, e) not in released:
                t2.Q_shared[e, j] = 1 - t2.Q_shared[e, j]
    for e in range(cfg.T):
        for i in range(cfg.N):
            for j in range(cfg.N):
                if (i, j, e) not in rel_i:
                    t2.Q_specific[e, i, j] = 1 - t2.Q_specific[e, i, j]
    b = run_world(cfg, 31, tmp_path / "b", agent=agent, provider=prov(), tape_override=t2)
    assert choice_side(evs) == choice_side(events(b))
    # and the perturbation was not vacuous
    assert (t2.Y != t.Y).all() and (t2.X != t.X).all()
    if cfg.audit_mode == "specific":
        assert (t2.Q_specific != t.Q_specific).mean() > 0.5


def test_resume_refused_after_model_change(tmp_path):
    from m2m.engine import WorldStopped
    with pytest.raises(WorldStopped):
        run_world(cell("C4"), 5, tmp_path, agent="llm", provider=MockProvider(seed=1), world_id="w", stop_after_episode=3)
    other = MockProvider(seed=1, model="mock-2")
    with pytest.raises(RuntimeError, match="fingerprint"):
        run_world(cell("C4"), 5, tmp_path, agent="llm", provider=other, world_id="w")


def test_cached_responses_not_reused_across_configurations(tmp_path):
    p1 = MockProvider(seed=1)
    w1 = run_world(cell("C4"), 5, tmp_path, agent="llm", provider=p1)
    p2 = MockProvider(seed=1, noise=0.3)
    w2 = run_world(cell("C4"), 5, tmp_path, agent="llm", provider=p2)
    assert w1 != w2 and p2.n_calls == p1.n_calls


def test_phase_switch_release_volumes_and_instructions(tmp_path):
    w = run_world(cell("W4"), 6, tmp_path, agent="llm", provider=MockProvider(seed=2))
    assert verify_world(w) == []
    evs = events(w)
    cfg = cell("W4")
    per = {}
    for e in evs:
        if e["type"] == "audit_release" and e["payload"]["peer"] != e["payload"]["recipient"]:
            per[(e["episode_id"], e["payload"]["recipient"])] = per.get((e["episode_id"], e["payload"]["recipient"]), 0) + 1
    for (ep, i), n in per.items():
        assert n == (cfg.N - 1 if ep < cfg.L else cfg.k)
    # r3 amendment A1: one formation text before the notice, one text with the arm's rule after it
    before = {e["payload"]["system"] for e in evs if e["type"] == "view" and e["episode_id"] < cfg.L}
    after = {e["payload"]["system"] for e in evs if e["type"] == "view" and e["episode_id"] >= cfg.L}
    assert len(before) == 1 and len(after) == 1
    b, a = before.pop(), after.pop()
    assert f"In rounds 1 to {cfg.L}, you are told the check results for every analyst" in b
    assert "you consulted" not in b and "Notice" not in b
    assert (f"Notice given before round {cfg.L + 1}: from round {cfg.L + 1} on, you are told the check results for "
            "the analysts you consulted in that round") in a


def test_phase_switch_identical_advantage_phase_across_regimes():
    a = simulate(cell("W4"), range(20), "greedy", with_regret=False, return_choices=True)["Ch"]
    b = simulate(cell("W5"), range(20), "greedy", with_regret=False, return_choices=True)["Ch"]
    c = simulate(cell("W6"), range(20), "greedy", with_regret=False, return_choices=True)["Ch"]
    L = cell("W4").L
    assert (a[:, :L + 1] == b[:, :L + 1]).all() and (a[:, :L + 1] == c[:, :L + 1]).all()
    assert (c == simulate(cell("C6"), range(20), "greedy", with_regret=False, return_choices=True)["Ch"]).all()


def test_engine_matches_fastsim_phase_switch(tmp_path):
    for c in ("W4", "W5", "WA4"):
        w = run_world(cell(c), 9, tmp_path, agent="reference:thompson")
        Ch = np.zeros((cell(c).T, 12, 12), bool)
        for e in events(w):
            if e["type"] == "choice":
                Ch[e["episode_id"], e["payload"]["chooser"], e["payload"]["selected"]] = True
        fs = simulate(cell(c), [9], "thompson", with_regret=False, return_choices=True)["Ch"][0]
        assert (fs == Ch).all()


@pytest.mark.parametrize("mode", ["random", "targeted"])
def test_extra_feedback_verified_independently(tmp_path, mode):
    cfg = cell("C4", extra_m=2, extra_mode=mode)
    w = run_world(cfg, 3, tmp_path, agent="llm", provider=MockProvider(seed=3))
    assert verify_world(w) == []


def test_verifier_catches_duplicate_release_and_wrong_payload(tmp_path):
    w = run_world(cell("C4"), 2, tmp_path, agent="reference:greedy")
    lines = (Path(w) / "events.jsonl").read_text().splitlines()
    dup = next(l for l in lines if '"type":"audit_release"' in l)
    bad = tmp_path / "bad1"; bad.mkdir()
    (bad / "events.jsonl").write_text("\n".join(lines[:-1] + [dup, lines[-1]]) + "\n")
    assert any("duplicate" in p for p in verify_world(bad))
    out = []
    flipped = False
    for l in lines:
        ev = json.loads(l)
        if ev["type"] == "delivery" and not flipped:
            ev["payload"]["payload"] = 1 - ev["payload"]["payload"]; flipped = True
            l = json.dumps(ev)
        out.append(l)
    bad2 = tmp_path / "bad2"; bad2.mkdir()
    (bad2 / "events.jsonl").write_text("\n".join(out) + "\n")
    assert any("deliveries differ" in p for p in verify_world(bad2))


def test_paired_judgments_reference_agent_matches_its_own_rule(tmp_path):
    """A greedy reference agent judges with posterior means from a stationary uniform prior, exactly the
    information-matched rule, so its decisions must agree with the matched Bayes decision on every untied view."""
    from m2m.analysis import world_from_events
    w = run_world(replace(cell("C4"), diag="full"), 4, tmp_path, agent="reference:greedy")
    pj = world_from_events(events(w))["judgments"]["paired"]
    assert pj["n"] == 12 * cell("C4").T
    assert pj["agree_matched"] > 0.97          # the remainder are exact ties broken by a coin
    assert abs(pj["llm"] - pj["matched"]) < 0.02
