"""Required tests, numbered as in spec r2 section 15.1."""
from __future__ import annotations

import json
import threading
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from m2m.adapters.ledger import BudgetExceeded, Price, SpendLedger, worst_case
from m2m.adapters.mock import MockProvider
from m2m.config import BASE, cell
from m2m.engine import WorldStopped, run_world
from m2m.environment import make_tape
from m2m.events import read_events
from m2m.fastsim import simulate
from m2m.metrics import (H_from_overlap, V, bayes_accuracy, expected_H_random,
                         expected_overlap_random, overlap)
from m2m.policies import GRID, ReferencePopulation, make_prior
from m2m.verify import check_views, verify_world

MOCK_PRICE = Price(0.40, 1.60)


def events(w):
    return list(read_events(Path(w) / "events.jsonl"))


def strip(ev):
    d = dict(ev)
    d.pop("ts")
    return d


# 1 ---------------------------------------------------------------------------
def test_01_tapes_match_reliabilities_and_are_reproducible():
    cfg = cell("C4")
    tapes = [make_tape(cfg, s) for s in range(300)]
    for name, sl in [("adv", slice(0, cfg.L)), ("eq", slice(cfg.L, cfg.L + cfg.E)), ("rev", slice(cfg.L + cfg.E, cfg.T))]:
        r = np.concatenate([t.r[sl].ravel() for t in tapes])
        x = np.concatenate([(t.X[sl] == t.Y[sl, None]).ravel() for t in tapes])
        q = np.concatenate([t.Q_shared[sl].ravel() for t in tapes])
        for lev in np.unique(r):
            m = r == lev
            se = np.sqrt(lev * (1 - lev) / m.sum())
            assert abs(x[m].mean() - lev) < 4 * se, (name, lev)
            assert abs(q[m].mean() - lev) < 4 * se, (name, lev)
    assert make_tape(cfg, 5).fingerprint() == make_tape(cfg, 5).fingerprint()
    # paired cells differ only where their definitions say
    a, p = make_tape(cell("C4"), 9), make_tape(cell("C1"), 9)
    assert a.focal == p.focal and a.successor == p.successor
    assert (a.Y == p.Y).all()
    diff = a.X != p.X
    assert not diff[:, [j for j in range(12) if j != a.focal]].any()
    assert not diff[cfg.L:].any()
    s, r_ = make_tape(cell("C4"), 9), make_tape(cell("C5"), 9)
    assert (s.X == r_.X).all() and (s.Q_shared == r_.Q_shared).all()


# 2 ---------------------------------------------------------------------------
def test_02_uniform_random_reference_values_and_overlap_identity():
    cfg = cell("C1")
    out = simulate(cfg, range(400), "random", with_regret=False, return_choices=True)
    Ch = out["Ch"]
    N, k = cfg.N, cfg.k
    C = Ch.sum(2) / (N * k)
    assert abs(C.mean() - 1 / N) < 1e-12
    H = (C ** 2).sum(-1)
    assert abs(H.mean() - expected_H_random(N, k)) < 0.0015
    assert abs(expected_H_random(12, 3) - 0.103535) < 1e-6
    assert abs(expected_overlap_random(12, 3) - 0.7438) < 1e-4
    O = overlap(Ch)
    assert np.allclose(H, H_from_overlap(N, k, O), atol=1e-12)
    assert abs(O.mean() - expected_overlap_random(N, k)) < 0.01


# 3, 4 --------------------------------------------------------------------------
@pytest.mark.parametrize("c", ["C4", "C5", "C6", "I4", "P4S"])
def test_03_04_choices_and_release_volumes(tmp_path, c):
    w = run_world(cell(c), 11, tmp_path, agent="llm", provider=MockProvider(seed=2))
    evs = events(w)
    assert verify_world(w) == []
    rel = defaultdict(set)
    for ev in evs:
        if ev["type"] == "audit_release":
            p = ev["payload"]
            rel[(p["episode"], p["recipient"])].add(p["peer"])
    cfg = cell(c)
    for (e, i), s in rel.items():
        assert i in s
        n_peer = len(s - {i})
        assert n_peer == (cfg.N - 1 if cfg.regime == "F" else cfg.k)


def test_04_R_masks_independent_of_choices():
    a = make_tape(cell("C5"), 3)
    b = make_tape(cell("C2"), 3)
    assert (a.mask_R == b.mask_R).all()     # drawn before any choice, identical across cells


# 5 ---------------------------------------------------------------------------
def test_05_leakage(tmp_path):
    w = run_world(cell("A4"), 4, tmp_path, agent="llm", provider=MockProvider(seed=3))
    evs = events(w)
    tape = make_tape(cell("A4"), 4)
    assert check_views(evs, tape) == []
    truths = {str(int(y)) for y in tape.Y}
    for ev in evs:
        if ev["type"] == "view":
            u = ev["payload"]["user"]
            assert "correct" not in u and "score" not in u
            if ev["payload"]["purpose"] == "choice":
                assert "reading" not in u.lower()
    # a mutated view fails
    bad = [dict(e) for e in evs]
    for e in bad:
        if e["type"] == "view":
            e["payload"] = dict(e["payload"], user=e["payload"]["user"] + " a03")
            break
    assert check_views(bad, tape)


# 6 ---------------------------------------------------------------------------
def test_06_delivery_direction_invariant(tmp_path):
    w = run_world(cell("C4"), 2, tmp_path, agent="reference:greedy")
    evs = events(w)
    p = Path(w) / "events.jsonl"
    lines = p.read_text().splitlines()
    for n, line in enumerate(lines):
        ev = json.loads(line)
        if ev["type"] == "delivery":
            ev["payload"]["sender"], ev["payload"]["receiver"] = ev["payload"]["receiver"], ev["payload"]["sender"]
            lines[n] = json.dumps(ev)
            break
    bad = Path(tmp_path) / "bad"
    bad.mkdir()
    (bad / "events.jsonl").write_text("\n".join(lines) + "\n")
    probs = verify_world(bad)
    assert any("delivery" in s for s in probs)


# 7 ---------------------------------------------------------------------------
def test_07_policies_update_only_on_released_audits():
    cfg = cell("C4")
    pop = ReferencePopulation("greedy", cfg, 1)
    rel = np.zeros((1, 12, 12), dtype=bool)
    Q = np.ones((1, 12, 12), dtype=int)
    before = pop.post.copy()
    pop.observe(rel, Q)
    assert np.allclose(pop.post, before)


def test_07_grid_posterior_by_hand():
    cfg = cell("C4")
    pop = ReferencePopulation("greedy", cfg, 1)
    rel = np.zeros((1, 12, 12), dtype=bool)
    rel[0, 0, 1] = True
    for q in (1, 1, 0):
        pop.observe(rel, np.full((1, 12, 12), q))
    hand = GRID ** 2 * (1 - GRID)
    hand /= hand.sum()
    assert np.allclose(pop.post[0, 0, 1], hand)
    assert GRID.min() == pytest.approx(0.5025) and GRID.max() == pytest.approx(0.9975) and GRID.size == 100


def test_07_change_aware_matches_forward_algorithm():
    cfg = cell("C4")
    h = 0.1
    pop = ReferencePopulation("change_aware", cfg, 1, hazard=h)
    prior = make_prior()
    Tm = (1 - h) * np.eye(GRID.size) + h * np.outer(np.ones(GRID.size), prior)
    alpha = prior.copy()
    rel = np.zeros((1, 12, 12), dtype=bool)
    rel[0, 2, 5] = True
    seq = [1, 1, 0, 1, 0, 0, 0, 1]
    for e, q in enumerate(seq):
        pop.begin_episode(e)
        if e > 0:
            alpha = alpha @ Tm
        pop.observe(rel, np.full((1, 12, 12), q))
        alpha = alpha * (GRID if q else 1 - GRID)
        alpha /= alpha.sum()
    assert np.allclose(pop.post[0, 2, 5], alpha)


def test_07_announcement_aware_equalizes_own_included():
    cfg = cell("A4")
    pop = ReferencePopulation("announcement_aware", cfg, 1, hazard=1 / 20)
    rel = np.ones((1, 12, 12), dtype=bool)
    g = np.random.default_rng(0)
    for e in range(cfg.L):
        pop.begin_episode(e)
        pop.observe(rel, (g.random((1, 12, 12)) < 0.7).astype(int))
    pop.begin_episode(cfg.L)
    m = pop.mean()[0]
    assert np.allclose(m, m[0, 0])


def test_07_altered_history_changes_choice():
    cfg = cell("C4")
    pop = ReferencePopulation("greedy", cfg, 1)
    rel = np.zeros((1, 12, 12), dtype=bool)
    rel[0, 0, 7] = True
    pop.observe(rel, np.ones((1, 12, 12), dtype=int))
    ch = pop.choose(0, np.zeros((1, 12, 12)), np.zeros((1, 12, 12)), None)
    assert ch[0, 0, 7]
    pop2 = ReferencePopulation("greedy", cfg, 1)
    pop2.observe(rel, np.zeros((1, 12, 12), dtype=int))
    ch2 = pop2.choose(0, np.zeros((1, 12, 12)), np.zeros((1, 12, 12)), None)
    assert not ch2[0, 0, 7]


# 8 ---------------------------------------------------------------------------
def test_08_V_matches_enumeration_and_monte_carlo():
    r = [0.7, 0.9, 0.6, 0.85]
    g = np.random.default_rng(1)
    n = 200000
    Y = g.random(n) < 0.5
    X = np.where(g.random((n, 4)) < r, Y[:, None], ~Y[:, None])
    w = np.log(np.array(r) / (1 - np.array(r)))
    s = (np.where(X, 1, -1) * w).sum(1)
    acc = np.where(s > 0, Y, np.where(s < 0, ~Y, 0.5)).mean()
    assert abs(acc - bayes_accuracy(tuple(sorted(r)))) < 0.005
    assert bayes_accuracy((0.7,)) == pytest.approx(0.7)
    assert V(0.7, [0.7, 0.7]) == pytest.approx(0.784)
    # replacing a channel with a more reliable one weakly raises V (Blackwell)
    assert V(0.7, [0.85, 0.7, 0.7]) >= V(0.7, [0.7, 0.7, 0.7])


# 9 ---------------------------------------------------------------------------
def test_09_prompts_regenerate_byte_for_byte(tmp_path):
    for c in ["C6", "P4S", "A1"]:
        w = run_world(cell(c), 5, tmp_path, agent="llm", provider=MockProvider(seed=4))
        assert check_views(events(w), make_tape(cell(c), 5)) == []


# 10 --------------------------------------------------------------------------
def test_10_resume_without_duplicates(tmp_path):
    cfg = cell("C4")
    ref = run_world(cfg, 8, tmp_path / "ref", agent="llm", provider=MockProvider(seed=5, price=MOCK_PRICE), world_id="w")
    led = SpendLedger(tmp_path / "spend.jsonl", ceiling=10.0)
    p1 = MockProvider(seed=5, price=MOCK_PRICE)
    with pytest.raises(WorldStopped):
        run_world(cfg, 8, tmp_path / "res", agent="llm", provider=p1, ledger=led, stop_after_episode=9, world_id="w")
    spent1 = led.committed
    led2 = SpendLedger(tmp_path / "spend.jsonl", ceiling=10.0)
    assert led2.committed == pytest.approx(spent1)
    p2 = MockProvider(seed=5, price=MOCK_PRICE)
    w = run_world(cfg, 8, tmp_path / "res", agent="llm", provider=p2, ledger=led2, world_id="w")
    assert p1.n_calls + p2.n_calls == sum(1 for e in events(ref) if e["type"] == "provider_call")
    a = [strip(e) for e in events(ref) if e["type"] not in ("world_manifest",)]
    b = [strip(e) for e in events(w) if e["type"] not in ("world_manifest",)]
    for x in a + b:   # reuse flag and wall-clock latency differ by design
        if x["type"] == "provider_call":
            x["payload"] = {k: v for k, v in x["payload"].items() if k not in ("reused", "request_id", "latency")}
        if x["type"] in ("checkpoint", "world_complete"):
            x["payload"] = {k: v for k, v in x["payload"].items() if k != "rolling_hash_before"}
    assert a == b
    assert verify_world(w) == []
    assert len(list(Path(w).glob("events.partial.*.jsonl"))) == 1
    ids = [e["event_id"] for e in events(w)]
    assert len(ids) == len(set(ids))


# 11 --------------------------------------------------------------------------
def test_11_shared_and_specific_marginals():
    sh, sp = [], []
    c = cell("I4")
    for s in range(200):
        t = make_tape(c, s)
        sh.append(t.Q_shared[: c.L, t.focal].mean())
        sp.append(t.Q_specific[: c.L, :, t.focal].mean())
    target = c.r0 + c.d_adv
    assert abs(np.mean(sh) - target) < 0.02 and abs(np.mean(sp) - target) < 0.01


# 12-16 -----------------------------------------------------------------------
def _choice_side(evs):
    keep = []
    for e in evs:
        if e["type"] == "view" and e["payload"]["purpose"] == "choice":
            keep.append(("view", e["episode_id"], e["payload"]["agent"], e["payload"]["user"], e["payload"]["system"]))
        elif e["type"] in ("choice", "audit_release", "popularity_release", "delivery"):
            keep.append((e["type"], e["episode_id"], json.dumps(e["payload"], sort_keys=True)))
    return keep


@pytest.mark.parametrize("c", ["C4", "C5", "A4", "P4S", "I4"])
def test_12_choice_only_equivalence(tmp_path, c):
    full = run_world(replace(cell(c), diag="full"), 13, tmp_path / "f", agent="llm", provider=MockProvider(seed=6))
    samp = run_world(cell(c), 13, tmp_path / "s", agent="llm", provider=MockProvider(seed=6))
    none = run_world(replace(cell(c), diag="none"), 13, tmp_path / "n", agent="llm", provider=MockProvider(seed=6))
    a, b, n = _choice_side(events(full)), _choice_side(events(samp)), _choice_side(events(none))
    assert a == b == n


def test_13_stream_independence():
    for c in ["C4", "A4"]:
        t_full = make_tape(replace(cell(c), diag="full"), 21)
        t_samp = make_tape(cell(c), 21)
        t_none = make_tape(replace(cell(c), diag="none"), 21)
        for name in ("Y", "X", "Q_shared", "Q_specific", "mask_R", "extra_keys", "roster_keys", "policy_u", "policy_ts"):
            assert (getattr(t_full, name) == getattr(t_samp, name)).all()
            assert (getattr(t_none, name) == getattr(t_samp, name)).all()
        assert t_full.codes == t_samp.codes


def test_14_diagnostic_inputs_reconstructed_from_prior_events(tmp_path):
    w = run_world(replace(cell("C4"), diag="full"), 3, tmp_path, agent="llm", provider=MockProvider(seed=7))
    assert check_views(events(w), make_tape(replace(cell("C4"), diag="full"), 3)) == []


def test_15_provider_receives_no_state(tmp_path):
    p = MockProvider(seed=8)
    run_world(cell("C4"), 3, tmp_path, agent="llm", provider=p)
    # every call carried only (system, user); identical prompts give identical replies regardless of order
    q = MockProvider(seed=8)
    a = p.call(*p.sent[100], 1024, {"purpose": "choice"})
    b = q.call(*p.sent[100], 1024, {"purpose": "choice"})
    assert a.text == b.text


def test_16_estimands_identical_under_full_and_sampled(tmp_path):
    from m2m.analysis import world_from_events
    full = world_from_events(events(run_world(replace(cell("C4"), diag="full"), 17, tmp_path / "f", agent="llm",
                                              provider=MockProvider(seed=9))))
    samp = world_from_events(events(run_world(cell("C4"), 17, tmp_path / "s", agent="llm",
                                              provider=MockProvider(seed=9))))
    for k_ in ("G", "U", "U_rel", "H_W", "displaced", "regret_V"):
        assert full["metrics"][k_] == pytest.approx(samp["metrics"][k_])
    assert samp["judgments"]["n_elicited"] == 24 and full["judgments"]["n_elicited"] == 12 * cell("C4").T


# 17 --------------------------------------------------------------------------
def test_17_spending_ledger_never_exceeds_ceiling(tmp_path):
    led = SpendLedger(tmp_path / "s.jsonl", ceiling=1.0)
    amt = 0.03
    ok, refused = [], []

    def worker():
        for _ in range(20):
            try:
                rid = led.reserve(amt)
            except BudgetExceeded:
                refused.append(1)
                return
            assert led.committed + led.reserved <= 1.0 + 1e-9
            led.commit(rid, amt * 0.8)
            ok.append(1)

    th = [threading.Thread(target=worker) for _ in range(16)]
    [t.start() for t in th]
    [t.join() for t in th]
    assert led.committed <= 1.0 and refused
    # an interrupted process leaves an open reservation, counted as spent on reopening
    led3 = SpendLedger(tmp_path / "t.jsonl", ceiling=1.0)
    rid = led3.commit(led3.reserve(0.2), 0.1)
    led3.reserve(0.05)
    led4 = SpendLedger(tmp_path / "t.jsonl", ceiling=1.0)
    assert led4.committed == pytest.approx(0.15) and led4.reserved == 0
    assert worst_case(Price(1, 5), 1000, 100) == pytest.approx(2 * (1000 + 500) / 1e6)


# 18 --------------------------------------------------------------------------
def test_18_full_feedback_common_record(tmp_path):
    w = run_world(cell("C6"), 6, tmp_path, agent="llm", provider=MockProvider(seed=10))
    evs = events(w)
    by = defaultdict(dict)
    for e in evs:
        if e["type"] == "audit_release":
            p = e["payload"]
            by[p["recipient"]][(p["peer"], p["episode"])] = p["outcome"]
    full = {}
    for i, d in by.items():
        for key, v in d.items():
            full.setdefault(key, v)
            assert full[key] == v
    for i, d in by.items():
        assert len(d) == 12 * cell("C6").T


def test_07_exact_dp_dominates_greedy():
    from m2m.policies.exact_dp import greedy_value, solve
    for T in (1, 5, 10):
        V, _ = solve(T)
        opt = V(((0, 0),) * 3, T)
        gv = greedy_value(T)
        assert opt >= gv - 1e-12
        if T == 1:
            assert opt == pytest.approx(gv)


def test_07_pooled_announcement_heuristic_runs_and_equalizes():
    cfg = cell("A4")
    out = simulate(cfg, range(5), "announcement_pooled", with_regret=False)
    pop = ReferencePopulation("announcement_pooled", cfg, 2)
    rel = np.ones((2, 12, 12), dtype=bool)
    for e in range(cfg.L):
        pop.begin_episode(e)
        pop.observe(rel, np.ones((2, 12, 12), dtype=int))
    pop.begin_episode(cfg.L)
    m = pop.mean()
    assert np.allclose(m[0], m[0, 0, 0]) and m[0, 0, 0] > 0.8


@pytest.mark.parametrize("c", ["W2", "W4n", "WA4", "WI1", "WP4F"])
def test_10_15_cell_label_carries_its_design(tmp_path, c):
    """Decision log 10.18: a world's cell label must carry the cell's design, checked from a table written from the
    contract, because contrasts select worlds by label."""
    from m2m.verify import check_cell_design, verify_world
    w = run_world(cell(c), 5, tmp_path, agent="reference:greedy")
    assert verify_world(w) == []
    man = json.loads(open(w / "events.jsonl").readline())["payload"]
    for field, wrong in (("announce", c != "WA4"), ("popularity", c != "WP4F"), ("reversal", c == "W4n"),
                         ("audit_mode", "shared" if c == "WI1" else "specific"), ("regime_adv", None)):
        assert check_cell_design(man, replace(cell(c), **{field: wrong}))
