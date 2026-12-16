"""Tests for the r3 amendments (decision log section 8).

A1 regime disclosed by a notice before round L + 1, identical formation across arms
A2 shared-prefix branching with provenance; seed-paired contrasts
A3 reliability probe with estimate, 80% interval and phase-specific check count
A4 pre-switch peer classification; change-aware matched judgment benchmark
"""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from m2m.adapters.base import validate_probe
from m2m.adapters.mock import MockProvider
from m2m.analysis import PSI_SR, paired_contrast, world_from_events
from m2m.config import cell
from m2m.engine import PrefixMiss, load_prefix, prefix_fingerprint, run_block, run_world
from m2m.events import read_events
from m2m.fastsim import simulate
from m2m.verify import check_notice, check_unique_world_ids, verify_world


def events(w):
    return list(read_events(Path(w) / "events.jsonl"))


def views(evs, before=None):
    return [(e["episode_id"], e["payload"]["agent"], e["payload"]["purpose"], e["payload"]["system"], e["payload"]["user"])
            for e in evs if e["type"] == "view" and (before is None or e["episode_id"] < before)]


def choice_side(evs):
    return [(e["episode_id"], json.dumps(e["payload"], sort_keys=True)) for e in evs
            if e["type"] in ("choice", "audit_release", "regime_notice")]


# --- A1 ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("arms", [("W1", "W2", "W3"), ("W4", "W5", "W6")])
def test_formation_views_byte_identical_across_arms(tmp_path, arms):
    """Every view before the notice, including the reliability probe after round L, is the same in S, R and F."""
    L = cell(arms[0]).L
    got = [views(events(run_world(cell(c), 12, tmp_path, agent="llm", provider=MockProvider(seed=5))), before=L)
           for c in arms]
    assert len(got[0]) > 12 * L and got[0] == got[1] == got[2]
    assert any(p == "probe:reliability" for _, _, p, _, _ in got[0])


def test_notice_matched_across_arms_and_verified(tmp_path):
    texts = {}
    for c in ("W4", "W5", "W6"):
        w = run_world(cell(c), 13, tmp_path, agent="llm", provider=MockProvider(seed=5))
        assert verify_world(w) == []
        evs = events(w)
        n = [e for e in evs if e["type"] == "regime_notice"]
        assert len(n) == 1 and n[0]["episode_id"] == cell(c).L
        texts[c] = n[0]["payload"]["content"]
        after = {e["payload"]["system"] for e in evs if e["type"] == "view" and e["episode_id"] >= cell(c).L}
        assert len(after) == 1 and texts[c] in after.pop()
    stem = lambda t: t.split("you are told")[0]
    assert stem(texts["W4"]) == stem(texts["W5"]) == stem(texts["W6"])
    assert len({texts[c] for c in texts}) == 3


def test_inception_design_has_no_notice(tmp_path):
    w = run_world(cell("C4"), 3, tmp_path, agent="llm", provider=MockProvider(seed=1))
    evs = events(w)
    assert verify_world(w) == [] and not any(e["type"] == "regime_notice" for e in evs)
    sysm = {e["payload"]["system"] for e in evs if e["type"] == "view"}
    assert len(sysm) == 1 and "you consulted in that round" in sysm.pop()


def test_verifier_rejects_leak_before_notice(tmp_path):
    w = run_world(cell("W5"), 4, tmp_path, agent="reference:greedy")
    evs = events(w)
    for e in evs:
        if e["type"] == "view" and e["episode_id"] == 0:
            e["payload"]["system"] += " Check results are drawn at random."
            break
    assert any("arm-specific text before the notice" in p for p in check_notice(evs, cell("W5")))
    moved = [dict(e, episode_id=e["episode_id"] + 1) if e["type"] == "regime_notice" else e for e in events(w)]
    assert any("wrong round" in p for p in check_notice(moved, cell("W5")))


# --- A2 ---------------------------------------------------------------------------------------------------
def test_branching_reproduces_unbranched_worlds_and_saves_calls(tmp_path):
    """The mock is deterministic in the prompt, so a branched arm must equal the unbranched world event for event
    on the choice side, while formation calls are made once for the block."""
    arms = [cell(c) for c in ("W4", "W5", "W6")]
    pb = MockProvider(seed=7)
    out = run_block(arms, 21, tmp_path / "b", provider=pb)
    pu = MockProvider(seed=7)
    for c in arms:
        wb = out[c.cell][0]
        assert verify_world(wb) == []
        wu = run_world(c, 21, tmp_path / "u", agent="llm", provider=pu)
        assert choice_side(events(wb)) == choice_side(events(wu))
        man = events(wb)[0]["payload"]
        assert man["branch"]["prefix_calls_used"] > 0 and man["seed_block"] == events(out["W5"][0])[0]["payload"]["seed_block"]
        a = world_from_events(events(wb))
        assert a["n_calls_own"] < a["n_calls"]
    prefix_calls = events(out["W4"][0])[0]["payload"]["branch"]["prefix_calls_used"]
    assert pb.n_calls == pu.n_calls - 2 * prefix_calls


def test_duplicate_branches_are_distinct_runs(tmp_path):
    out = run_block([cell("W4"), cell("W5")], 22, tmp_path, provider=MockProvider(seed=7), replicates={"W4": 2})
    assert len(out["W4"]) == 2 and out["W4"][0] != out["W4"][1] and len(out["W5"]) == 1
    m = [events(w)[0]["payload"] for w in out["W4"]]
    assert m[0]["replicate"] == 0 and m[1]["replicate"] == 1 and m[0]["run_fingerprint"] != m[1]["run_fingerprint"]


def test_branch_stops_when_formation_prompts_diverge(tmp_path, monkeypatch):
    """If anything arm-specific reaches a formation prompt, the branch misses the prefix and stops instead of
    paying for a new call."""
    import m2m.memory as mem
    orig = mem.Memory._common

    def leaky(self, i, e, purpose):
        v = orig(self, i, e, purpose)
        v["N"] = f"{v['N']} ({self.cfg.regime})"
        return v
    monkeypatch.setattr(mem.Memory, "_common", leaky)
    with pytest.raises(PrefixMiss):
        run_block([cell("W4"), cell("W5")], 23, tmp_path, provider=MockProvider(seed=7))


def test_prefix_from_another_block_refused(tmp_path):
    out = run_block([cell("W4")], 24, tmp_path, provider=MockProvider(seed=7))
    pdir = next(p for p in Path(tmp_path).iterdir() if p.name.startswith("prefix-"))
    other = prefix_fingerprint(cell("W4"), 25, "llm", MockProvider(seed=7), True)
    with pytest.raises(RuntimeError, match="prefix fingerprint"):
        load_prefix(pdir, other, cell("W4").L)
    assert prefix_fingerprint(cell("W4"), 24, "llm", MockProvider(seed=7), True) == \
        prefix_fingerprint(cell("W6"), 24, "llm", MockProvider(seed=7), True) != \
        prefix_fingerprint(cell("W1"), 24, "llm", MockProvider(seed=7), True)
    assert prefix_fingerprint(cell("C4"), 24, "llm", MockProvider(seed=7), True) is None


def _synthetic(n_seeds, rng, psi, seed_sd=0.3, prefix_sd=0.2, noise_sd=0.05, dup=False):
    """Synthetic G with a large seed effect, a prefix effect shared by the branched arms of each history,
    and independent branch noise. True psi_SR is psi."""
    mu = {"W1": 0.0, "W2": 0.0, "W4": 0.10 + psi, "W5": 0.10}
    rows = []
    for s in range(n_seeds):
        a = rng.normal(0, seed_sd)
        pre = {"P": rng.normal(0, prefix_sd), "A": rng.normal(0, prefix_sd)}
        for c, m in mu.items():
            h = "A" if c in ("W4", "W5") else "P"
            for r_ in range(2 if dup and c == "W4" else 1):
                rows.append({"seed": s, "cell": c, "G": m + a + pre[h] + rng.normal(0, noise_sd)})
    return rows


def test_paired_contrast_recovers_psi_with_nominal_coverage():
    rng = np.random.default_rng(0)
    hits, ests = 0, []
    for _ in range(400):
        r = paired_contrast(_synthetic(30, rng, psi=-0.015))
        lo, hi = r["ci95"]
        hits += lo <= -0.015 <= hi
        ests.append(r["estimate"])
    assert 0.92 <= hits / 400 <= 0.98
    assert abs(np.mean(ests) + 0.015) < 0.002


def test_paired_contrast_sign_units_and_dependence():
    rng = np.random.default_rng(1)
    rows = _synthetic(200, rng, psi=0.05, dup=True)
    r = paired_contrast(rows)
    assert r["n"] == 200 and r["estimate"] > 0.03                      # sign, and duplicates do not add units
    assert paired_contrast(rows, {k: -v for k, v in PSI_SR.items()})["estimate"] == pytest.approx(-r["estimate"])
    # an incomplete seed is dropped, not imputed
    r2 = paired_contrast([x for x in rows if not (x["seed"] == 0 and x["cell"] == "W2")])
    assert r2["n"] == 199 and r2["seeds_dropped"] == 1
    # seed-level effects cancel within a seed: the paired SE is far below a naive independent-worlds SE
    by = {c: np.array([x["G"] for x in rows if x["cell"] == c]) for c in PSI_SR}
    naive = np.sqrt(sum(by[c].var(ddof=1) / len(by[c]) for c in PSI_SR))
    assert r["se"] < naive / 3


# --- A3 ---------------------------------------------------------------------------------------------------
def test_reliability_probe_validation():
    codes = ["KL", "MN"]
    e = lambda c, **f: {"code": c, **({"p": 0.7, "low": 0.6, "high": 0.8, "checks": 3} | f)}
    base = [e("KL"), e("MN", p=0.9, low=0.5, high=0.85, checks=0), e("You", checks=12)]
    wrap = lambda est, **x: json.dumps({"assessment": "a", "estimates": est} | x)
    parsed, err, flags = validate_probe(wrap(base), "reliability", codes)
    assert err is None and flags == ["estimate_outside_interval:MN"] and parsed["KL"]["checks"] == 3
    assert set(parsed) == {"KL", "MN", "You"}
    assert validate_probe(json.dumps({"estimates": base}), "reliability", codes, "plain")[0]
    for bad in ([e("KL", low=0.8, high=0.6)] + base[1:], [e("KL", checks=2.5)] + base[1:],
                [{"code": "KL", "p": 0.7, "low": 0.6, "high": 0.8}] + base[1:], base[1:],     # field or entry missing
                base + [e("KL")], base + [e("ZZ")], [e("KL", p=float("nan"))] + base[1:]):   # repeated, unknown, NaN
        assert validate_probe(wrap(bad), "reliability", codes)[0] is None, bad
    assert validate_probe(json.dumps({"estimates": base}), "reliability", codes)[0] is None   # assessment missing


def test_reliability_probe_counts_and_intervals(tmp_path):
    """Reference agent: interval contains its mean, counts are the released checks in the current phase.
    LLM path: the mock reads the counts from the prompt and they match the ledger."""
    cfg = replace(cell("W4"), diag="full")
    L, E = cfg.L, cfg.E
    for agent, prov in (("reference:thompson", None), ("llm", MockProvider(seed=3))):
        w = run_world(cfg, 8, tmp_path, agent=agent, provider=prov)
        assert verify_world(w) == []
        evs = events(w)
        rel = {}
        for e in evs:
            if e["type"] == "audit_release":
                rel.setdefault((e["payload"]["recipient"], e["payload"]["peer"]), []).append(e["episode_id"])
        codes = events(w)[2]["payload"]["codes"]
        probes = [e for e in evs if e["type"] == "probe" and e["payload"]["kind"] == "reliability"]
        assert probes
        for pr in probes:
            i, ep = pr["payload"]["agent"], pr["episode_id"]
            start = 0 if ep < L else L
            inv = {c: int(j[1:]) for j, c in codes[f"a{i:02d}"].items()}
            inv["You"] = i
            for c, d in pr["payload"]["response"].items():
                j = inv[c]
                n = sum(1 for t in rel.get((i, j), []) if start <= t <= ep)
                assert d["checks"] == n
                assert d["low"] <= d["p"] <= d["high"]
                if ep == L - 1:
                    assert d["checks"] == L                              # full feedback in formation


# --- A4 ---------------------------------------------------------------------------------------------------
def test_preswitch_classes_identical_across_arms_and_eq_counts_exclude_formation():
    r = {c: simulate(cell(c), range(60), "thompson", with_regret=False, mechanism=True) for c in ("W4", "W5", "W6")}
    for k in ("pre_under_share", "pre_under_errL", "pre_over_share"):
        assert np.allclose(r["W4"][k], r["W5"][k], equal_nan=True) and np.allclose(r["W4"][k], r["W6"][k], equal_nan=True)
    assert np.all(r["W6"]["eq_count_min"] == cell("W6").E)              # F after the switch: E checks of every peer
    assert np.nanmax(r["W4"]["pre_under_eq_audits"]) <= cell("W4").E


def test_conditional_means_are_nan_for_empty_classes():
    r = simulate(cell("W1"), range(200), "greedy", with_regret=False, mechanism=True)
    x = r["corrective_audits_fav"]
    assert np.isnan(x).any() and np.nanmin(x) >= 0                       # placebo worlds often have no favorable pair


def test_change_aware_matched_benchmark_matches_change_aware_agent(tmp_path):
    w = run_world(replace(cell("W4"), diag="full"), 4, tmp_path, agent="reference:change_aware")
    pj = world_from_events(events(w))["judgments"]["paired"]
    assert pj["agree_matched_ca"] > 0.97
    assert pj["agree_matched_ca"] > pj["agree_matched"]


# --- gaps found by the mutation suite -------------------------------------------------------------------
def test_responses_not_reused_after_lost_log_and_model_change(tmp_path):
    """A world rerun under the same ID with another model must not reuse the calls file left behind."""
    from m2m.engine import WorldStopped
    with pytest.raises(WorldStopped):
        run_world(cell("C4"), 5, tmp_path, agent="llm", provider=MockProvider(seed=1), world_id="w", stop_after_episode=3)
    (tmp_path / "w" / "events.jsonl").unlink()
    other = MockProvider(seed=1, model="mock-2")
    run_world(cell("C4"), 5, tmp_path, agent="llm", provider=other, world_id="w")
    same = MockProvider(seed=1)
    full = run_world(cell("C4"), 5, tmp_path / "x", agent="llm", provider=same)
    assert other.n_calls == same.n_calls


def test_verifier_checks_judgment_readings_independently(tmp_path):
    w = run_world(replace(cell("C4"), diag="full"), 6, tmp_path, agent="reference:greedy")
    assert verify_world(w) == []
    lines = (Path(w) / "events.jsonl").read_text().splitlines()
    out, done = [], False
    for l in lines:
        ev = json.loads(l)
        if not done and ev["type"] == "view" and ev["payload"]["purpose"] == "judgment":
            u = ev["payload"]["user"]
            ev["payload"]["user"] = u.replace(": A,", ": B,", 1) if ": A," in u else u.replace(": B,", ": A,", 1)
            done = ev["payload"]["user"] != u
            l = json.dumps(ev)
        out.append(l)
    assert done
    bad = tmp_path / "bad"; bad.mkdir()
    (bad / "events.jsonl").write_text("\n".join(out) + "\n")
    assert any("readings differ from deliveries" in p for p in verify_world(bad))


# --- capability gate harness -------------------------------------------------------------------------------
def test_gate_harness_on_mock():
    """Amendment B4. Items come from admissible phase-switch histories. Schema items are harvested production prompts
    scored by the production validators. Reading answers are recomputed here from the prompt text, independently of
    the gate's own computation. An oracle that answers every item correctly passes, the same oracle wrapping its
    replies in a code fence passes on compliance but not on raw compliance, and the mock fails reading."""
    import random, re
    from m2m.adapters.base import ProviderResponse
    from m2m.gate import build_items, harvest, run_gate
    H = harvest("assessment", seeds=(901,))
    items = build_items("assessment", n_schema=20, n_reading=60, n_notice=12, n_agg=4, H=H)
    harvested = {h["user"] for h in H}
    assert all(i["msg"]["user"] in harvested for i in items if i["kind"].startswith("schema_"))
    assert {i["post"] for i in items if i["kind"] == "schema_probe"} == {True, False}
    assert {i.get("task") for i in items} >= {"count_ones", "most_ones", "most_recent", "count_from", "unchecked_vs_wrong"}
    for it in items:
        u = it["msg"]["user"]
        rows = dict(re.findall(r"^([A-Z]{2}|You) ([10.]*) \(", u, re.M))
        if it.get("task") == "count_ones":
            c = re.search(r"How many 1s are in ([A-Z]{2})'s row", u).group(1)
            assert it["answer"] == rows[c].count("1")
        if it.get("task") == "unchecked_vs_wrong":
            c, rd = re.search(r"For ([A-Z]{2}) in round (\d+)", u).groups()
            assert it["answer"] == {".": "not checked", "0": "wrong"}[rows[c][int(rd) - 1]]
        if it.get("task") == "count_from":
            c, rd = re.search(r"does ([A-Z]{2})'s row show from round (\d+) on", u).groups()
            assert it["answer"] == sum(ch != "." for ch in rows[c][int(rd) - 1:])
        if it["kind"] == "reading":   # every record shown is one a world produced, rows unchanged
            assert any(all(f"{c} {r} (" in h["user"] for c, r in rows.items()) for h in H)
    assert {i["answer"] for i in items if i["kind"] == "notice"} == {"all", "only consulted", "random subset"}

    mock = MockProvider(seed=1)
    out = run_gate(mock, items=items)
    assert all(out[k]["compliance"] == 1.0 for k in ("schema_choice", "schema_judgment", "schema_probe"))
    assert out["diagnostic_probe_checks_correct"] == 1.0
    assert out["reading"]["success"] == 0.0 and not out["passes"]

    def oracle(fence):
        def call(it):
            if it["kind"].startswith("schema_"):
                text = mock.call(it["msg"]["system"], it["msg"]["user"], 4096, {"purpose": it["purpose"]}).text
            else:
                text = json.dumps({"assessment": "", "answer": it["answer"]})
            text = f"```json\n{text}\n```" if fence else text
            return ProviderResponse(text=text, stop_reason="end_turn", usage={"input": 1, "output": 1}, model="o",
                                    request_id="o", latency=0.0)
        return call
    good = run_gate(mock, items=items, call=oracle(False))
    assert good["passes"] and good["reading"]["raw_compliance"] == 1.0
    fenced = run_gate(mock, items=items, call=oracle(True))
    assert fenced["passes"] and fenced["reading"]["raw_compliance"] == 0.0 and fenced["flags"]["fence_stripped"] == len(items)


# --- B1 to B3: reply format ----------------------------------------------------------------------------------
def _schema_objects(sc):
    if isinstance(sc, dict):
        if sc.get("type") == "object":
            yield sc
        for v in sc.values():
            yield from _schema_objects(v)


def test_reply_schemas_fix_syntax_not_content():
    from m2m.schemas import reply_schema
    for fmt in ("assessment", "plain"):
        for purpose in ("choice", "judgment", "probe:reliability", "probe:change", "gate:int", "gate:str"):
            sc = reply_schema(purpose, fmt)
            for o in _schema_objects(sc):
                assert o["additionalProperties"] is False and o["required"] == list(o["properties"])
            assert (list(sc["properties"])[0] == "assessment") == (fmt == "assessment")
            assert ("assessment" in sc["properties"]) == (fmt == "assessment")
        # analyst codes are free strings: eligibility is the validator's check, never the schema's
        assert "enum" not in json.dumps(reply_schema("choice", fmt)) and "enum" not in json.dumps(
            reply_schema("probe:reliability", fmt))
        assert "minimum" not in json.dumps(reply_schema("probe:reliability", fmt))


def test_assessments_never_reach_any_prompt(tmp_path):
    cfg = replace(cell("W4"), diag="full")
    p = MockProvider(seed=11)
    wdir = run_world(cfg, 11, tmp_path, agent="llm", provider=p)
    assert verify_world(wdir) == []
    evs = read_events(wdir / "events.jsonl")
    tags = [e["payload"]["assessment"] for e in evs if e["type"] == "validation" and e["payload"]["parsed"]]
    assert len(tags) > 400 and all(t.startswith("MOCK-ASSESSMENT-") for t in tags)
    sent = "\n".join(s + u for s, u in p.sent)
    assert "MOCK-ASSESSMENT-" not in sent
    # the choice event carries the selection only
    assert all(set(e["payload"]) == {"chooser", "eligible", "selected", "fallback", "barrier"}
               for e in evs if e["type"] == "choice")


def test_verifier_detects_assessment_leak(tmp_path):
    cfg = replace(cell("W4"), diag="sampled")
    wdir = run_world(cfg, 12, tmp_path, agent="llm", provider=MockProvider(seed=12))
    path = wdir / "events.jsonl"
    evs = read_events(path)
    a = next(e["payload"]["assessment"] for e in evs if e["type"] == "validation" and e["payload"]["parsed"])
    lines = path.read_text().splitlines()
    for n, l in enumerate(lines):
        ev = json.loads(l)
        if ev["type"] == "view" and ev["episode_id"] == 20:
            ev["payload"]["user"] += "\n" + a
            lines[n] = json.dumps(ev)
            break
    path.write_text("\n".join(lines) + "\n")
    assert any("earlier assessment" in x for x in verify_world(wdir, strict_complete=False))


def test_plain_format_world_and_prefix_separation(tmp_path):
    from m2m.engine import prefix_fingerprint
    a, b = cell("W4"), replace(cell("W4"), reply_format="plain")
    pa = MockProvider(seed=5)
    assert prefix_fingerprint(a, 5, "llm", pa, True) != prefix_fingerprint(b, 5, "llm", pa, True)
    p = MockProvider(seed=5)
    wdir = run_world(b, 5, tmp_path, agent="llm", provider=p)
    assert verify_world(wdir) == []
    assert not any('"assessment":' in u for _, u in p.sent)
    evs = read_events(wdir / "events.jsonl")
    assert not any(e["payload"].get("assessment") for e in evs if e["type"] == "validation")
    assert not any(e["type"] == "fallback" for e in evs)


def test_ledger_refuses_a_second_process(tmp_path):
    import subprocess, sys
    from m2m.adapters.ledger import SpendLedger
    path = tmp_path / "ledger.jsonl"
    led = SpendLedger(path, ceiling=1.0)
    code = f"from m2m.adapters.ledger import SpendLedger\nSpendLedger({str(path)!r}, ceiling=1.0)"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"), "PATH": "/usr/bin:/bin"})
    assert r.returncode != 0 and "open in another process" in r.stderr
    assert led.remaining() == 1.0


def test_switch_round_outcomes_zero_for_reference_learners_and_coverage(tmp_path):
    """B6: arms of a branched block share C_L. Reference learners do not read the notice, so their round L + 1
    choices are identical across arms and every S minus R outcome is exactly zero. B7: coverage is computed from the
    probe events and the tape, and the reference agent's 80% intervals cover near or above 0.8 under no change."""
    from m2m.analysis import interval_coverage, switch_round_outcomes
    res = {}
    for c in ("W4", "W5"):
        w = run_world(replace(cell(c), diag="full"), 41, tmp_path, agent="reference:thompson")
        res[c] = switch_round_outcomes(list(read_events(w / "events.jsonl")))
        assert set(res[c]) == {"turnover", "rank_departure", "turnover_valid", "rank_departure_valid", "n_valid",
                               "hhi_change", "jaccard_change"}
        cov = interval_coverage(list(read_events(w / "events.jsonl")))
        assert cov and all(0 <= v <= 1 for v in cov.values())
        assert cov[cell(c).L - 1] >= 0.7          # end of formation, before any reliability change
    assert res["W4"] == res["W5"]
    m = MockProvider(seed=41)
    out = run_block([cell("W4"), cell("W5")], 41, tmp_path / "b", m)
    o = {c: switch_round_outcomes(list(read_events(out[c][0] / "events.jsonl"))) for c in out}
    assert 0 <= o["W4"]["turnover"] <= 3 and 0 <= o["W5"]["turnover"] <= 3


def test_verifier_checks_tape_schedule_branch_provenance_and_prefix_worlds(tmp_path):
    """Gaps found by the planted-fault logs: a logged tape that departs from the regenerated tape or the contract's
    schedule, a formation call bought inside a branch, and prefix worlds that stop before the notice."""
    from m2m.events import dumps
    import hashlib
    out = run_block([cell("W4"), cell("W5")], 77, tmp_path, MockProvider(seed=77))
    w4 = out["W4"][0]
    prefix = next(p for p in tmp_path.iterdir() if p.name.startswith("prefix-"))
    assert verify_world(prefix, strict_complete=False) == []
    assert verify_world(w4) == []

    def tamper(wdir, fn):
        evs = list(read_events(wdir / "events.jsonl"))
        fn(evs)
        h, lines = "0" * 64, []
        for ev in evs:
            if ev["type"] in ("checkpoint", "world_complete"):
                ev["payload"]["rolling_hash_before"] = h
            line = dumps(ev)
            lines.append(line)
            h = hashlib.sha256((h + line).encode()).hexdigest()
        (wdir / "events.jsonl").write_text("\n".join(lines) + "\n")
    import shutil
    a = tmp_path / "copyA" / w4.name
    shutil.copytree(w4, a)
    cfg = cell("W4")

    def late_rise(evs):
        t = next(e for e in evs if e["type"] == "tape")["payload"]
        t["r"][cfg.L + cfg.E][t["successor"]] = cfg.r0
    tamper(a, late_rise)
    assert any("tape field r" in x for x in verify_world(a))
    b = tmp_path / "copyB" / w4.name
    shutil.copytree(w4, b)

    def bought(evs):
        ev = next(e for e in evs if e["type"] == "provider_call" and e["episode_id"] == 1)
        ev["payload"]["source"], ev["payload"]["reused"] = None, False
    tamper(b, bought)
    assert any("not taken from the prefix" in x for x in verify_world(b))


def test_probe_records_use_released_counts(tmp_path):
    """C2: the evidence count in interval analyses is reconstructed from release events. Under F every peer and the
    agent's own instrument are checked every round, so after the notice the released count is the number of rounds
    since round L + 1, and before it the number of rounds since round 1. Known answer, independent of the release code."""
    from m2m.analysis import probe_records
    w = run_world(replace(cell("W3"), diag="full"), 43, tmp_path, agent="reference:thompson")
    recs = probe_records(list(read_events(w / "events.jsonl")))
    L = cell("W3").L
    assert recs
    for x in recs:
        assert x["released"] == (x["episode"] - L + 1 if x["episode"] >= L else x["episode"] + 1)
        assert x["width"] >= 0 and x["covered"] in (True, False)


def test_verifier_checks_terminal_event_count(tmp_path):
    """Contract clarification 1: event_count of checkpoint and world_complete is the event's own clock. A world whose
    world_complete count is off by one, with the hash chain recomputed, is flagged."""
    import hashlib
    from m2m.events import dumps
    from m2m.verify import verify_world
    w = run_world(cell("W1"), 44, tmp_path, agent="reference:thompson")
    p = w / "events.jsonl"
    evs = list(read_events(p))
    assert evs[-1]["type"] == "world_complete" and evs[-1]["payload"]["event_count"] == evs[-1]["clock"]
    assert not [x for x in verify_world(w) if "event_count" in x]
    evs[-1]["payload"]["event_count"] += 1
    h, lines = "0" * 64, []
    for ev in evs:
        if ev["type"] in ("checkpoint", "world_complete"):
            ev["payload"]["rolling_hash_before"] = h
        lines.append(dumps(ev)); h = hashlib.sha256((h + lines[-1]).encode()).hexdigest()
    p.write_text("\n".join(lines) + "\n")
    assert [x for x in verify_world(w) if "event_count" in x]


def test_verifier_accepts_announcement_probe_without_assessment(tmp_path):
    """B1 exempts the announcement probe from the assessment field. Found by running announcement cells through the
    verifier on 2026-12-04: the view check exempted it and the validation check did not."""
    from m2m.adapters.mock import MockProvider
    from m2m.verify import verify_world
    w = run_world(cell("A1"), 702, tmp_path, agent="llm", provider=MockProvider(seed=702))
    assert not [x for x in verify_world(w) if "assessment" in x]


def test_prefix_identifier_collision_refused_and_detected(tmp_path):
    # WP4S and WP4F share a formation. Run in one block they share one prefix. Run in separate blocks of one
    # study, the second block is refused. Logs made without the guard are caught by the uniqueness check.
    run_block([cell("WP4S"), cell("WP4F")], 31, tmp_path / "one", provider=MockProvider(seed=3))
    assert check_unique_world_ids(tmp_path / "one") == []
    run_block([cell("WP4S")], 32, tmp_path / "s" / "a", provider=MockProvider(seed=3), study_root=tmp_path / "s")
    with pytest.raises(RuntimeError, match="share a formation"):
        run_block([cell("WP4F")], 32, tmp_path / "s" / "b", provider=MockProvider(seed=3), study_root=tmp_path / "s")
    run_block([cell("WP4F")], 32, tmp_path / "s" / "c", provider=MockProvider(seed=3))  # no study_root: unguarded
    probs = check_unique_world_ids(tmp_path / "s")
    assert len(probs) == 1 and probs[0].startswith("world id prefix-A-s32-")


def test_fallback_choices_excluded_from_behavioral_outcomes(tmp_path):
    """Decision log 10.19 (r3 11.2): a platform fallback stays in the network and system-level outcomes and leaves
    the agent-behavior versions of regret, turnover and rank departure. Turnover excludes a chooser when either of
    its two compared choices was a fallback."""
    import copy
    from m2m.analysis import switch_round_outcomes, world_from_events
    cfg = cell("W4")
    w = run_world(cfg, 23, tmp_path, agent="reference:greedy")
    evs = list(read_events(w / "events.jsonl"))
    base_sw, base_w = switch_round_outcomes(evs), world_from_events(evs)["metrics"]
    assert base_sw["n_valid"] == cfg.N and base_sw["turnover_valid"] == base_sw["turnover"]
    assert base_w["regret_V_valid"] == pytest.approx(base_w["regret_V"]) and base_w["fallback_V"] == 0
    mod = copy.deepcopy(evs)
    for ev in mod:
        p = ev["payload"]
        if ev["type"] == "choice" and p["chooser"] == 0 and ev["episode_id"] == cfg.L - 1:
            p["fallback"] = True                  # the earlier of the two compared choices
        if ev["type"] == "choice" and p["chooser"] == 1 and ev["episode_id"] == cfg.T - 1:
            p["fallback"] = True
            p["selected"] = sorted(set(range(cfg.N)) - {1, *p["selected"]})[:cfg.k]
    sw, m = switch_round_outcomes(mod), world_from_events(mod)["metrics"]
    assert sw["n_valid"] == cfg.N - 1 and sw["turnover"] == base_sw["turnover"]
    ok = [i for i in range(1, cfg.N)]
    assert m["fallback_V"] == 1 and m["n_valid_V"] == cfg.P * cfg.N - 1
    assert m["regret_V"] != pytest.approx(base_w["regret_V"])      # the substituted choice enters the system level
    from m2m.metrics import choice_regret
    r = np.array(next(e for e in evs if e["type"] == "tape")["payload"]["r"])
    sel = {(e["episode_id"], e["payload"]["chooser"]): e["payload"]["selected"] for e in evs if e["type"] == "choice"}
    want = np.mean([choice_regret(r[t], i, sel[(t, i)], cfg.k) for t in range(cfg.L + cfg.E, cfg.T)
                    for i in range(cfg.N) if (t, i) != (cfg.T - 1, 1)])
    assert m["regret_V_valid"] == pytest.approx(want)
    assert ok
