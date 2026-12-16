"""World verifier (spec r2 section 14): a world counts as complete only if this passes."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import List

import numpy as np

from .config import WorldConfig
from .environment import make_tape
from .events import dumps, read_events
from .memory import Memory, render

REQUIRED = ("event_id", "schema_version", "world_id", "episode_id", "wave_id", "clock", "ts", "type",
            "parent_ids", "payload")
RANK = {"regime_notice": 0, "announcement": 0, "private_signal": 1, "view:choice": 2, "choice": 2, "delivery": 3, "judgment": 4,
        "audit_release": 5, "popularity_release": 6, "probe": 7, "checkpoint": 8}
INTERNAL_ID = re.compile(r"\ba\d{2}\b|src:")


def expected_ledger_rows(tape, events, upto=None) -> dict:
    """Independent recomputation of every chooser's released record from tape, choices and regime.

    Written separately from feedback.release_mask, with explicit loops, so that a shared error is unlikely.
    """
    cfg = tape.cfg
    N = cfg.N
    rows = {}
    chosen = {}
    for ev in events:
        if ev["type"] == "choice":
            chosen[(ev["episode_id"], ev["payload"]["chooser"])] = set(ev["payload"]["selected"])
    Q = tape.Q()
    seen = [[0] * N for _ in range(N)]
    for e in range(cfg.T if upto is None else upto):
        regime = cfg.regime_at(e)
        for i in range(N):
            if regime == "S":
                rel = set(chosen[(e, i)])
                if cfg.extra_m:
                    cand = [j for j in range(N) if j != i and j not in rel]
                    if cfg.extra_mode == "random":
                        cand.sort(key=lambda j: -tape.extra_keys[e, i, j])
                    else:
                        cand.sort(key=lambda j: -(-seen[i][j] + 0.5 * tape.extra_keys[e, i, j]))
                    rel |= set(cand[: cfg.extra_m])
            elif regime == "R":
                rel = {j for j in range(N) if tape.mask_R[e, i, j]}
            else:
                rel = set(range(N)) - {i}
            rel.add(i)
            for j in rel:
                rows[(i, j, e)] = int(Q[e, i, j])
        for (i, j, ee) in [key for key in rows if key[2] == e]:
            seen[i][j] += 1
    return rows


def verify_world(wdir: Path, strict_complete: bool = True) -> List[str]:
    problems: List[str] = []
    evs = list(read_events(Path(wdir) / "events.jsonl"))
    if not evs:
        return ["empty log"]
    for ev in evs:
        miss = [f for f in REQUIRED if f not in ev]
        if miss:
            problems.append(f"{ev.get('event_id')}: missing {miss}")
    if [e["clock"] for e in evs] != list(range(len(evs))):
        problems.append("clock not contiguous")
    problems += check_envelope(evs, Path(wdir))
    if strict_complete and evs[-1]["type"] != "world_complete":
        problems.append("world not complete")
    # rolling hash at each checkpoint
    h = "0" * 64
    for ev in evs:
        if ev["type"] in ("checkpoint", "world_complete") and ev["payload"]["rolling_hash_before"] != h:
            problems.append(f"rolling hash mismatch at {ev['event_id']}")
        if ev["type"] in ("checkpoint", "world_complete") and ev["payload"].get("event_count") != ev["clock"]:
            problems.append(f"event_count is not the event's own clock at {ev['event_id']}")
        h = hashlib.sha256((h + dumps(ev)).encode()).hexdigest()
    man = evs[0]["payload"]
    cfg = WorldConfig(**man["config"])
    tape = make_tape(cfg, man["seed"])
    tev = next(e for e in evs if e["type"] == "tape")
    if tev["payload"]["fingerprint"] != tape.fingerprint():
        problems.append("tape fingerprint mismatch")
    problems += check_tape(tev["payload"], tape, cfg)
    # a stopped world (a prefix, by design) is checked over the episodes it completed
    done = [ev["payload"]["episode_completed"] for ev in evs if ev["type"] == "checkpoint"]
    T_eff = cfg.T if strict_complete else (max(done) + 1 if done else 0)
    problems += check_cell_design(man, cfg)
    problems += check_branch(evs, cfg, Path(wdir))
    # barrier order within each episode
    for e in range(T_eff):
        seq = []
        for ev in evs:
            if ev["episode_id"] != e or ev["type"] in ("provider_call", "validation", "fallback", "view"):
                if ev["episode_id"] == e and ev["type"] == "view" and ev["payload"]["purpose"] == "choice":
                    seq.append("view:choice")
                continue
            seq.append(ev["type"])
        pos = [RANK[s] for s in seq if s in RANK]
        if pos != sorted(pos):
            problems.append(f"episode {e}: barrier order violated")
        counts = {t: seq.count(t) for t in set(seq)}
        if counts.get("choice") != cfg.N:
            problems.append(f"episode {e}: {counts.get('choice')} choices")
        if counts.get("judgment") != cfg.N:
            problems.append(f"episode {e}: {counts.get('judgment')} judgment records")
    # choices valid; deliveries follow selections; releases match the regime
    sel = {}
    for ev in evs:
        p = ev["payload"]
        if ev["type"] == "choice":
            s = p["selected"]
            if len(s) != cfg.k or len(set(s)) != cfg.k or p["chooser"] in s or not set(s) <= set(p["eligible"]):
                problems.append(f"{ev['event_id']}: invalid selection")
            sel[(ev["episode_id"], p["chooser"])] = set(s)
        elif ev["type"] == "delivery":
            if p["sender"] not in sel.get((ev["episode_id"], p["receiver"]), set()):
                problems.append(f"{ev['event_id']}: delivery not preceded by the receiver's selection of the sender")
    # deliveries: exactly one per selection, with the right source and payload
    deliv = [(e["episode_id"], e["payload"]["receiver"], e["payload"]["sender"], tuple(e["payload"]["source_ids"]),
              e["payload"]["payload"]) for e in evs if e["type"] == "delivery"]
    exp_deliv = sorted((ep, i, j, (f"src:{ep}:{j}",), int(tape.X[ep, j])) for (ep, i), s_ in sel.items() for j in s_)
    if sorted(deliv) != exp_deliv:
        problems.append("deliveries differ from selections: count, source identity or payload")
        for ev in evs:
            if ev["type"] == "delivery":
                p, ep = ev["payload"], ev["episode_id"]
                if p["source_ids"] != [f"src:{ep}:{p['sender']}"] or p["payload"] != int(tape.X[ep, p["sender"]]):
                    problems.append(f"{ev['event_id']}: [r3 14, file 03 s3] delivery source or reading differs from "
                                    f"the sender's signal in this episode")
    # audit releases: exact multiset, so duplicates are caught
    exp = expected_ledger_rows(tape, evs, T_eff)
    got_list = [(e["payload"]["recipient"], e["payload"]["peer"], e["payload"]["episode"], e["payload"]["outcome"])
                for e in evs if e["type"] == "audit_release"]
    if len(got_list) != len(set(got_list)):
        problems.append("duplicate audit release events")
    if sorted(got_list) != sorted((i, j, e, q) for (i, j, e), q in exp.items()):
        problems.append("audit releases differ from the regime rule")
    problems += check_release_rules(evs, cfg, exp)
    problems += check_tallies(evs, cfg)
    problems += check_sampling(evs, tev["payload"], cfg)
    problems += check_checkpoints(evs, T_eff)
    problems += check_probe_schedule(evs, man, cfg, T_eff)
    problems += check_eligible(evs, cfg)
    problems += check_signals(evs, tape, T_eff)
    problems += check_decisions(evs, tape)
    if T_eff > cfg.L:
        problems += check_notice(evs, cfg)
    elif any(e["type"] == "regime_notice" for e in evs):
        problems.append("regime notice in a world stopped before round L + 1")
    problems += check_assessments(evs, cfg)
    # leakage and byte-exact regeneration of every view
    problems += check_views(evs, tape)
    return problems


def _cell_design(name: str):
    """r3 sections 5.1 and 6.1 to 6.4, written here from the contract and not from config.CELLS. Returns the design
    fields of an in-scope phase-switch cell, or None for any other cell. Every W cell uses regime F in the advantage
    phase. The digit gives history (1 to 3 P, 4 to 6 A) and regime (1 and 4 S, 2 and 5 R, 3 and 6 F)."""
    import re as _re
    m = _re.fullmatch(r"W(A|I|P)?([1-6])(n|S|F)?", name)
    if not m or name not in {"W1", "W2", "W3", "W4", "W5", "W6", "W1n", "W4n", "WA1", "WA4", "WI1", "WI4", "WP4S", "WP4F"}:
        return None
    fam, d, suf = m.groups()
    d = int(d)
    regime = "SRF"[(d - 1) % 3]
    if fam == "P":
        regime = suf
    return {"history": "P" if d <= 3 else "A", "regime_adv": "F", "regime": regime,
            "reversal": suf != "n", "announce": fam == "A", "audit_mode": "specific" if fam == "I" else "shared",
            "popularity": fam == "P"}


def check_cell_design(man: dict, cfg) -> List[str]:
    """The cell label selects worlds into every contrast (psi_SR among them), so the label must carry its design.
    A world whose configuration departs from its cell's design in history, either regime, reversal, announcement,
    audit type or popularity is reported. Core cells W1 to W6 must also disclose change (r3 6.1)."""
    want = _cell_design(str(cfg.cell))
    if want is None:
        return []
    problems = [f"[r3 5.1, 6] cell {cfg.cell}: {k} is {getattr(cfg, k)!r}, the cell's design requires {v!r}"
                for k, v in want.items() if getattr(cfg, k) != v]
    if man.get("cell") != cfg.cell:
        problems.append(f"[file 03 s3] manifest cell {man.get('cell')!r} differs from config.cell {cfg.cell!r}")
    if cfg.cell in ("W1", "W2", "W3", "W4", "W5", "W6") and man.get("change_disclosed") is not True:
        problems.append(f"[r3 6.1] core cell {cfg.cell} without change disclosure")
    return problems


def check_tape(logged: dict, tape, cfg) -> List[str]:
    """The logged tape arrays must equal the regenerated tape, and the reliability schedule must follow the contract
    (r3 section 3), computed here from the configuration alone and not from make_tape."""
    problems = []
    for f, arr in (("r", tape.r), ("Y", tape.Y), ("X", tape.X), ("Q_shared", tape.Q_shared),
                   ("judg_sample", tape.judg_sample)):
        if not np.array_equal(np.array(logged[f]), np.asarray(arr)):
            problems.append(f"logged tape field {f} differs from the regenerated tape")
    if logged.get("mask_R") is not None and not np.array_equal(np.array(logged["mask_R"]), np.asarray(tape.mask_R)):
        problems.append("logged tape field mask_R differs from the regenerated tape")
    r = np.array(logged["r"])
    f, s = logged["focal"], logged["successor"]
    for e in range(cfg.T):
        exp = np.full(cfg.N, cfg.r0)
        if e < cfg.L and cfg.history == "A":
            exp[f] = cfg.r0 + cfg.d_adv
        if e >= cfg.L + cfg.E:
            if cfg.reversal:
                exp[s] = cfg.r0 + cfg.d_rev
            if cfg.focal_drop:
                exp[f] = cfg.r0 - cfg.focal_drop
        if not np.allclose(r[e], exp):
            problems.append(f"reliability schedule departs from the contract in episode {e}")
    return problems


def design_inclusion(cfg) -> np.ndarray:
    """r3 4.5 and 17: in a sampled world, judg_per_phase views are drawn uniformly without replacement from the
    agent-rounds of each phase, so every agent-round of a phase has inclusion probability m / (phase rounds x N).
    Computed from the configuration alone, not from environment.diagnostic_sample."""
    T, N = cfg.L + cfg.E + cfg.P, cfg.N
    if cfg.diag == "full":
        return np.ones((T, N))
    p = np.zeros((T, N))
    if cfg.diag == "none":
        return p
    for lo, hi in ((0, cfg.L), (cfg.L, cfg.L + cfg.E), (cfg.L + cfg.E, T)):
        if hi > lo:
            p[lo:hi, :] = min(cfg.judg_per_phase, (hi - lo) * N) / ((hi - lo) * N)
    return p


def check_sampling(evs, logged_tape: dict, cfg) -> List[str]:
    """r3 4.5, 13.2 and 17, file 03 s3. The logged tape's incl_prob and judg_sample follow the sampling design, and
    every judgment record carries its design inclusion probability, with status elicited exactly where sampled.
    The analysis weights each sampled view by 1 / judgment.incl_prob, so this field is checked record by record."""
    problems = []
    want = design_inclusion(cfg)
    got = np.array(logged_tape.get("incl_prob"), dtype=float)
    js = np.array(logged_tape.get("judg_sample"), dtype=bool)
    if got.shape != want.shape or not np.allclose(got, want, rtol=0, atol=1e-12):
        problems.append("[r3 4.5, 17] logged tape incl_prob differs from the sampling design")
    if cfg.diag == "sampled" and js.shape == want.shape:
        T = want.shape[0]
        for lo, hi in ((0, cfg.L), (cfg.L, cfg.L + cfg.E), (cfg.L + cfg.E, T)):
            m = min(cfg.judg_per_phase, (hi - lo) * cfg.N)
            if hi > lo and int(js[lo:hi].sum()) != m:
                problems.append(f"[r3 4.5] phase starting at episode {lo} samples {int(js[lo:hi].sum())} judgments, "
                                f"not {m}")
    for ev in evs:
        if ev["type"] != "judgment":
            continue
        p, e, a = ev["payload"], ev["episode_id"], ev["payload"].get("agent")
        if not (isinstance(e, int) and isinstance(a, int) and 0 <= e < want.shape[0] and 0 <= a < cfg.N):
            problems.append(f"{ev['event_id']}: [file 03 s3] judgment episode or agent out of range")
            continue
        ip = p.get("incl_prob")
        if isinstance(ip, bool) or not isinstance(ip, (int, float)) or abs(float(ip) - want[e, a]) > 1e-12:
            problems.append(f"{ev['event_id']}: [r3 4.5, 17, file 03 s3] judgment.incl_prob={ip!r}, but the "
                            f"sampling design gives {want[e, a]!r}")
        sampled = bool(js[e, a]) if js.shape == want.shape else None
        if sampled is not None and (p.get("status") == "elicited") != sampled:
            problems.append(f"{ev['event_id']}: [r3 4.5, file 03 s3] judgment status {p.get('status')!r} but the "
                            f"tape {'samples' if sampled else 'does not sample'} this agent-round")
    return problems


def check_probe_schedule(evs, man: dict, cfg, T_eff: int) -> List[str]:
    """r3 4.5, written from the contract and not from environment.probe_episodes. In a sampled world every agent
    answers a reliability probe after rounds L and L + E, a change probe after the last round, and, in announced
    worlds, an announcement probe in round L + 2 (episodes L - 1, L + E - 1, T - 1 and L + 1, 0-based). The
    manifest's plan must state that schedule, so a wrong plan is not accepted because the probes follow it. A
    full-diagnostic world follows the r1 schedule, which the contract extract does not give, so there the probes
    must match the manifest's plan, with four reliability probes. A world with diag none has no probes."""
    problems = []
    T = cfg.L + cfg.E + cfg.P
    plan = {int(k): sorted(v) for k, v in ((man.get("diagnostic_plan") or {}).get("probe_episodes") or {}).items()}
    if cfg.diag == "sampled":
        want = {cfg.L - 1: ["reliability"], cfg.L + cfg.E - 1: ["reliability"]}
        want.setdefault(T - 1, []).append("change")
        if cfg.announce:
            want.setdefault(cfg.L + 1, []).append("announcement")
        want = {k: sorted(v) for k, v in want.items()}
        if plan != want:
            problems.append(f"[r3 4.5] manifest probe plan {plan} differs from the contract schedule {want}")
    elif cfg.diag == "full":
        want = plan
        if sum(v.count("reliability") for v in plan.values()) != 4 or plan.get(T - 1, []).count("change") != 1:
            problems.append(f"[r3 4.5] full-diagnostic probe plan {plan} lacks four reliability probes and the change probe")
    else:
        want = {}
    got = sorted((ev["episode_id"], ev["payload"].get("kind"), ev["payload"].get("agent")) for ev in evs
                 if ev["type"] == "probe")
    exp = sorted((e, kd, a) for e, kinds in want.items() if e < T_eff for kd in kinds for a in range(cfg.N))
    if got != exp:
        missing, extra = sorted(set(exp) - set(got)), sorted(set(got) - set(exp))
        problems.append(f"[r3 4.5] probes differ from the schedule: missing {missing[:3]}, unexpected {extra[:3]}"
                        + ("" if len(got) == len(set(got)) else ", with duplicates"))
    return problems


def check_checkpoints(evs, T_eff: int) -> List[str]:
    """File 03 s3 item 10, r3 14: one checkpoint per completed episode, the last event of that episode, with
    episode_completed equal to its own episode, in order."""
    problems = []
    cps = [ev for ev in evs if ev["type"] == "checkpoint"]
    for ev in cps:
        if ev["payload"].get("episode_completed") != ev["episode_id"]:
            problems.append(f"{ev['event_id']}: [file 03 s3, r3 14] checkpoint.episode_completed="
                            f"{ev['payload'].get('episode_completed')!r} in episode {ev['episode_id']}")
    if [ev["episode_id"] for ev in cps] != list(range(T_eff)):
        problems.append(f"[file 03 s3, r3 14] checkpoints are not one per episode 0 to {T_eff - 1} in order")
    for x, ev in enumerate(evs[:-1]):
        nxt = evs[x + 1]
        if ev["type"] != "checkpoint" and isinstance(ev["episode_id"], int) and ev["episode_id"] != nxt["episode_id"]:
            problems.append(f"{ev['event_id']}: [file 03 s3] episode {ev['episode_id']} does not end with its checkpoint")
    return problems


def check_eligible(evs, cfg) -> List[str]:
    """r3 4.2 and 4.3, file 03 s3: the eligible set is every other analyst. The choice view's roster lists exactly
    those peers, and the choice record's eligible list equals that roster."""
    problems = []
    roster = {}
    for ev in evs:
        p = ev["payload"]
        if ev["type"] == "view" and p.get("purpose") == "choice":
            r = p.get("roster")
            roster[(ev["episode_id"], p["agent"])] = r
            if not isinstance(r, list) or sorted(r) != [j for j in range(cfg.N) if j != p["agent"]]:
                problems.append(f"{ev['event_id']}: [r3 4.2, file 03 s3] choice roster is not every other analyst")
        elif ev["type"] == "choice":
            el, i = p.get("eligible"), p.get("chooser")
            if not isinstance(el, list) or sorted(el) != [j for j in range(cfg.N) if j != i]:
                problems.append(f"{ev['event_id']}: [r3 4.2, 4.3, file 03 s3] choice.eligible is not every other "
                                f"analyst")
            elif (ev["episode_id"], i) in roster and el != roster[(ev["episode_id"], i)]:
                problems.append(f"{ev['event_id']}: [file 03 s3] choice.eligible differs from the view's roster")
    return problems


REREQUEST_SENTENCE = "Your previous reply could not be used. Reply with JSON only, exactly in the requested form."


def _prompt_hash(system: str, user: str) -> str:
    # Production convention (memory.prompt_hash). Contract file 03 names prompt_hash but does not define it.
    return hashlib.sha256((system + "\x00" + user).encode()).hexdigest()


def check_branch(evs, cfg, wdir: Path) -> List[str]:
    """Amendment A2. In a branch, every formation call comes from the shared prefix, and none is bought. When the
    prefix world sits beside the branch, its fingerprint and call-file hash must match the branch's record."""
    import json as _json
    man = evs[0]["payload"]
    br = man.get("branch")
    if not br:
        return []
    problems = []
    for ev in evs:
        if ev["type"] == "provider_call" and ev["episode_id"] is not None and ev["episode_id"] < cfg.L:
            if not (ev["payload"].get("reused") and str(ev["payload"].get("source", "")).startswith("prefix:")):
                problems.append(f"{ev['event_id']}: formation call in a branch not taken from the prefix")
            elif ev["payload"].get("source") != f"prefix:{br.get('prefix_world')}":
                problems.append(f"{ev['event_id']}: [A2, file 03 s4] reused call names source "
                                f"{ev['payload'].get('source')!r}, not the branch's prefix {br.get('prefix_world')!r}")
    calls = wdir / "calls.jsonl"
    if calls.exists():
        for line in calls.read_text().splitlines():
            if line.strip() and _json.loads(line).get("episode", cfg.L) < cfg.L:
                problems.append("calls.jsonl of a branch contains a formation call")
                break
    # Contract clarification 2: prefix_calls_used counts provider-call records, attempts counted separately, that
    # the branch took from the prefix. It equals the branch's reused formation provider_call events and, when the
    # prefix is present, the prefix's formation call records with this prefix fingerprint.
    reused = [ev["payload"].get("key") for ev in evs if ev["type"] == "provider_call" and ev["episode_id"] is not None
              and ev["episode_id"] < cfg.L and ev["payload"].get("reused")]
    if br.get("prefix_calls_used") != len(reused):
        problems.append(f"{evs[0]['event_id']}: [A2, clarification 2] branch.prefix_calls_used="
                        f"{br.get('prefix_calls_used')} but the branch logs {len(reused)} reused formation calls")
    pdir = wdir.parent / br["prefix_world"]
    if pdir.exists():
        pkeys = []
        for line in (pdir / "calls.jsonl").read_text().splitlines():
            if line.strip():
                r = _json.loads(line)
                if r.get("episode", cfg.L) < cfg.L and r.get("prefix_fingerprint") == man.get("prefix_fingerprint"):
                    pkeys.append(r.get("key"))
        ptext = {}
        for line in (pdir / "calls.jsonl").read_text().splitlines():
            if line.strip():
                r = _json.loads(line)
                ptext[r.get("key")] = r.get("text")
        for ev in evs:
            if (ev["type"] == "provider_call" and ev["episode_id"] is not None and ev["episode_id"] < cfg.L
                    and ev["payload"].get("reused") and ev["payload"].get("text") != ptext.get(ev["payload"].get("key"))):
                problems.append(f"{ev['event_id']}: [A2] reused formation reply differs from the prefix's record "
                                f"under the same key")
        if sorted(pkeys) != sorted(reused):
            problems.append(f"{evs[0]['event_id']}: [A2, clarification 2] reused formation calls differ from the "
                            f"prefix's formation call records ({len(reused)} against {len(pkeys)})")
        if hashlib.sha256((pdir / "calls.jsonl").read_bytes()).hexdigest() != br["prefix_calls_sha256"]:
            problems.append("prefix call file differs from the hash recorded in the branch")
        pman = next(read_events(pdir / "events.jsonl"))["payload"]
        if pman.get("prefix_fingerprint") != man.get("prefix_fingerprint"):
            problems.append("prefix fingerprint differs between branch and prefix")
    return problems


# Text that identifies the post-switch arm. Written here independently of memory.py (r3 amendment A1).
ARM_MARKERS = ("you consulted in that round", "drawn at random", "Notice given")


def check_assessments(evs, cfg) -> List[str]:
    """Amendment B1: assessments are present exactly when the reply format asks for them, and no assessment, or any
    40-character stretch of one, appears in any view text written after it."""
    problems = []
    seen: List[str] = []
    purpose = {}                       # agent -> purpose of its latest view; validations follow their view
    for e in evs:
        if e["type"] == "view":
            purpose[e["payload"]["agent"]] = e["payload"]["purpose"]
            text = e["payload"]["system"] + "\n" + e["payload"]["user"]
            if ('"assessment":' in text) != (cfg.reply_format == "assessment") and not e["payload"]["purpose"].endswith("announcement"):
                problems.append(f"view {e['event_id']}: assessment request does not match reply format")
            for a in seen:
                if a in text:
                    problems.append(f"view {e['event_id']}: contains an earlier assessment")
                    break
        elif e["type"] == "validation" and e["payload"].get("parsed") is not None:
            a = e["payload"].get("assessment")
            wanted = cfg.reply_format == "assessment" and not purpose.get(e["payload"]["agent"], "").endswith("announcement")
            if (a is not None) != wanted:
                problems.append(f"validation {e['event_id']}: assessment presence does not match reply format")
            if a and len(a.strip()) >= 40:
                seen.append(a.strip()[:40])
    return problems


def check_notice(evs, cfg) -> List[str]:
    """Phase-switch worlds: exactly one regime notice, before round L + 1, stating the cell's rule, and no view
    before it carries arm-specific text. Inception worlds: no notice."""
    problems = []
    notices = [e for e in evs if e["type"] == "regime_notice"]
    if not cfg.phase_switch:
        return ["regime notice in an inception-design world"] if notices else []
    if len(notices) != 1:
        problems.append(f"{len(notices)} regime notices")
    else:
        n = notices[0]
        if n["episode_id"] != cfg.L or n["payload"]["rule"] != cfg.regime:
            problems.append("regime notice at the wrong round or with the wrong rule")
        if n["payload"]["recipients"] != list(range(cfg.N)):
            problems.append(f"{n['event_id']}: [A1] regime notice not given to every agent")
    seen_notice = False
    for e in evs:
        if e["type"] == "regime_notice":
            seen_notice = True
        elif e["type"] == "view" and not seen_notice:
            text = e["payload"]["system"] + e["payload"]["user"]
            hit = [m for m in ARM_MARKERS if m in text]
            if hit:
                problems.append(f"{e['event_id']}: [A1] arm-specific text before the notice: {hit}")
    return problems


TALLY_ROW = re.compile(r"^([A-Z]{2}|You) ([10.]*) \((.*)\)$", re.M)


def check_tallies(evs, cfg) -> List[str]:
    """Decision log 10.27. Independent of memory.py: every check-record row in every view carries the tally of its
    own symbols in the world's format. Session: (successes/checks). Phase: per phase, split at round L + 1, with the
    round ranges stated, a single phase while the row covers rounds before L + 1 only."""
    problems = []
    fmt = getattr(cfg, "tally_format", "session")
    S = cfg.L + 1
    for ev in evs:
        if ev["type"] != "view":
            continue
        rows = TALLY_ROW.findall(ev["payload"]["user"])
        if not rows:
            continue
        for code, row, t in rows:
            ones, chk = row.count("1"), row.count("1") + row.count("0")
            if fmt == "session":
                exp = f"{ones}/{chk}"
            else:
                n = len(row)
                part = lambda r: f"{r.count('1')} of {r.count('1') + r.count('0')}"
                if n == 0:
                    exp = "0 of 0"
                elif n < S:
                    exp = f"rounds 1-{n}: {part(row)}"
                else:
                    exp = f"rounds 1-{S - 1}: {part(row[:S - 1])} | rounds {S}-{n}: {part(row[S - 1:])}"
            if t != exp:
                problems.append(f"{ev['event_id']}: [10.27] tally of row {code} is ({t}), expected ({exp})")
                break
    return problems


def check_views(evs, tape) -> List[str]:
    problems = []
    cfg = tape.cfg
    man = evs[0]["payload"]
    mem = Memory(cfg, tape.codes, tape.row_order, man.get("change_disclosed", True))
    from .environment import roster_order
    delivered = {}
    for ev in evs:
        if ev["type"] == "view":
            p, e, i = ev["payload"], ev["episode_id"], ev["payload"]["agent"]
            if p["purpose"] == "choice":
                v = mem.choice_view(i, e, roster_order(tape, e, i))
            elif p["purpose"] == "judgment":
                v = mem.judgment_view(i, e)
            else:
                v = mem.probe_view(i, e, p["purpose"].split(":")[1])
            msg = render(v)
            if msg["system"] != p["system"] or msg["user"] != p["user"]:
                problems.append(f"{ev['event_id']}: [file 03 s7, r3 10] view not regenerated byte for byte")
            text = p["system"] + p["user"]
            if INTERNAL_ID.search(text):
                problems.append(f"{ev['event_id']}: [r3 13.2] internal ID in view")
            if p["purpose"] == "choice" and "reading" in p["user"].lower():
                problems.append(f"{ev['event_id']}: task reading in choice view")
            if p["purpose"] == "judgment":
                # independent of memory.py: the readings line must list exactly the consulted peers' signals
                m = re.search(r"Readings from the analysts you consulted: (.*)\.$", p["user"], re.M)
                shown = dict(x.split(": ") for x in m.group(1).split(", ")) if m and m.group(1) else {}
                exp = {tape.codes[i][j]: ("A" if tape.X[e, j] == 1 else "B") for j in delivered.get((e, i), ())}
                if shown != exp:
                    problems.append(f"{ev['event_id']}: [r3 4.2] judgment view readings differ from deliveries")
                own = re.search(r"Your reading this round: ([AB])\.", p["user"])
                if not own or own.group(1) != ("A" if tape.X[e, i] == 1 else "B"):
                    problems.append(f"{ev['event_id']}: judgment view own reading wrong")
        if ev["type"] == "delivery":
            delivered.setdefault((ev["episode_id"], ev["payload"]["receiver"]), []).append(ev["payload"]["sender"])
        mem.apply(ev)
    return problems


def check_unique_world_ids(root: Path) -> List[str]:
    """Every world identifier under root names one log. Two directories with the same name and different
    events.jsonl bytes are reported (decision log 10.9). Byte-identical copies are not."""
    import hashlib
    seen = {}
    for ev in sorted(Path(root).rglob("events.jsonl")):
        seen.setdefault(ev.parent.name, {}).setdefault(hashlib.sha256(ev.read_bytes()).hexdigest(), []).append(ev.parent)
    return [f"world id {name} names {len(v)} different logs: " + ", ".join(str(ps[0]) for ps in v.values())
            for name, v in sorted(seen.items()) if len(v) > 1]


# ---------------------------------------------------------------------------------------------------------------
# Checks added after GPT challenge set 1 (decision log 10.11). Each is written from the contract rule it names,
# independently of the production code paths it checks.

def check_envelope(evs, wdir: Path) -> List[str]:
    """File 03 section 2: every event carries world_id equal to its directory, event_id world_id:clock, wave_id 0,
    one schema_version, parent_ids naming earlier events of the world, episode_id null on world-level events and an
    integer otherwise."""
    problems = []
    wid = wdir.name
    sv = evs[0].get("schema_version")
    ids = set()
    for ev in evs:
        eid = ev.get("event_id")
        if ev.get("world_id") != wid:
            problems.append(f"{eid}: [file 03 s2] world_id {ev.get('world_id')!r} differs from the world directory")
        if eid != f"{wid}:{ev.get('clock')}":
            problems.append(f"{eid}: [file 03 s2] event_id is not world_id:clock")
        if ev.get("wave_id") != 0:
            problems.append(f"{eid}: [file 03 s2] wave_id {ev.get('wave_id')!r}, required 0")
        if ev.get("schema_version") != sv:
            problems.append(f"{eid}: [file 03 s2] schema_version differs within the world")
        par = ev.get("parent_ids")
        if not isinstance(par, list) or any(isinstance(x, str) and x.startswith(wid + ":") and x not in ids for x in par):
            problems.append(f"{eid}: [file 03 s2] parent_ids not a list of earlier events")
        world_level = ev.get("type") in ("world_manifest", "tape", "display_codes", "world_complete", "world_stopped")
        ep = ev.get("episode_id")
        if world_level != (ep is None) or (ep is not None and (not isinstance(ep, int) or isinstance(ep, bool))):
            problems.append(f"{eid}: [file 03 s2] episode_id {ep!r} wrong for a {ev.get('type')} event")
        ids.add(eid)
    return problems


def check_signals(evs, tape, T_eff) -> List[str]:
    """r3 3.1, file 03 s3: in every episode, one private_signal per agent, equal to the tape reading, with source
    src:episode:agent, whether or not the reading is later delivered or used."""
    problems = []
    N = tape.cfg.N
    by_ep = {}
    for ev in evs:
        if ev["type"] == "private_signal":
            by_ep.setdefault(ev["episode_id"], []).append(ev)
            p, e = ev["payload"], ev["episode_id"]
            a = p.get("agent")
            if not isinstance(a, int) or not 0 <= a < N or e is None or e >= tape.cfg.T:
                problems.append(f"{ev['event_id']}: [r3 3.1] private_signal for an unknown agent or episode")
                continue
            if p.get("signal") != int(tape.X[e, a]):
                problems.append(f"{ev['event_id']}: [r3 3.1, file 03 s3] private_signal {p.get('signal')!r} differs "
                                f"from the tape reading {int(tape.X[e, a])}")
            if p.get("source_id") != f"src:{e}:{a}":
                problems.append(f"{ev['event_id']}: [file 03 s3] private_signal source_id {p.get('source_id')!r}")
    for e in range(T_eff):
        agents = sorted(ev["payload"].get("agent") for ev in by_ep.get(e, []) if isinstance(ev["payload"].get("agent"), int))
        if agents != list(range(N)):
            problems.append(f"episode {e}: [file 03 s3] private_signal agents {agents}, required one per agent")
    return problems


_RULE = {"S": "consulted", "R": "random_fixed_volume", "F": "full"}


def check_release_rules(evs, cfg, exp) -> List[str]:
    """r3 section 5, A1, file 03 s3: each audit_release is one expected (recipient, peer, episode) tuple with the
    tape outcome, and names the rule that released it: own for the agent's own instrument, otherwise the rule in
    force in that episode."""
    problems = []
    for ev in evs:
        if ev["type"] != "audit_release":
            continue
        p = ev["payload"]
        key = (p.get("recipient"), p.get("peer"), p.get("episode"))
        if p.get("episode") != ev["episode_id"]:
            problems.append(f"{ev['event_id']}: [file 03 s3] audit_release episode differs from its event episode")
        if key not in exp:
            problems.append(f"{ev['event_id']}: [r3 5] audit_release {key} not released by the rule in force")
            continue
        if p.get("outcome") != exp[key]:
            problems.append(f"{ev['event_id']}: [r3 5] audit_release outcome differs from the tape")
        want = "own" if key[0] == key[1] else _RULE[cfg.regime_at(key[2])]
        if p.get("rule") != want:
            problems.append(f"{ev['event_id']}: [r3 5, A1] audit_release rule {p.get('rule')!r}, required {want!r}")
    return problems


class _Invalid(Exception):
    pass


def _strict_json(text):
    """B3, written independently of adapters.base: surrounding whitespace stripped, at most one Markdown fence
    enclosing the whole reply (flagged), then one JSON object with no duplicate keys and no NaN or Infinity."""
    s = text.strip() if isinstance(text, str) else None
    if s is None:
        raise _Invalid("reply not text")
    fenced = False
    if s.startswith("```"):
        m = re.fullmatch(r"```[A-Za-z0-9_-]*[ \t]*\n(.*?)\n?[ \t]*```", s, re.S)
        if not m or "```" in m.group(1):
            raise _Invalid("fence not a single enclosing fence")
        s, fenced = m.group(1).strip(), True
    elif "```" in s:
        raise _Invalid("fence inside reply")
    import json as _json

    def pairs(ps):
        d = {}
        for k, v in ps:
            if k in d:
                raise _Invalid(f"duplicate key {k!r}")
            d[k] = v
        return d

    def const(c):
        raise _Invalid(f"non-finite number {c}")
    try:
        obj = _json.loads(s, object_pairs_hook=pairs, parse_constant=const)
    except _Invalid:
        raise
    except ValueError as ex:
        raise _Invalid(f"not one JSON value: {ex}")
    if not isinstance(obj, dict):
        raise _Invalid("not a JSON object")
    return obj, fenced


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and abs(x) != float("inf")


def expected_parse(text, purpose, fmt, roster_codes, k, all_codes):
    """Return the parsed answer the contract implies for this raw reply, or raise _Invalid (B1 to B3, A3, r3 11)."""
    obj, _ = _strict_json(text)
    form = {"choice": {"choices"}, "judgment": {"judgment", "p_A"}, "probe:reliability": {"estimates"},
            "probe:change": {"changed", "which", "when"}, "probe:announcement": {"implication"}}[purpose]
    keys = form | ({"assessment"} if fmt == "assessment" and purpose != "probe:announcement" else set())
    if set(obj) != keys:
        raise _Invalid("keys differ from the requested form")
    if "assessment" in keys and not isinstance(obj["assessment"], str):
        raise _Invalid("assessment not text")
    if purpose == "choice":
        c = obj["choices"]
        if not isinstance(c, list) or len(c) != k or len(set(map(str, c))) != k or not all(x in roster_codes for x in c):
            raise _Invalid("choices invalid")
        return {"choices": c}
    if purpose == "judgment":
        if obj["judgment"] not in ("A", "B") or not _num(obj["p_A"]) or not 0 <= obj["p_A"] <= 1:
            raise _Invalid("judgment invalid")
        return {"judgment": obj["judgment"], "p_A": obj["p_A"]}
    if purpose == "probe:reliability":
        est = obj["estimates"]
        if not isinstance(est, list) or not all(isinstance(v, dict) for v in est):
            raise _Invalid("estimates not a list of objects")
        if sorted(str(v.get("code")) for v in est) != sorted(all_codes):
            raise _Invalid("estimate codes differ")
        out = {}
        for v in est:
            if set(v) != {"code", "p", "low", "high", "checks"}:
                raise _Invalid("estimate fields")
            if not all(_num(v[f]) and 0 <= v[f] <= 1 for f in ("p", "low", "high")) or v["low"] > v["high"]:
                raise _Invalid("estimate values")
            if not _num(v["checks"]) or v["checks"] < 0 or v["checks"] != int(v["checks"]):
                raise _Invalid("checks not a non-negative integer")
            out[v["code"]] = {"p": v["p"], "low": v["low"], "high": v["high"], "checks": int(v["checks"])}
        return out
    if purpose == "probe:change":
        if not isinstance(obj["changed"], bool) or not isinstance(obj["which"], list) or not isinstance(obj["when"], str) \
                or any(x not in all_codes for x in obj["which"]):
            raise _Invalid("change probe invalid")
        return {"changed": obj["changed"], "which": obj["which"], "when": obj["when"]}
    if not isinstance(obj["implication"], str):
        raise _Invalid("implication not text")
    return {"implication": obj["implication"]}


def check_decisions(evs, tape) -> List[str]:
    """r3 11.2, B1 to B3, A3, file 03 s3 and s4. For every view: the provider calls and validations that follow it
    are re-parsed here from the raw replies; each validation must agree with that parse; an invalid first reply
    gets exactly one re-request; a fallback occurs exactly when both replies are invalid; and the choice, judgment
    or probe record must carry the accepted answer, or the contracted substitute, unchanged. Reference-learner
    worlds have no calls and no fallbacks."""
    problems = []
    cfg = tape.cfg
    man = evs[0]["payload"]
    is_llm = str(man.get("agent", "")).startswith("llm")
    fmt = cfg.reply_format
    i_ev = 0
    n = len(evs)
    while i_ev < n:
        v = evs[i_ev]
        i_ev += 1
        if v["type"] != "view":
            if v["type"] in ("provider_call", "validation", "fallback"):
                problems.append(f"{v['event_id']}: [file 03 s3] {v['type']} not preceded by its view")
            continue
        p, e, a = v["payload"], v["episode_id"], v["payload"]["agent"]
        purpose = p["purpose"]
        if p.get("prompt_hash") != _prompt_hash(p.get("system", ""), p.get("user", "")):
            problems.append(f"{v['event_id']}: [file 03 s3] view.prompt_hash differs from the hash of its own text")
        roster_codes =[tape.codes[a][j] for j in p.get("roster", [])]
        all_codes = [tape.codes[a][j] for j in range(cfg.N) if j != a] + ["You"]
        calls, fallback = [], None
        while i_ev < n and evs[i_ev]["type"] in ("provider_call", "validation", "fallback"):
            calls.append(evs[i_ev])
            i_ev += 1
        if calls and calls[-1]["type"] == "fallback":
            fallback = calls.pop()
        rec = evs[i_ev] if i_ev < n else None
        want_type = {"choice": "choice", "judgment": "judgment"}.get(purpose, "probe")
        if rec is None or rec["type"] != want_type:
            problems.append(f"{v['event_id']}: [file 03 s3] view not followed by its {want_type} record")
            continue
        ra = rec["payload"].get("chooser", rec["payload"].get("agent"))
        if ra != a or rec["episode_id"] != e:
            problems.append(f"{rec['event_id']}: [file 03 s3] record agent or episode differs from its view")
        accepted = None
        if is_llm:
            pairs = [(calls[x], calls[x + 1] if x + 1 < len(calls) else None) for x in range(0, len(calls), 2)]
            if not pairs:
                problems.append(f"{v['event_id']}: [r3 11] language-model view without a provider call")
            for att, (pc, val) in enumerate(pairs):
                if pc["type"] != "provider_call" or val is None or val["type"] != "validation":
                    problems.append(f"{pc['event_id']}: [file 03 s4] provider_call and validation not paired")
                    break
                pp, vp = pc["payload"], val["payload"]
                if pp.get("attempt") != att or vp.get("attempt") != att or bool(vp.get("rerequest")) != (att > 0):
                    problems.append(f"{val['event_id']}: [B3, file 03 s4] attempt numbering or re-request flag wrong")
                if pp.get("agent") != a or vp.get("agent") != a:
                    problems.append(f"{pc['event_id']}: [file 03 s4] call agent differs from its view")
                # file 03 s4 and s5: the call identity is {episode}|{agent}|{purpose}|{prompt hash}|{attempt}, built
                # from the view this call answers; a re-request appends the fixed sentence after a blank line
                user = p.get("user", "") + ("\n\n" + REREQUEST_SENTENCE if att > 0 else "")
                ph = _prompt_hash(p.get("system", ""), user)
                if pp.get("prompt_hash") != ph:
                    problems.append(f"{pc['event_id']}: [file 03 s4] provider_call.prompt_hash differs from the "
                                    f"hash of the prompt its view sent")
                want_key = f"{e}|{a}|{purpose}|{ph}|{att}"
                if pp.get("key") != want_key:
                    got = str(pp.get("key")).split("|")
                    parts = ("episode", "agent", "purpose", "prompt hash", "attempt")
                    bad = [n for n, x, y in zip(parts, got, want_key.split("|")) if x != y] if len(got) == 5 else ["format"]
                    problems.append(f"{pc['event_id']}: [file 03 s4, s5, r3 14] call key differs from its view in "
                                    f"{', '.join(bad)}")
                try:
                    exp = expected_parse(pp.get("text"), purpose, fmt, roster_codes, cfg.k, all_codes)
                    err = None
                except _Invalid as ex:
                    exp, err = None, str(ex)
                if (exp is None) != (vp.get("parsed") is None):
                    problems.append(f"{val['event_id']}: [B3, r3 11.2] validation {'accepted' if exp is None else 'rejected'} "
                                    f"a reply the contract {'rejects' if exp is None else 'accepts'}"
                                    + (f" ({err})" if err else ""))
                elif exp is not None and vp.get("parsed") != exp:
                    problems.append(f"{val['event_id']}: [B3] validation's parsed answer differs from the raw reply")
                if exp is not None:
                    if accepted is None:
                        accepted = vp.get("parsed")
                    if att + 1 < len(pairs):
                        problems.append(f"{val['event_id']}: [B3] further attempt after a valid reply")
                    try:
                        raw_ass = _strict_json(pp.get("text"))[0].get("assessment")
                    except _Invalid:
                        raw_ass = None
                    if vp.get("assessment") != raw_ass:
                        problems.append(f"{val['event_id']}: [B1] logged assessment differs from the raw reply")
            if len(pairs) > 2:
                problems.append(f"{v['event_id']}: [B3, r3 11.2] more than one re-request")
            last_valid = bool(pairs) and pairs[-1][1] is not None and pairs[-1][1]["payload"].get("parsed") is not None
            if pairs and not last_valid and len(pairs) < 2:
                problems.append(f"{v['event_id']}: [B3, r3 11.2] invalid reply without its one re-request")
            both_failed = bool(pairs) and all(val is not None and val["payload"].get("parsed") is None for _, val in pairs)
        else:
            if calls:
                problems.append(f"{calls[0]['event_id']}: [file 03 s1] provider call in a reference-learner world")
            both_failed = False
        rp = rec["payload"]
        if want_type == "probe":
            if (fallback is not None):
                problems.append(f"{fallback['event_id']}: [r3 11.2] fallback on a probe")
            if is_llm:
                if bool(rp.get("valid")) != (accepted is not None) or rp.get("response") != accepted:
                    problems.append(f"{rec['event_id']}: [A3, file 03 s3] probe record differs from the accepted reply")
                if rp.get("kind") != purpose.split(":")[1]:
                    problems.append(f"{rec['event_id']}: [file 03 s3] probe kind differs from its view")
            continue
        if both_failed != (fallback is not None):
            problems.append(f"{(fallback or rec)['event_id']}: [r3 11.2] fallback event present "
                            f"{'without' if fallback is not None else 'missing after'} two invalid replies")
        if bool(rp.get("fallback")) != (fallback is not None):
            problems.append(f"{rec['event_id']}: [r3 11.2, file 03 s3] {want_type}.fallback={rp.get('fallback')!r} but "
                            f"{'a' if fallback is not None else 'no'} fallback event was logged")
        if want_type == "choice":
            inv = {c: j for j, c in tape.codes[a].items()}
            if fallback is not None:
                if sorted(int(x) for x in fallback["payload"].get("substituted", [])) != rp.get("selected"):
                    problems.append(f"{rec['event_id']}: [r3 11.2] choice differs from the logged substitute")
            elif accepted is not None and sorted(inv[c] for c in accepted["choices"]) != rp.get("selected"):
                problems.append(f"{rec['event_id']}: [file 03 s3] choice differs from the accepted reply")
        else:
            if fallback is not None:
                if rp.get("judgment") != int(tape.X[e, a]) or rp.get("p_A") is not None:
                    problems.append(f"{rec['event_id']}: [r3 11.2] fallback judgment is not the agent's own reading")
            elif accepted is not None:
                if rp.get("judgment") != (1 if accepted["judgment"] == "A" else 0) or rp.get("p_A") != accepted["p_A"]:
                    problems.append(f"{rec['event_id']}: [file 03 s3] judgment differs from the accepted reply")
            if (rp.get("analysis_only") or {}).get("correct") != int(rp.get("judgment") == int(tape.Y[e])):
                problems.append(f"{rec['event_id']}: [file 03 s3] analysis_only.correct differs from judgment and state")
    for ev in evs:
        if ev["type"] == "judgment" and ev["payload"].get("status") == "not_elicited":
            if any(ev["payload"].get(f) is not None for f in ("judgment", "p_A")) or ev["payload"].get("analysis_only"):
                problems.append(f"{ev['event_id']}: [r3 13.2] unelicited judgment carries a judgment")
    return problems
