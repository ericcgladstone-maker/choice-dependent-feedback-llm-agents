"""Event-logged Paper 1 world (spec r2 sections 4, 13, 14).

One call to run_world produces one world directory:
  events.jsonl   append-only event log, the record of the world
  calls.jsonl    raw provider responses written as they arrive (resume cache)
Interrupted worlds are resumed by deterministic replay: the tape is regenerated
and checked against the logged one, completed provider calls are reused from
calls.jsonl and never re-requested, and a fresh event log is written. The
partial log is kept, renamed, with its failure cause.
"""
from __future__ import annotations

import json
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .adapters.base import Provider, QuotaStop, assessment_of, validate_choice, validate_judgment, validate_probe
from .schemas import reply_schema, schemas_hash
from .adapters.ledger import BudgetExceeded, SpendLedger, worst_case
from .config import WorldConfig
from .environment import Tape, agent_id, make_tape, probe_episodes, roster_order
from .events import EventLog, dumps, read_events
from .feedback import popularity, release_mask
from .memory import TEMPLATE_HASHES, TEMPLATES, Memory, notice_sentence, prompt_hash, render
from .policies import GRID
from .policies import ReferencePopulation, topk_choice


class ContextTooLong(RuntimeError):
    pass


class WorldStopped(RuntimeError):
    pass


def _est_tokens(msg: Dict[str, str]) -> int:
    # conservative upper bound for ASCII prompts; real counts come from the provider
    return math.ceil((len(msg["system"]) + len(msg["user"])) / 2) + 64


class PrefixMiss(RuntimeError):
    """A branch asked for a formation-phase call that the shared prefix does not hold. Under the phase-switch
    design every arm's formation prompts are identical, so a miss means the arms diverged before the notice."""


class LLMCaller:
    def __init__(self, provider: Provider, ledger: Optional[SpendLedger], cache: Dict[str, dict], calls_path: Path,
                 fingerprint: str, prefix_fp: Optional[str] = None, prefix_cache: Optional[Dict[str, dict]] = None,
                 prefix_until: int = 0, prefix_source: Optional[str] = None):
        self.p, self.ledger, self.cache, self.calls_path = provider, ledger, cache, calls_path
        self.fp, self.prefix_fp = fingerprint, prefix_fp
        self.prefix_cache, self.prefix_until, self.prefix_source = prefix_cache, prefix_until, prefix_source
        self._lock = threading.Lock()

    def _record(self, rec: dict) -> None:
        with self._lock:
            with open(self.calls_path, "a") as fh:
                fh.write(dumps(rec) + "\n")
                fh.flush()
                os.fsync(fh.fileno())

    def one(self, key: str, msg: Dict[str, str], cap: int, meta: dict) -> dict:
        if self.prefix_cache is not None and meta["episode"] < self.prefix_until:
            # branch mode: formation calls come only from the shared prefix, never from a new request
            if key not in self.prefix_cache:
                raise PrefixMiss(f"{key}: not in the shared prefix {self.prefix_source}")
            return dict(self.prefix_cache[key], reused=True, source=f"prefix:{self.prefix_source}")
        if key in self.cache:
            return dict(self.cache[key], reused=True)
        est = _est_tokens(msg)
        if est > self.p.max_input_tokens:
            raise ContextTooLong(f"{key}: about {est} tokens exceeds {self.p.max_input_tokens}")
        rid = None
        if self.ledger is not None:
            rid = self.ledger.reserve(worst_case(self.p.price, est, cap, self.p.reasoning_allowance, rerequests=0),
                                      meta={"key": key})
        try:
            r = self.p.call(msg["system"], msg["user"], cap, meta, schema=meta.get("schema"))
        except Exception:
            if rid:   # the provider may have billed a call that failed in transit
                self.ledger.commit(rid, self.ledger.open[rid], meta={"key": key, "assumed": True})
            raise
        cost = self.p.price.cost(r.usage)
        if rid:
            self.ledger.commit(rid, cost, meta={"key": key, "usage": r.usage})
        rec = dict(key=key, run_fingerprint=self.fp, prefix_fingerprint=self.prefix_fp, episode=meta["episode"], text=r.text, stop_reason=r.stop_reason, usage=r.usage, model=r.model,
                   request_id=r.request_id, latency=r.latency, metadata=r.metadata, nominal_cost=cost)
        self._record(rec)
        return dict(rec, reused=False)


def run_fingerprint(cfg: WorldConfig, seed: int, agent: str, provider: Optional[Provider], hazard: float,
                    prior: str, change_disclosed: bool, replicate: int = 0) -> str:
    """Identity of a run: configuration, seed, agent, provider, model, decoding, caps, prompt templates and
    replicate index. A world directory or cached response is reused only when this matches exactly."""
    import hashlib
    ident = {"config": cfg.to_dict(), "seed": seed, "agent": agent,
             "provider": provider.identity() if provider is not None else None,
             "hazard": None if agent == "llm" else hazard, "prior": None if agent == "llm" else prior,
             "change_disclosed": change_disclosed, "templates": TEMPLATE_HASHES, "replicate": replicate,
             "reply_schemas": schemas_hash(cfg.reply_format)}
    return hashlib.sha256(dumps(ident).encode()).hexdigest()


def prefix_fingerprint(cfg: WorldConfig, seed: int, agent: str, provider: Optional[Provider],
                       change_disclosed: bool) -> Optional[str]:
    """Identity of the shared formation phase of a phase-switch world (r3 amendment A2). It omits only what
    distinguishes arms after the notice: the post-switch regime and the cell label. Worlds with equal prefix
    fingerprints see the same tape, prompts and calls in rounds 1 to L, so their formation can be run once."""
    if not cfg.phase_switch:
        return None
    import hashlib
    c = cfg.to_dict()
    c.pop("regime"); c.pop("cell")
    ident = {"config": c, "seed": seed, "agent": agent,
             "provider": provider.identity() if provider is not None else None,
             "change_disclosed": change_disclosed, "templates": TEMPLATE_HASHES,
             "reply_schemas": schemas_hash(cfg.reply_format)}
    return hashlib.sha256(dumps(ident).encode()).hexdigest()


def _prior_partials(wdir: Path) -> int:
    return len(list(wdir.glob("events.partial.*.jsonl")))


def run_world(cfg: WorldConfig, seed: int, out_root: Path, agent: str = "reference:greedy",
              provider: Optional[Provider] = None, ledger: Optional[SpendLedger] = None,
              hazard: float = 1 / 20, prior: str = "uniform", change_disclosed: bool = True,
              max_workers: int = 8, stop_after_episode: Optional[int] = None,
              world_id: Optional[str] = None, tape_override: Optional[Tape] = None,
              prefix_dir: Optional[Path] = None, replicate: int = 0) -> Path:
    """prefix_dir: a prefix world (see run_block) whose formation-phase calls this world reuses. Every
    formation call must be found there, or the world stops with PrefixMiss. replicate: index of an
    otherwise identical branch, so that duplicate branches are distinct runs."""
    cfg.validate()
    fp = run_fingerprint(cfg, seed, agent, provider, hazard, prior, change_disclosed, replicate)
    pfp = prefix_fingerprint(cfg, seed, agent, provider, change_disclosed)
    world_id = world_id or f"{cfg.cell}-s{seed}-{agent.replace(':', '_')}-{fp[:10]}" + (f"-r{replicate}" if replicate else "")
    wdir = Path(out_root) / world_id
    wdir.mkdir(parents=True, exist_ok=True)
    ev_path, calls_path = wdir / "events.jsonl", wdir / "calls.jsonl"
    tape = tape_override if tape_override is not None else make_tape(cfg, seed)

    if ev_path.exists():
        evs = list(read_events(ev_path))
        if evs and evs[-1]["type"] == "world_complete":
            return wdir
        man = next((e for e in evs if e["type"] == "world_manifest"), None)
        if man and man["payload"].get("run_fingerprint") != fp:
            raise RuntimeError(f"{world_id}: run fingerprint differs from the logged run; refusing to resume or reuse responses")
        logged = next((e for e in evs if e["type"] == "tape"), None)
        if logged and logged["payload"]["fingerprint"] != tape.fingerprint():
            raise RuntimeError(f"{world_id}: regenerated tape does not match the logged tape")
        ev_path.rename(wdir / f"events.partial.{_prior_partials(wdir) + 1}.jsonl")
    cache = {}
    calls_path.touch()                 # every world has calls.jsonl, empty when no paid call is made (clarification 1)
    if calls_path.exists():
        for line in calls_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("run_fingerprint") == fp:     # never reuse a response from another configuration
                    cache[r["key"]] = r

    branch = None
    prefix_cache = None
    if prefix_dir is not None:
        if not cfg.phase_switch or agent != "llm":
            raise ValueError("branching applies to LLM worlds under the phase-switch design")
        prefix_cache, branch = load_prefix(Path(prefix_dir), pfp, cfg.L)

    log = EventLog(ev_path, world_id)
    mem = Memory(cfg, tape.codes, tape.row_order, change_disclosed)
    log.listeners.append(mem.apply)
    is_llm = agent == "llm"
    if is_llm and provider is None:
        raise ValueError("llm agent needs a provider")
    pop = None if is_llm else ReferencePopulation(agent.split(":", 1)[1], cfg, 1, hazard=hazard, prior=prior)
    caller = (LLMCaller(provider, ledger, cache, calls_path, fp, pfp, prefix_cache, cfg.L if prefix_cache is not None else 0,
                        branch["prefix_world"] if branch else None) if is_llm else None)
    N, T, k = cfg.N, cfg.T, cfg.k
    probes = probe_episodes(cfg)

    log.write("world_manifest", {
        "run_fingerprint": fp, "provider_identity": provider.identity() if provider else None,
        "seed": seed, "cell": cfg.cell, "config": cfg.to_dict(), "config_hash": cfg.hash(),
        "agent": agent, "hazard": hazard if not is_llm else None, "prior": prior if not is_llm else None,
        "change_disclosed": change_disclosed, "template_hashes": TEMPLATE_HASHES,
        "code_commit": _git_commit(), "provider": getattr(provider, "name", None),
        "model_requested": getattr(provider, "model", None),
        "decoding": getattr(provider, "decoding", None), "output_caps": getattr(provider, "caps", None),
        "fallback_policy": "uniform random choice from the policy stream; judgment equals own signal",
        "rerequest_policy": "one re-request with identical view plus fixed reminder",
        "diagnostic_plan": {"mode": cfg.diag, "per_phase": cfg.judg_per_phase,
                            "probe_episodes": {str(k_): v for k_, v in probes.items()}},
        "spend_ledger": str(ledger.path) if ledger else None,
        "resumed_from_partials": _prior_partials(wdir),
        "prefix_fingerprint": pfp, "replicate": replicate, "branch": branch,
        "reply_schemas_sha256": schemas_hash(cfg.reply_format),
        # analysis unit: worlds sharing a seed block are dependent (common tape, and a shared prefix if branched)
        "seed_block": f"{cfg.history}|s{seed}|{agent}|{pfp[:16] if pfp else fp[:16]}",
    })
    log.write("tape", {"fingerprint": tape.fingerprint(), "focal": tape.focal, "successor": tape.successor,
                       "r": tape.r, "Y": tape.Y, "X": tape.X, "Q_shared": tape.Q_shared,
                       "Q_specific": tape.Q_specific if cfg.audit_mode == "specific" else None,
                       "mask_R": tape.mask_R if cfg.regime == "R" else None,
                       "judg_sample": tape.judg_sample, "incl_prob": tape.incl_prob})
    log.write("display_codes", {"codes": {agent_id(i): {agent_id(j): c for j, c in tape.codes[i].items()}
                                          for i in range(N)}, "row_order": tape.row_order})

    seen = np.zeros((1, N, N))
    Q = tape.Q()
    prev_chosen = None
    pool = ThreadPoolExecutor(max_workers=max_workers) if is_llm else None
    try:
        for e in range(T):
            if cfg.phase_switch and e == cfg.L:
                notice = notice_sentence({"switch_round": cfg.L + 1, "regime": cfg.regime, "k": cfg.k})
                log.write("regime_notice", {"content": notice, "rule": cfg.regime, "recipients": list(range(N))},
                          episode=e)
            if cfg.announce and e == cfg.L:
                log.write("announcement", {"content": "At this point, all instruments have the same reliability.",
                                           "recipients": list(range(N))}, episode=e)
            if pop:
                pop.begin_episode(e)
            for j in range(N):
                log.write("private_signal", {"agent": j, "signal": int(tape.X[e, j]),
                                             "source_id": f"src:{e}:{j}"}, episode=e)
            # --- choice barrier ---------------------------------------------
            rosters = [roster_order(tape, e, i) for i in range(N)]
            views = [mem.choice_view(i, e, rosters[i]) for i in range(N)]
            msgs = [render(v) for v in views]
            fallback_mask = topk_choice(np.zeros((1, N, N)), tape.policy_u[e][None], k)[0]
            if is_llm:
                results = list(pool.map(lambda i: _llm_decide(caller, "choice", e, i, msgs[i], views[i], cfg),
                                        range(N)))
            else:
                ch = pop.choose(e, tape.policy_u[e][None], tape.policy_ts[e][None], tape.r[e][None])[0]
            chosen = np.zeros((N, N), dtype=bool)
            for i in range(N):
                vev = log.write("view", {"agent": i, "purpose": "choice", "system": msgs[i]["system"],
                                         "user": msgs[i]["user"], "prompt_hash": prompt_hash(msgs[i]),
                                         "roster": rosters[i]}, episode=e)
                inv = {c: j for j, c in tape.codes[i].items()}
                if is_llm:
                    res = results[i]
                    _log_attempts(log, res, i, e, vev)
                    if res["parsed"] is None:
                        sel = list(np.flatnonzero(fallback_mask[i]))
                        log.write("fallback", {"agent": i, "call": "choice", "substituted": sel,
                                               "cause": res["error"]}, episode=e)
                        fb = True
                    else:
                        sel, fb = [inv[c] for c in res["parsed"]["choices"]], False
                else:
                    sel, fb = list(np.flatnonzero(ch[i])), False
                chosen[i, sel] = True
                log.write("choice", {"chooser": i, "eligible": rosters[i], "selected": sorted(int(s) for s in sel),
                                     "fallback": fb,
                                     "barrier": f"e{e}:choice"}, episode=e, parents=[vev["event_id"]])
            # --- delivery -----------------------------------------------------
            for i in range(N):
                for j in np.flatnonzero(chosen[i]):
                    log.write("delivery", {"sender": int(j), "receiver": i, "source_ids": [f"src:{e}:{j}"],
                                           "payload": int(tape.X[e, j]), "status": "delivered"}, episode=e)
            # --- sampled judgments, before feedback ---------------------------
            jidx = [i for i in range(N) if tape.judg_sample[e, i]]
            jviews = {i: mem.judgment_view(i, e) for i in jidx}
            jmsgs = {i: render(v) for i, v in jviews.items()}
            if is_llm and jidx:
                jres = dict(zip(jidx, pool.map(lambda i: _llm_decide(caller, "judgment", e, i, jmsgs[i], jviews[i], cfg), jidx)))
            for i in range(N):
                received = [f"src:{e}:{j}" for j in np.flatnonzero(chosen[i])]
                if i not in jidx:
                    log.write("judgment", {"agent": i, "stage": "final", "status": "not_elicited",
                                           "incl_prob": float(tape.incl_prob[e, i]), "received": received}, episode=e)
                    continue
                vev = log.write("view", {"agent": i, "purpose": "judgment", "system": jmsgs[i]["system"],
                                         "user": jmsgs[i]["user"], "prompt_hash": prompt_hash(jmsgs[i])}, episode=e)
                if is_llm:
                    res = jres[i]
                    _log_attempts(log, res, i, e, vev)
                    if res["parsed"] is None:
                        jdg, pA, fb = int(tape.X[e, i]), None, True
                        log.write("fallback", {"agent": i, "call": "judgment", "substituted": jdg,
                                               "cause": res["error"]}, episode=e)
                    else:
                        jdg, pA, fb = (1 if res["parsed"]["judgment"] == "A" else 0), res["parsed"]["p_A"], False
                else:
                    delivered = {int(j): int(tape.X[e, j]) for j in np.flatnonzero(chosen[i])}
                    jdg, pA = pop.judge(i, 0, int(tape.X[e, i]), delivered, tape.policy_coin[e, i])
                    fb = False
                log.write("judgment", {"agent": i, "stage": "final", "status": "elicited",
                                       "incl_prob": float(tape.incl_prob[e, i]), "judgment": int(jdg),
                                       "p_A": None if pA is None else float(pA), "fallback": fb, "received": received,
                                       "analysis_only": {"correct": int(jdg == tape.Y[e])}},
                          episode=e, parents=[vev["event_id"]])
            # --- feedback -----------------------------------------------------
            rel = release_mask(cfg, chosen[None], tape.mask_R[e][None], tape.extra_keys[e][None], seen, e)[0]
            obs_rel = np.zeros((N, N), dtype=bool)
            obs_q = np.full((N, N), -1)
            rule = {"S": "consulted", "R": "random_fixed_volume", "F": "full"}[cfg.regime_at(e)]
            for i in range(N):
                for j in np.flatnonzero(rel[i]):
                    out = int(Q[e, i, j])
                    log.write("audit_release", {"recipient": i, "peer": int(j), "episode": e, "outcome": out,
                                                "rule": "own" if j == i else rule}, episode=e)
                    obs_rel[i, j], obs_q[i, j] = True, out
            seen += obs_rel[None]
            if pop:
                pop.observe(obs_rel[None], obs_q[None])
            if cfg.popularity:
                counts = popularity(chosen[None])[0]
                for i in range(N):
                    log.write("popularity_release", {"recipient": i, "for_episode": e + 1,
                                                     "counts": {str(j): int(counts[i, j]) for j in range(N) if j != i}},
                              episode=e)
            prev_chosen = chosen
            # --- probes -------------------------------------------------------
            for kind in probes.get(e, []):
                pviews = {i: mem.probe_view(i, e, kind) for i in range(N)}
                pmsgs = {i: render(v) for i, v in pviews.items()}
                if is_llm:
                    pres = dict(zip(range(N), pool.map(lambda i: _llm_decide(caller, "probe:" + kind, e, i, pmsgs[i], pviews[i], cfg), range(N))))
                for i in range(N):
                    vev = log.write("view", {"agent": i, "purpose": "probe:" + kind, "system": pmsgs[i]["system"],
                                             "user": pmsgs[i]["user"], "prompt_hash": prompt_hash(pmsgs[i])}, episode=e)
                    if is_llm:
                        _log_attempts(log, pres[i], i, e, vev)
                        resp, valid = pres[i]["parsed"], pres[i]["parsed"] is not None
                    elif kind == "reliability":
                        resp = reference_reliability_response(pop, mem, tape, i, pviews[i]["count_from"])
                        valid = True
                    else:
                        resp, valid = None, False
                    log.write("probe", {"agent": i, "kind": kind, "response": resp, "valid": valid},
                              episode=e, parents=[vev["event_id"]])
            log.checkpoint(e)
            if stop_after_episode is not None and e >= stop_after_episode:
                raise WorldStopped(f"stopped after episode {e} on request")
        # event_count is the event's own clock, as for checkpoints (contract clarification 1)
        log.write("world_complete", {"episodes": T, "event_count": log.clock, "rolling_hash_before": log.rolling})
    except (BudgetExceeded, ContextTooLong, WorldStopped, PrefixMiss, QuotaStop) as ex:
        log.write("world_stopped", {"cause": f"{type(ex).__name__}: {ex}"})
        log.close()
        if pool:
            pool.shutdown()
        raise
    log.close()
    if pool:
        pool.shutdown()
    return wdir


def reference_reliability_response(pop, mem: Memory, tape: Tape, i: int, count_from: int) -> dict:
    """Information-matched answer to the reliability probe: posterior mean, central 80% credible interval
    on the grid, and the count of released checks from round count_from on."""
    out = {}
    cdf = np.cumsum(pop.post[0, i], axis=-1)
    m = pop.mean()[0, i]
    for j in range(tape.cfg.N):
        lo = float(GRID[min(int((cdf[j] < 0.1).sum()), GRID.size - 1)])
        hi = float(GRID[min(int((cdf[j] < 0.9).sum()), GRID.size - 1)])
        n = sum(1 for ep in mem.ledger[i][j] if ep >= count_from - 1)
        out["You" if j == i else tape.codes[i][j]] = {"p": float(m[j]), "low": lo, "high": hi, "checks": n}
    return out


def load_prefix(prefix_dir: Path, pfp: str, L: int):
    """Read a prefix world: its manifest must carry the same prefix fingerprint and its log must show episodes
    0 to L - 1 complete. Returns the formation-phase call cache and a provenance record."""
    import hashlib
    evs = list(read_events(prefix_dir / "events.jsonl"))
    man = next(e for e in evs if e["type"] == "world_manifest")["payload"]
    if man.get("prefix_fingerprint") != pfp:
        raise RuntimeError(f"{prefix_dir.name}: prefix fingerprint differs; this prefix belongs to another block")
    if not any(e["type"] == "checkpoint" and e["payload"]["episode_completed"] == L - 1 for e in evs):
        raise RuntimeError(f"{prefix_dir.name}: prefix world did not complete round {L}")
    raw = (prefix_dir / "calls.jsonl").read_bytes()
    cache = {}
    for line in raw.decode().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("prefix_fingerprint") == pfp and r.get("episode", L) < L:
                cache[r["key"]] = r
    branch = {"prefix_world": prefix_dir.name, "prefix_run_fingerprint": man["run_fingerprint"],
              "prefix_calls_sha256": hashlib.sha256(raw).hexdigest(), "prefix_calls_used": len(cache)}
    return cache, branch


def run_block(cfgs: List[WorldConfig], seed: int, out_root: Path, provider: Provider,
              ledger: Optional[SpendLedger] = None, replicates: Optional[Dict[str, int]] = None,
              study_root: Optional[Path] = None, **kw) -> Dict[str, List[Path]]:
    """Shared-prefix branching (r3 amendment A2). cfgs are phase-switch arms that differ only in the post-switch
    regime (and cell label). The formation phase is run once, as a prefix world stopped after round L, and every
    arm continues from it. replicates maps a cell to the number of duplicate branches (default 1).
    Returns {cell: [world dirs]}. Arms of one block are one dependent unit in analysis.
    study_root (default out_root): every world of the study lies under it. A prefix identifier must be unique
    there: if a prefix with this identifier exists anywhere else under it, the block is refused, because cells
    that share a formation must be run in one block and share one prefix (decision log 10.9)."""
    pfps = {prefix_fingerprint(c, seed, "llm", provider, kw.get("change_disclosed", True)) for c in cfgs}
    if len(pfps) != 1 or None in pfps:
        raise ValueError("arms of a block must be phase-switch configurations with one common prefix")
    pfp = pfps.pop()
    c0 = cfgs[0]
    pid = f"prefix-{c0.history}-s{seed}-{pfp[:10]}"
    pdir = Path(out_root) / pid
    elsewhere = [d for d in Path(study_root or out_root).rglob(pid) if d.is_dir() and d.resolve() != pdir.resolve()]
    if elsewhere:
        raise RuntimeError(f"{pid} already exists at {elsewhere[0]}; cells that share a formation must be run in one "
                           f"block, so that they share one prefix")
    done = (pdir / "events.jsonl").exists() and any(
        e["type"] == "checkpoint" and e["payload"]["episode_completed"] == c0.L - 1 for e in read_events(pdir / "events.jsonl"))
    if not done:
        try:
            run_world(c0, seed, out_root, agent="llm", provider=provider, ledger=ledger, world_id=pid,
                      stop_after_episode=c0.L - 1, **kw)
        except WorldStopped:
            pass
    out: Dict[str, List[Path]] = {}
    for c in cfgs:
        for rep in range((replicates or {}).get(c.cell, 1)):
            out.setdefault(c.cell, []).append(run_world(c, seed, out_root, agent="llm", provider=provider, ledger=ledger,
                                                        prefix_dir=pdir, replicate=rep, **kw))
    return out


def _llm_decide(caller: LLMCaller, purpose: str, e: int, i: int, msg: Dict[str, str], view: dict,
                cfg: WorldConfig) -> dict:
    cap_kind = purpose.split(":")[0]
    cap = caller.p.caps[cap_kind]
    fmt = cfg.reply_format
    schema = reply_schema(purpose, fmt)
    attempts = []
    for attempt in (0, 1):
        m = msg if attempt == 0 else {"system": msg["system"], "user": msg["user"] + "\n\n" + TEMPLATES["reminder"].strip()}
        key = f"{e}|{i}|{purpose}|{prompt_hash(m)}|{attempt}"
        rec = caller.one(key, m, cap, {"purpose": purpose, "attempt": attempt, "episode": e, "agent": i,
                                       "schema": schema})
        if purpose == "choice":
            parsed, err, flags = validate_choice(rec["text"], view["roster"], cfg.k, fmt)
        elif purpose == "judgment":
            parsed, err, flags = validate_judgment(rec["text"], fmt)
        else:
            parsed, err, flags = validate_probe(rec["text"], purpose.split(":")[1], view["codes"], fmt)
        if rec["stop_reason"] in ("max_tokens", "length"):
            flags = flags + ["truncated"]
        attempts.append(dict(rec, attempt=attempt, error=err, flags=flags, prompt_hash=prompt_hash(m),
                             parsed=parsed, assessment=assessment_of(rec["text"]) if parsed is not None else None))
        if parsed is not None:
            return {"parsed": parsed, "error": None, "attempts": attempts}
    return {"parsed": None, "error": attempts[-1]["error"], "attempts": attempts}


def _log_attempts(log: EventLog, res: dict, i: int, e: int, vev: dict) -> None:
    for a in res["attempts"]:
        pc = log.write("provider_call", _pc_payload(a, i), episode=e, parents=[vev["event_id"]])
        # the assessment is logged here, in an event type memory never reads, so no agent is ever shown it
        log.write("validation", {"agent": i, "attempt": a["attempt"], "parsed": a["parsed"], "assessment": a["assessment"],
                                 "error": a["error"],
                                 "flags": a["flags"], "rerequest": a["attempt"] > 0}, episode=e,
                  parents=[pc["event_id"]])


def _pc_payload(a: dict, i: int) -> dict:
    keys = ("key", "text", "stop_reason", "usage", "model", "request_id", "latency", "metadata",
            "nominal_cost", "attempt", "prompt_hash", "reused", "source")
    d = {k: a.get(k) for k in keys}
    d["agent"] = i
    return d


def _git_commit() -> Optional[str]:
    try:
        import subprocess
        here = Path(__file__).resolve().parent
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=here, capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:
        pass
    return None
