"""One-step replay of recorded choice views in both tallies (STAGE5 protocol section 8a, decision log 10.37). Paid.

Threat addressed: theta_format compares worlds whose histories diverge after round L + 1, so a format difference can
reflect the presentation of the same evidence or the different evidence each format's earlier choices produced.
Replaying fixed views separates the two at the level of single choices.

Material: every choice view of a chooser other than F in rounds L + 2 to L + E (episodes L + 1 to L + E - 1) of the
session-tally, standard-format W4 and W5 worlds of Haiku seed indices 1 to 10. 20 worlds, 11 rounds, 11 choosers:
2,420 views.

Arms: "session" sends the recorded view exactly. "phase" re-renders the tally beside every check-record row in the
phase format (contract clarification 5) and leaves every other byte unchanged. Each view gets both calls, in an order
drawn per view from a generator with a fixed seed. A reply is validated and re-requested exactly as in a world
(engine._llm_decide), and a view whose two attempts both fail has no outcome in that arm.

Checks before any call (prepare). Any failure stops, and no call is made:
  1. the recorded view's prompt hash equals the hash of its system and user text
  2. the recorded check-record block equals Gemini auditor v6.2's render_check_record_block in the session format,
     from the world's audit_release events, and the re-rendered block equals the auditor's phase rendering
  3. the shadow-replay information check: every row equals the row built from the releases of earlier episodes,
     and its 1s and 0s equal a reference learner's success and failure counts fed the same releases
  4. the re-rendered view differs from the recorded view only inside the tally parentheses of check-record rows,
     and its tallies satisfy the platform verifier's phase-format tally check
  5. exactly 20 worlds (one W4 and one W5 per seed) and 2,420 views

Outcomes (analyze), bootstrapping seeds with each seed's W4 and W5 worlds resampled together, 10,000 resamples:
  - reproducibility: share of views whose session replay agrees with the recorded choice on whether F was chosen
  - presentation effect: phase minus session in whether F was chosen, averaged within world, for W4, W5 and
    W5 minus W4 within seed
  - description: the same contrasts for the number of chosen peers outside the chooser's round-L set
Usage:
  PYTHONPATH=src python3 scripts/one_step_replay.py prepare STUDY_DIR AUDITOR_PY OUT_DIR
  M2M_ENV_FILE=... PYTHONPATH=src python3 scripts/one_step_replay.py run OUT_DIR [--parallel 4] [--mock]
  PYTHONPATH=src python3 scripts/one_step_replay.py analyze OUT_DIR
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from m2m.adapters.ledger import Price, SpendLedger
from m2m.config import WorldConfig
from m2m.engine import LLMCaller, _llm_decide
from m2m.events import read_events
from m2m.memory import prompt_hash, tally
from m2m.policies import ReferencePopulation
from m2m.verify import check_tallies

SEEDS = range(5_000_001, 5_000_011)
AUDITOR_MD5 = "9706288ba35e0b5eb79bbcb4e2b5a3c7"
ALLOWANCE = 2.00
ORDER_SEED = 20261207
BOOT_SEED, B = 20261208, 10_000
ROWLINE = re.compile(r"^([A-Z]{2}|You) ([10.]*) \(([^)]*)\)$")
HEADER = "Check record, one symbol per round: 1 checked and right, 0 checked and wrong, . not checked."


class ReplayStop(RuntimeError):
    pass


def _auditor(path: Path):
    md5 = hashlib.md5(path.read_bytes()).hexdigest()
    if md5 != AUDITOR_MD5:
        raise ReplayStop(f"auditor MD5 {md5} is not v6.2 ({AUDITOR_MD5})")
    spec = importlib.util.spec_from_file_location("gemini_auditor_v6_2", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod   # the auditor's dataclasses look their module up here
    spec.loader.exec_module(mod)
    return mod


def rerender(user: str, split: int) -> str:
    """Replace the tally of every check-record row with the phase format. Nothing else changes."""
    out, in_block = [], False
    for line in user.split("\n"):
        if line == HEADER:
            in_block = True
        elif in_block and not ROWLINE.match(line):
            in_block = False
        m = ROWLINE.match(line) if in_block else None
        out.append(f"{m.group(1)} {m.group(2)} {tally(m.group(2), split)}" if m else line)
    return "\n".join(out)


def block(user: str) -> str:
    lines = user.split("\n")
    i = lines.index(HEADER)
    j = i + 1
    while j < len(lines) and ROWLINE.match(lines[j]):
        j += 1
    return "\n".join(lines[i:j])


def select_worlds(study: Path, seeds):
    found = defaultdict(dict)
    for ev in sorted(study.rglob("events.jsonl")):
        if ev.parent.name.startswith("prefix-"):
            continue
        evs = list(read_events(ev))
        if evs[-1]["type"] != "world_complete":
            continue
        man = evs[0]["payload"]
        cfg = WorldConfig(**man["config"])
        if man["seed"] in seeds and cfg.cell in ("W4", "W5") and cfg.tally_format == "session" \
                and cfg.reply_format == "assessment":
            if cfg.cell in found[man["seed"]]:
                raise ReplayStop(f"two {cfg.cell} worlds at seed {man['seed']}")
            found[man["seed"]][cfg.cell] = (ev.parent, evs, cfg)
    return found


def prepare(study: Path, auditor_path: Path, out: Path, seeds=SEEDS):
    """seeds other than SEEDS serve only the mock test, and the manifest records them."""
    aud = _auditor(auditor_path)
    worlds = select_worlds(study, seeds)
    if sorted(worlds) != list(seeds) or any(set(v) != {"W4", "W5"} for v in worlds.values()):
        raise ReplayStop(f"material incomplete: {[(s, sorted(v)) for s, v in sorted(worlds.items())]}")
    views, checks = [], defaultdict(int)
    for seed in seeds:
        for cell in ("W4", "W5"):
            wdir, evs, cfg = worlds[seed][cell]
            N, L, E = cfg.N, cfg.L, cfg.E
            split = L + 1
            tape = next(e for e in evs if e["type"] == "tape")["payload"]
            F = tape["focal"]
            codes = next(e for e in evs if e["type"] == "display_codes")["payload"]["codes"]
            inv = {i: {c: int(a[1:]) for a, c in codes[f"a{i:02d}"].items()} for i in range(N)}
            rel = {}
            for e in evs:
                if e["type"] == "audit_release":
                    p = e["payload"]
                    if p["episode"] != e["episode_id"]:
                        raise ReplayStop(f"{wdir.name}: audit_release episode mismatch")
                    rel[(p["recipient"], p["peer"], p["episode"])] = p["outcome"]
            roundL = {}
            for e in evs:
                if e["type"] == "choice" and e["episode_id"] == L - 1:
                    roundL[e["payload"]["chooser"]] = sorted(e["payload"]["selected"])
            recorded = {}
            for e in evs:
                if e["type"] == "choice":
                    recorded[(e["episode_id"], e["payload"]["chooser"])] = (sorted(e["payload"]["selected"]),
                                                                            bool(e["payload"].get("fallback")))
            # reference learner fed the same releases, for check 3
            pop = ReferencePopulation("greedy", SimpleNamespace(N=N, k=cfg.k, L=L, announce=cfg.announce), 1)
            byep = defaultdict(list)
            for (i, j, ep), q in rel.items():
                byep[ep].append((i, j, q))
            vev = {}
            for e in evs:
                if e["type"] == "view" and e["payload"]["purpose"] == "choice":
                    vev[(e["episode_id"], e["payload"]["agent"])] = e["payload"]
            for ep in range(L + E):
                pop.begin_episode(ep)
                if L + 1 <= ep <= L + E - 1:
                    for i in range(N):
                        if i == F:
                            continue
                        v = vev[(ep, i)]
                        msg = {"system": v["system"], "user": v["user"]}
                        if prompt_hash(msg) != v["prompt_hash"]:
                            raise ReplayStop(f"{wdir.name} e{ep} a{i}: prompt hash")
                        checks["1_prompt_hash"] += 1
                        rows = [ROWLINE.match(l) for l in block(v["user"]).split("\n")[1:]]
                        order = [inv[i][m.group(1)] for m in rows if m.group(1) != "You"]
                        cfg_d = {"L": L, "tally_format": "session"}
                        if aud.render_check_record_block(i, ep, order, codes[f"a{i:02d}"], rel, cfg_d) != block(v["user"]):
                            raise ReplayStop(f"{wdir.name} e{ep} a{i}: session block differs from auditor rendering")
                        new_user = rerender(v["user"], split)
                        cfg_d["tally_format"] = "phase"
                        if aud.render_check_record_block(i, ep, order, codes[f"a{i:02d}"], rel, cfg_d) != block(new_user):
                            raise ReplayStop(f"{wdir.name} e{ep} a{i}: phase block differs from auditor rendering")
                        checks["2_auditor_session_and_phase"] += 1
                        for m in rows:
                            j = i if m.group(1) == "You" else inv[i][m.group(1)]
                            exp = "".join(("1" if rel[(i, j, t)] else "0") if (i, j, t) in rel else "."
                                          for t in range(ep))
                            if m.group(2) != exp or (pop.right[0, i, j], pop.wrong[0, i, j]) != \
                                    (m.group(2).count("1"), m.group(2).count("0")):
                                raise ReplayStop(f"{wdir.name} e{ep} a{i} {m.group(1)}: shadow information check")
                        checks["3_shadow_information"] += 1
                        a, b = v["user"].split("\n"), new_user.split("\n")
                        if len(a) != len(b) or any(x != y and not (ROWLINE.match(x) and ROWLINE.match(y) and
                                                               x.rsplit(" (", 1)[0] == y.rsplit(" (", 1)[0])
                                                   for x, y in zip(a, b)):
                            raise ReplayStop(f"{wdir.name} e{ep} a{i}: re-rendering changed more than tallies")
                        pcfg = SimpleNamespace(L=L, tally_format="phase")
                        if check_tallies([{"type": "view", "payload": {"user": new_user}}], pcfg):
                            raise ReplayStop(f"{wdir.name} e{ep} a{i}: phase tallies fail the verifier's check")
                        checks["4_only_tallies_changed"] += 1
                        F_code = codes[f"a{i:02d}"][f"a{F:02d}"]
                        # the view payload logs the roster as agent indices, the prompt shows it as codes
                        roster = [codes[f"a{i:02d}"][f"a{j:02d}"] for j in v["roster"]]
                        shown = re.search(r"from: ([A-Z, ]+)\. You cannot", v["user"])
                        if not shown or [c.strip() for c in shown.group(1).split(",")] != roster:
                            raise ReplayStop(f"{wdir.name} e{ep} a{i}: roster codes differ from the prompt")
                        views.append({"seed": seed, "cell": cell, "world": wdir.name, "episode": ep, "agent": i,
                                      "F": F, "F_code": F_code, "roundL": roundL[i],
                                      "roundL_codes": [codes[f"a{i:02d}"][f"a{j:02d}"] for j in roundL[i]],
                                      "recorded": recorded[(ep, i)][0], "recorded_fallback": recorded[(ep, i)][1],
                                      "roster": roster, "system": v["system"], "user_session": v["user"],
                                      "user_phase": new_user, "config": dict(json.loads(json.dumps(evs[0]["payload"]["config"])))})
                rel_ep = byep.get(ep, [])
                relm = np.zeros((1, N, N), dtype=bool)
                Q = np.zeros((1, N, N), dtype=int)
                for (i, j, q) in rel_ep:
                    relm[0, i, j], Q[0, i, j] = True, q
                pop.observe(relm, Q)
    if len(views) != 242 * len(seeds):
        raise ReplayStop(f"{len(views)} views, expected {242 * len(seeds)}")
    checks["5_material"] = len(views)
    order = np.random.default_rng(ORDER_SEED).integers(0, 2, len(views))
    for v, o in zip(views, order):
        v["phase_first"] = bool(o)
    out.mkdir(parents=True, exist_ok=True)
    (out / "views.json").write_text(json.dumps(views))
    man = {"checks": dict(checks), "n_views": len(views), "auditor_md5": AUDITOR_MD5,
           "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "views_sha256": hashlib.sha256((out / "views.json").read_bytes()).hexdigest(),
           "seeds": list(seeds), "production_material": list(seeds) == list(SEEDS),
           "worlds": sorted({v["world"] for v in views})}
    (out / "prepare_manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: man[k] for k in ("checks", "n_views", "views_sha256")}, indent=1))


class TaggedCaller(LLMCaller):
    def __init__(self, tag, *a, **kw):
        super().__init__(*a, **kw)
        self.tag = tag

    def one(self, key, msg, cap, meta):
        return super().one(f"replay|{self.tag}|{key}", msg, cap, meta)


def run(out: Path, parallel: int, mock: bool):
    man = json.loads((out / "prepare_manifest.json").read_text())
    if not mock and not man["production_material"]:
        raise ReplayStop("paid replay requires the production material, seeds 5000001 to 5000010")
    if hashlib.sha256((out / "views.json").read_bytes()).hexdigest() != man["views_sha256"]:
        raise ReplayStop("views.json changed after prepare")
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != man["script_sha256"]:
        raise ReplayStop("script changed after prepare")
    views = json.loads((out / "views.json").read_text())
    if mock:
        from m2m.adapters.mock import MockProvider
        prov, model = MockProvider(seed=1), None
    else:
        from m2m.adapters.anthropic_provider import AnthropicProvider
        prov, model = AnthropicProvider("claude-haiku-5-5", Price(0.10, 0.50, cached_input=0.01), thinking="disabled"), \
            "claude-haiku-5-5"
    led = SpendLedger(out / ("mock_ledger.jsonl" if mock else "spend_ledger_replay_anthropic.jsonl"),
                      ceiling=1e9 if mock else ALLOWANCE, label="one-step-replay")
    calls = out / "calls.jsonl"
    cache = {}
    if calls.exists():
        for line in calls.read_text().splitlines():
            r = json.loads(line)
            cache[r["key"]] = r
    callers = {arm: TaggedCaller(arm, prov, led, cache, calls, fingerprint=f"one-step-replay-{arm}")
               for arm in ("session", "phase")}
    stop = threading.Event()

    def one(idx):
        if stop.is_set():
            return None
        v = views[idx]
        cfg = WorldConfig(**v["config"])
        res = {}
        arms = ("phase", "session") if v["phase_first"] else ("session", "phase")
        for arm in arms:
            msg = {"system": v["system"], "user": v[f"user_{arm}"]}
            view = {"roster": v["roster"]}
            r = _llm_decide(callers[arm], "choice", v["episode"], v["agent"], msg, view, cfg)
            got = {a.get("model") for a in r["attempts"] if not a.get("reused")} - {None}
            if model and got - {model}:
                stop.set()
                raise ReplayStop(f"returned model {sorted(got)}")
            res[arm] = {"choice": r["parsed"], "error": r["error"], "n_attempts": len(r["attempts"]),
                        "flags": [f for a in r["attempts"] for f in a["flags"]]}
        return {"idx": idx, **res}

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        results = [r for r in pool.map(one, range(len(views))) if r]
    (out / "results.json").write_text(json.dumps(results))
    print(json.dumps({"views": len(results), "ledger": round(led.committed, 4), "calls": led.calls}))


def _boot(by_seed: dict, f, seed_name: str):
    seeds = sorted(by_seed)
    x = np.array([f(by_seed[s]) for s in seeds], dtype=float)
    keep = ~np.isnan(x)
    x = x[keep]
    n = len(x)
    g = np.random.default_rng([BOOT_SEED, sum(map(ord, seed_name))])
    bs = x[g.integers(0, n, (B, n))].mean(1)
    return {"n_seeds": n, "estimate": float(x.mean()), "boot95": [float(np.percentile(bs, 2.5)),
                                                                   float(np.percentile(bs, 97.5))]}


def analyze(out: Path):
    views = json.loads((out / "views.json").read_text())
    results = {r["idx"]: r for r in json.loads((out / "results.json").read_text())}
    per_world = defaultdict(lambda: defaultdict(list))
    invalid = {"session": 0, "phase": 0}
    for idx, v in enumerate(views):
        r = results.get(idx)
        if r is None:
            continue
        outc = {}
        for arm in ("session", "phase"):
            ch = r[arm]["choice"]
            if ch is None:
                invalid[arm] += 1
                outc[arm] = None
                continue
            codes = ch["choices"] if isinstance(ch, dict) else ch
            outc[arm] = (float(v["F_code"] in codes), float(sum(c not in v["roundL_codes"] for c in codes)))
        key = (v["seed"], v["cell"])
        if outc["session"] is not None:
            # the recorded choice is logged as agent indices, so F's index is compared directly
            per_world[key]["agree"].append(float((v["F"] in v["recorded"]) == bool(outc["session"][0])))
        if outc["session"] is not None and outc["phase"] is not None:
            per_world[key]["dF"].append(outc["phase"][0] - outc["session"][0])
            per_world[key]["dOut"].append(outc["phase"][1] - outc["session"][1])
            per_world[key]["F_session"].append(outc["session"][0])
            per_world[key]["F_phase"].append(outc["phase"][0])
    by_seed = defaultdict(dict)
    for (seed, cell), d in per_world.items():
        by_seed[seed][cell] = {k: float(np.mean(x)) for k, x in d.items()}
    m = lambda cell, k: (lambda s: s[cell][k] if cell in s else np.nan)
    diff = lambda k: (lambda s: s["W5"][k] - s["W4"][k] if {"W4", "W5"} <= set(s) else np.nan)
    res = {"invalid_after_two_attempts": invalid,
           "reproducibility_agreement_on_F": {c: _boot(by_seed, m(c, "agree"), f"agree{c}") for c in ("W4", "W5")},
           "presentation_F_phase_minus_session": {"W4": _boot(by_seed, m("W4", "dF"), "dF4"),
                                                  "W5": _boot(by_seed, m("W5", "dF"), "dF5"),
                                                  "W5_minus_W4": _boot(by_seed, diff("dF"), "dFd")},
           "description_outside_roundL_phase_minus_session": {"W4": _boot(by_seed, m("W4", "dOut"), "dO4"),
                                                              "W5": _boot(by_seed, m("W5", "dOut"), "dO5"),
                                                              "W5_minus_W4": _boot(by_seed, diff("dOut"), "dOd")},
           "F_rate": {f"{c}_{a}": _boot(by_seed, m(c, f"F_{a}"), f"F{c}{a}") for c in ("W4", "W5")
                      for a in ("session", "phase")},
           "by_seed": by_seed}
    (out / "replay_analysis.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "by_seed"}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "run", "analyze"])
    ap.add_argument("args", nargs="+")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--test-seeds", default=None, help="comma-separated seeds, mock test only")
    a = ap.parse_args()
    if a.mode == "prepare":
        sd = [int(x) for x in a.test_seeds.split(",")] if a.test_seeds else SEEDS
        prepare(Path(a.args[0]), Path(a.args[1]), Path(a.args[2]), sd)
    elif a.mode == "run":
        run(Path(a.args[0]), a.parallel, a.mock)
    else:
        analyze(Path(a.args[0]))
