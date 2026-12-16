"""Mutation suite (verification protocol, implementation fidelity).

Each mutant introduces one scientifically consequential error into a copy of the source tree. The full test
suite is run against the copy. A mutant is killed if at least one test fails. A surviving mutant marks a gap
in verification. The working tree is never modified. Usage: PYTHONPATH=src python3 scripts/mutation_suite.py
Output: analysis/verification/mutation_results.json
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# name: (file, original text, mutated text, what the error would do scientifically)
MUTANTS = {
    # amendments B1 to B4 (reply format)
    "assessment_shown_to_agents": ("src/m2m/engine.py",
                                   "    attempts = []\n    for attempt in (0, 1):\n",
                                   "    attempts = []\n    _P = globals().setdefault('_PREV', {})\n"
                                   "    msg = dict(msg, user=msg['user'] + _P.get((id(caller), i), ''))\n"
                                   "    for attempt in (0, 1):\n",
                                   "appends the agent's previous assessment to its next prompt",
                                   [('        if parsed is not None:\n            return {"parsed": parsed,',
                                     '        if parsed is not None:\n            _P[(id(caller), i)] = "\\n" + (assessment_of(rec["text"]) or "")\n'
                                     '            return {"parsed": parsed,')]),
    "json_extracted_from_prose": ("src/m2m/adapters/base.py", "    m = FENCE_RE.match(t)\n",
                                  "    t = t[t.find('{'):] if '{' in t else t\n    m = FENCE_RE.match(t)\n",
                                  "accepts replies with free text before the JSON"),
    "duplicate_keys_accepted": ("src/m2m/adapters/base.py", "    if len(keys) != len(set(keys)):", "    if False:",
                                "accepts replies with duplicate keys, where the parser keeps the last value"),
    "schema_constrains_codes": ("src/m2m/schemas.py", '{"choices": {"type": "array", "items": _STR}}',
                                '{"choices": {"type": "array", "items": {"type": "string", "enum": ["AA"]}}}',
                                "lets the output constraint decide eligibility, hiding content failures"),
    "assessment_optional": ("src/m2m/adapters/base.py", 'need = payload | ({"assessment"} if fmt == "assessment" else set())',
                            'need = payload | ({"assessment"} if fmt == "assessment" and "assessment" in obj else set())',
                            "accepts assessment-format replies that omit the assessment"),
    "leak_unobserved_audit": ("src/m2m/engine.py", "for j in np.flatnonzero(rel[i]):",
                              "for j in np.flatnonzero(rel[i] | (e == 0)):",
                              "releases every audit of round 1 regardless of regime"),
    "regime_shown_before_notice": ("src/m2m/memory.py", 'if not v["notice"]:', "if False:",
                                   "states the arm's post-switch rule from round 1"),
    "notice_one_round_late": ("src/m2m/engine.py", "if cfg.phase_switch and e == cfg.L:",
                              "if cfg.phase_switch and e == cfg.L + 1:", "gives the notice before round L + 2"),
    "eq_counts_include_formation": ("src/m2m/fastsim.py", "if L <= e < L + E:", "if e < L + E:",
                                    "counts formation audits as equalization coverage"),
    "psi_sign_reversed": ("src/m2m/analysis.py", 'PSI_SR = {"W4": 1, "W1": -1, "W5": -1, "W2": 1}',
                          'PSI_SR = {"W4": -1, "W1": 1, "W5": 1, "W2": -1}', "reverses the sign of psi_SR"),
    "branches_as_independent_units": ("src/m2m/analysis.py", "    n = len(vals)\n",
                                      "    n = sum(len(v) for d in by.values() for v in d.values())\n",
                                      "treats every world, not every seed, as an independent unit"),
    "consultation_edge_reversed": ("src/m2m/engine.py", '{"sender": int(j), "receiver": i,',
                                   '{"sender": i, "receiver": int(j),', "delivers readings against the edge"),
    "cache_reused_across_runs": ("src/m2m/engine.py", 'if r.get("run_fingerprint") == fp:', "if True:",
                                 "reuses cached responses from another model or configuration"),
    "prefix_miss_pays_new_call": ("src/m2m/engine.py",
                                  'if self.prefix_cache is not None and meta["episode"] < self.prefix_until:',
                                  'if self.prefix_cache is not None and meta["episode"] < self.prefix_until and key in self.prefix_cache:',
                                  "a branch whose formation diverged silently buys new formation calls"),
    "prefix_fingerprint_includes_regime": ("src/m2m/engine.py", 'c.pop("regime"); c.pop("cell")', 'c.pop("cell")',
                                           "arms of one block can no longer share a prefix"),
    "probe_counts_whole_session": ("src/m2m/memory.py", 'v["count_from"] = self.cfg.L + 1 if v["notice"] else 1',
                                   'v["count_from"] = 1', "asks for counts over the whole session, not the phase"),
    "change_aware_benchmark_without_hazard": ("src/m2m/analysis.py",
                                              "def paired_judgments(evs: List[dict], cfg: WorldConfig, tape: dict, hazard: float = 1 / 20)",
                                              "def paired_judgments(evs: List[dict], cfg: WorldConfig, tape: dict, hazard: float = 0.0)",
                                              "change-aware benchmark collapses to the stationary one"),
    "empty_class_mean_zero": ("src/m2m/fastsim.py", "return np.where(n > 0, np.where(sel, x, 0).sum(axes) / np.maximum(n, 1), np.nan)",
                              "return np.where(sel, x, 0).sum(axes) / np.maximum(n, 1)",
                              "averages empty conditioning classes in as zeros"),
    "judgment_view_drops_reading": ("src/m2m/memory.py", 'for j in self.row_order[i] if j in d]',
                                    'for j in self.row_order[i] if j in d][:-1]',
                                    "drops one consulted reading from the judgment view"),
    # decision log 10.9 (prefix identifiers)
    "prefix_collision_allowed": ("src/m2m/engine.py", "    if elsewhere:\n        raise RuntimeError(",
                                 "    if False:\n        raise RuntimeError(",
                                 "creates a second prefix under an identifier that already exists in the study"),
    "duplicate_ids_unreported": ("src/m2m/verify.py", "for name, v in sorted(seen.items()) if len(v) > 1]",
                                 "for name, v in sorted(seen.items()) if len(v) > 2]",
                                 "does not report two different logs under one world identifier"),
    # decision log 10.11 (GPT challenge set 1): one production defect per repaired verifier check
    "signal_differs_from_tape": ("src/m2m/engine.py", '{"agent": j, "signal": int(tape.X[e, j]),',
                                 '{"agent": j, "signal": int(tape.X[e, j]) ^ int(j == 0 and e == 3),',
                                 "logs one private signal that differs from the tape"),
    "prefix_calls_overcounted": ("src/m2m/engine.py", '"prefix_calls_used": len(cache)}',
                                 '"prefix_calls_used": len(cache) + 1}',
                                 "overstates the formation calls reused from the prefix"),
    "fallback_flag_without_fallback": ("src/m2m/engine.py", '                                     "fallback": fb,\n',
                                       '                                     "fallback": fb or (i == 0 and e == 2),\n',
                                       "flags an accepted choice as a fallback"),
    "release_rule_mislabelled": ("src/m2m/engine.py", '"rule": "own" if j == i else rule}',
                                 '"rule": "own" if j == i else ("full" if e == 9 else rule)}',
                                 "records the wrong rule on post-switch audit releases"),
    "probe_record_altered": ("src/m2m/engine.py", 'log.write("probe", {"agent": i, "kind": kind, "response": resp, "valid": valid},',
                             'log.write("probe", {"agent": i, "kind": kind, "response": ({c: dict(v, checks=v["checks"] + 1) '
                             'for c, v in resp.items()} if kind == "reliability" and is_llm and resp else resp), "valid": valid},',
                             "changes probe check counts after validation"),
    "wave_id_nonzero": ("src/m2m/events.py", '"wave_id": wave,', '"wave_id": wave + int(self.clock == 50),',
                        "writes a nonzero wave_id on one event"),
    # GPT challenge set 3 contract requirements (decision log 10.15)
    "judgment_incl_prob_wrong": ("src/m2m/engine.py", '"incl_prob": float(tape.incl_prob[e, i]), "judgment": int(jdg),',
                                 '"incl_prob": float(tape.incl_prob[e, i]) * (1.5 if e >= 12 else 1), "judgment": int(jdg),',
                                 "records a wrong inclusion probability on elicited judgments"),
    "design_incl_prob_wrong": ("src/m2m/environment.py", "prob[lo:hi, :] = m / len(cells)",
                               "prob[lo:hi, :] = m / (len(cells) + N) if lo == 0 else m / len(cells)",
                               "computes inclusion probabilities that depart from the design, tape and records agreeing"),
    "checkpoint_episode_wrong": ("src/m2m/events.py", '{"episode_completed": episode,',
                                 '{"episode_completed": episode - int(episode == 10),',
                                 "names the wrong completed episode in one checkpoint"),
    "eligible_omits_peer": ("src/m2m/engine.py", '"eligible": rosters[i], "selected"',
                            '"eligible": (rosters[i][:-1] if e == 9 else rosters[i]), "selected"',
                            "records an eligible set missing one peer"),
    "reused_call_wrong_source": ("src/m2m/engine.py", 'source=f"prefix:{self.prefix_source}")',
                                 'source=f"prefix:{self.prefix_source}-other")',
                                 "names a source other than the branch's prefix on reused calls"),
    "call_key_wrong_purpose": ("src/m2m/engine.py", 'key = f"{e}|{i}|{purpose}|{prompt_hash(m)}|{attempt}"',
                               'key = f"{e}|{i}|{purpose if e != 9 else purpose + \'x\'}|{prompt_hash(m)}|{attempt}"',
                               "writes a call key whose purpose differs from its view"),
    # decision log 10.18 (provenance register): cell label and design
    "cell_label_without_its_design": ("src/m2m/config.py", 'src = ("C" + rest) if rest[0].isdigit() else rest',
                                      'src = ("C" + rest) if rest[0].isdigit() else ("C4" if rest == "A4" else rest)',
                                      "runs WA4 worlds without the announcement while labelling them WA4"),
    "probe_schedule_shifted": ("src/m2m/environment.py", "        rel = [cfg.L, cfg.L + cfg.E]\n",
                               "        rel = [cfg.L + 1, cfg.L + cfg.E]\n",
                               "takes the first reliability probe a round late, manifest plan and probes agreeing"),
    # decision log 10.19 (A1): fallback choices leave the behavioral outcomes
    "fallback_kept_in_behavioral_regret": ("src/m2m/metrics.py", "if valid is not None and valid[bb, t, i]:",
                                           "if valid is not None:",
                                           "counts platform fallbacks as the agent's own choices in behavioral regret"),
    "turnover_excludes_only_later_fallback": ("src/m2m/analysis.py",
                                              '            if e["payload"].get("fallback"):',
                                              '            if e["payload"].get("fallback") and e["episode_id"] == L:',
                                              "keeps a chooser in behavioral turnover when its earlier choice was a fallback"),
}


def run(name):
    f, a, b = MUTANTS[name][:3]
    extra = MUTANTS[name][4] if len(MUTANTS[name]) > 4 else []
    with tempfile.TemporaryDirectory() as td:
        dst = Path(td) / "p"
        shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns("analysis", "docs", ".git", ".pytest_cache", "__pycache__"))
        p = dst / f
        s = p.read_text()
        if s.count(a) != 1:
            return name, "MUTATION_NOT_APPLIED", ""
        s = s.replace(a, b)
        for a2, b2 in extra:
            if s.count(a2) != 1:
                return name, "MUTATION_NOT_APPLIED", ""
            s = s.replace(a2, b2)
        p.write_text(s)
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider"], cwd=dst,
                           capture_output=True, text=True, env={"PYTHONPATH": str(dst / "src"), "PATH": "/usr/bin:/bin"})
        failed = [l for l in r.stdout.splitlines() if l.startswith("FAILED")]
        return name, ("killed" if r.returncode != 0 else "SURVIVED"), failed[0] if failed else r.stdout.splitlines()[-1]


if __name__ == "__main__":
    with Pool(7) as pool:
        res = pool.map(run, list(MUTANTS))
    out = {n: {"status": s, "first_failure": d, "file": MUTANTS[n][0], "error_introduced": MUTANTS[n][3]} for n, s, d in res}
    (ROOT / "analysis" / "verification").mkdir(parents=True, exist_ok=True)
    (ROOT / "analysis" / "verification" / "mutation_results.json").write_text(json.dumps(out, indent=1))
    for n, s, d in res:
        print(f"{s:22s} {n:40s} {d[:110]}")
