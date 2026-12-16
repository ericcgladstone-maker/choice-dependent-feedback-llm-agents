"""Per-world analysis from immutable event logs (spec r2 sections 8, 17)."""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from .config import WorldConfig
from .metrics import V, world_metrics
from .policies import GRID, JUDGMENT_TIE_TOL, make_prior


def _bayes(weights_signals):
    """Plug-in Bayes from (reliability, signal) pairs. Returns (decision or None for a tie, p_A)."""
    s = sum(np.log(r / (1 - r)) * (1 if x == 1 else -1) for r, x in weights_signals)
    if abs(s) <= JUDGMENT_TIE_TOL:  # mathematical tie with a floating-point residual (decision log 10.34)
        return None, 0.5
    pA = float(1 / (1 + np.exp(-s)))
    return (1 if s > 0 else 0), pA


def paired_judgments(evs: List[dict], cfg: WorldConfig, tape: dict, hazard: float = 1 / 20) -> Dict:
    """Spec r3 section 8.6: on each sampled view, the LLM's judgment against two information-matched Bayes
    decisions and the oracle Bayes decision (true reliabilities), on the same realized evidence and truth.
    matched: posterior means from the released checks under a stationary uniform prior.
    matched_ca: posterior means of the change-aware filter (hazard h, the change-aware reference learner's
    belief rule), which discounts old checks. Ties in a Bayes decision score 0.5."""
    N = cfg.N
    Y = np.array(tape["Y"]); r = np.array(tape["r"])
    prior = make_prior()
    right = np.zeros((N, N)); wrong = np.zeros((N, N))
    post_ca = np.broadcast_to(prior, (N, N, GRID.size)).copy()
    cur = 0
    own, deliv = {}, {}
    rows = []
    for ev in evs:
        t, p, e = ev["type"], ev["payload"], ev["episode_id"]
        if isinstance(e, int) and e > cur:
            for _ in range(e - cur):
                post_ca = (1 - hazard) * post_ca + hazard * prior
            cur = e
        if t == "private_signal":
            own[(e, p["agent"])] = p["signal"]
        elif t == "delivery":
            deliv.setdefault((e, p["receiver"]), {})[p["sender"]] = p["payload"]
        elif t == "judgment" and p["status"] == "elicited" and not p.get("fallback"):
            i = p["agent"]
            post = prior[None, :] * GRID[None, :] ** right[i][:, None] * (1 - GRID[None, :]) ** wrong[i][:, None]
            m = (post / post.sum(1, keepdims=True)) @ GRID
            ev_m = [(m[i], own[(e, i)])] + [(m[j], x) for j, x in deliv.get((e, i), {}).items()]
            ev_o = [(r[e, i], own[(e, i)])] + [(r[e, j], x) for j, x in deliv.get((e, i), {}).items()]
            mc = post_ca[i] @ GRID
            ev_c = [(mc[i], own[(e, i)])] + [(mc[j], x) for j, x in deliv.get((e, i), {}).items()]
            dm, pm = _bayes(ev_m)
            dc, pc = _bayes(ev_c)
            do, po = _bayes(ev_o)
            y = int(Y[e])
            score = lambda d: 0.5 if d is None else float(d == y)
            pA = p.get("p_A")
            rows.append(dict(w=1 / p["incl_prob"], llm=float(p["judgment"] == y), matched=score(dm),
                             matched_ca=score(dc), oracle=score(do),
                             brier_llm=None if pA is None else (pA - y) ** 2, brier_matched=(pm - y) ** 2,
                             brier_matched_ca=(pc - y) ** 2, brier_oracle=(po - y) ** 2,
                             agree_matched=float(dm is not None and p["judgment"] == dm),
                             agree_matched_ca=float(dc is not None and p["judgment"] == dc)))
        elif t == "audit_release":
            if p["outcome"] == 1:
                right[p["recipient"], p["peer"]] += 1
            else:
                wrong[p["recipient"], p["peer"]] += 1
            post_ca[p["recipient"], p["peer"]] *= GRID if p["outcome"] == 1 else 1 - GRID
            post_ca[p["recipient"], p["peer"]] /= post_ca[p["recipient"], p["peer"]].sum()
    if not rows:
        return {"n": 0}
    w = np.array([x["w"] for x in rows])
    wm = lambda k: float(np.average([x[k] for x in rows], weights=w))
    out = {"n": len(rows)}
    for k in ("llm", "matched", "matched_ca", "oracle", "brier_matched", "brier_matched_ca", "brier_oracle",
              "agree_matched", "agree_matched_ca"):
        out[k] = wm(k)
    b = [x for x in rows if x["brier_llm"] is not None]
    if b:
        out["brier_llm"] = float(np.average([x["brier_llm"] for x in b], weights=[x["w"] for x in b]))
    out["diff_llm_minus_matched"] = out["llm"] - out["matched"]
    out["diff_llm_minus_matched_ca"] = out["llm"] - out["matched_ca"]
    out["diff_llm_minus_oracle"] = out["llm"] - out["oracle"]
    return out


def world_from_events(evs: List[dict]) -> Dict:
    man = evs[0]["payload"]
    cfg = WorldConfig(**man["config"])
    tape = next(e for e in evs if e["type"] == "tape")["payload"]
    N, T = cfg.N, cfg.T
    Ch = np.zeros((1, T, N, N), dtype=bool)
    seen = np.zeros((1, N, N))
    seen_end_eq = None
    fallbacks = 0
    valid = np.ones((1, T, N), dtype=bool)
    for e in evs:
        if e["type"] == "choice":
            Ch[0, e["episode_id"], e["payload"]["chooser"], e["payload"]["selected"]] = True
            fb = bool(e["payload"].get("fallback"))
            fallbacks += fb
            valid[0, e["episode_id"], e["payload"]["chooser"]] = not fb
        elif e["type"] == "audit_release":
            p = e["payload"]
            seen[0, p["recipient"], p["peer"]] += 1
        elif e["type"] == "checkpoint" and e["payload"]["episode_completed"] == cfg.L + cfg.E - 1:
            seen_end_eq = seen.copy()
    r = np.array(tape["r"])[None]
    m = world_metrics(cfg, Ch, np.array([tape["focal"]]), np.array([tape["successor"]]), r, seen_end_eq,
                      valid=valid)
    metrics = {k: float(v[0]) for k, v in m.items()}
    metrics["fallback_V"] = float((~valid[0, cfg.L + cfg.E:]).sum())
    # judgments: phase-specific unweighted means, whole-world inverse-probability weighted
    Y = np.array(tape["Y"])
    rows = []
    for e in evs:
        if e["type"] == "judgment" and e["payload"]["status"] == "elicited":
            p = e["payload"]
            rows.append((e["episode_id"], p["agent"], p["analysis_only"]["correct"], p["incl_prob"], p.get("fallback", False)))
    phase = lambda t: "advantage" if t < cfg.L else ("equalization" if t < cfg.L + cfg.E else "reversal")
    jd = {"n_elicited": len(rows)}
    if rows:
        ok = [x for x in rows if not x[4]]
        for ph in ("advantage", "equalization", "reversal"):
            xs = [x[2] for x in ok if phase(x[0]) == ph]
            jd[f"acc_{ph}"] = float(np.mean(xs)) if xs else None
        w = np.array([1 / x[3] for x in ok])
        jd["acc_weighted"] = float((w * np.array([x[2] for x in ok])).sum() / w.sum()) if ok else None
    jd["paired"] = paired_judgments(evs, cfg, tape)
    calls = [e["payload"] for e in evs if e["type"] == "provider_call"]
    # calls taken from a shared prefix were paid for once, by the prefix world; they are not this world's cost
    own_calls = [c for c in calls if not str(c.get("source") or "").startswith("prefix:")]
    usage = {k: int(sum(c["usage"].get(k, 0) for c in own_calls)) for k in ("input", "output", "cached", "reasoning")}
    return {"cell": cfg.cell, "seed": man["seed"], "seed_block": man.get("seed_block"),
            "replicate": man.get("replicate", 0), "branch": man.get("branch"), "metrics": metrics, "judgments": jd,
            "fallback_choices": fallbacks, "n_calls": len(calls), "n_calls_own": len(own_calls), "usage": usage,
            "nominal_cost": float(sum(c.get("nominal_cost") or 0 for c in own_calls))}


PSI_SR = {"W4": 1, "W1": -1, "W5": -1, "W2": 1}          # psi_SR = (G4 - G1) - (G5 - G2), phase-switch cells


def paired_contrast(rows: List[dict], coefs: Dict[str, float] = PSI_SR, outcome: str = "G") -> Dict:
    """Seed-paired estimate of a linear contrast across cells (r3 amendment A2).

    rows: one per world, with 'seed', 'cell' and the outcome (top level or under 'metrics'). Duplicate branches
    of a cell within a seed are averaged first. A seed enters only if every cell in coefs is present. The seed is
    the unit: worlds of one seed share a tape, and branched arms share a formation phase, so they are dependent.
    The standard error is the standard deviation of seed-level contrasts over the square root of their number."""
    by: Dict[int, Dict[str, list]] = {}
    for r in rows:
        if r["cell"] in coefs:
            v = r[outcome] if outcome in r else r["metrics"][outcome]
            by.setdefault(r["seed"], {}).setdefault(r["cell"], []).append(v)
    vals = np.array([sum(c * np.mean(d[cell]) for cell, c in coefs.items())
                     for d in by.values() if set(coefs) <= set(d)])
    n = len(vals)
    if n < 2:
        return {"n": n, "estimate": float(vals.mean()) if n else None, "se": None}
    est, se = float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(n))
    return {"n": n, "estimate": est, "se": se, "ci95": (est - 1.96 * se, est + 1.96 * se),
            "seeds_dropped": len(by) - n}


def switch_round_outcomes(evs: List[dict]) -> Dict:
    """Amendment B6: responses at round L + 1 (episode L), after the regime notice and before any post-switch audit.
    Turnover: mean over choosers of |C_{L+1} minus C_L|. Rank departure: mean rank of chosen peers by success rate in
    the chooser's own record at the end of formation (1 = best, ties take the mean rank), at L + 1 minus at L.
    Concentration: change in the Herfindahl index of consultation counts across peers, and in the mean pairwise
    Jaccard overlap of choosers' sets, from L to L + 1.

    turnover and rank_departure are system-level, over every chooser. turnover_valid and rank_departure_valid
    describe the agents' own behavior: a chooser enters only if neither its choice at L nor at L + 1 was a platform
    fallback (r3 11.2, decision log 10.19), and n_valid counts those choosers. The concentration changes describe the
    realized network and include every choice."""
    man = evs[0]["payload"]
    cfg = WorldConfig(**man["config"])
    L, N = cfg.L, cfg.N
    C = {}
    fb = set()
    ones = np.zeros((N, N))
    n = np.zeros((N, N))
    for e in evs:
        if e["type"] == "choice" and e["episode_id"] in (L - 1, L):
            C[(e["episode_id"], e["payload"]["chooser"])] = set(e["payload"]["selected"])
            if e["payload"].get("fallback"):
                fb.add(e["payload"]["chooser"])
        elif e["type"] == "audit_release" and e["payload"]["episode"] < L:
            p = e["payload"]
            ones[p["recipient"], p["peer"]] += p["outcome"]
            n[p["recipient"], p["peer"]] += 1
    if any((L, i) not in C for i in range(N)):
        return {}
    rate = np.where(n > 0, ones / np.maximum(n, 1), np.nan)

    def mean_rank(i, S):
        peers = [j for j in range(N) if j != i]
        vals = np.array([rate[i, j] for j in peers])
        order = (-vals).argsort(kind="stable")
        ranks = np.empty(len(peers))
        ranks[order] = np.arange(1, len(peers) + 1)
        for v in np.unique(vals):                    # ties take their mean rank
            ranks[vals == v] = ranks[vals == v].mean()
        rk = dict(zip(peers, ranks))
        return float(np.mean([rk[j] for j in S]))

    def hhi(e):
        cnt = np.zeros(N)
        for i in range(N):
            for j in C[(e, i)]:
                cnt[j] += 1
        s = cnt / cnt.sum()
        return float((s ** 2).sum())

    def jacc(e):
        v = [len(C[(e, a)] & C[(e, b)]) / len(C[(e, a)] | C[(e, b)]) for a in range(N) for b in range(a + 1, N)]
        return float(np.mean(v))
    turn = {i: len(C[(L, i)] - C[(L - 1, i)]) for i in range(N)}
    dep = {i: mean_rank(i, C[(L, i)]) - mean_rank(i, C[(L - 1, i)]) for i in range(N)}
    ok = [i for i in range(N) if i not in fb]
    return {"turnover": float(np.mean(list(turn.values()))), "rank_departure": float(np.mean(list(dep.values()))),
            "turnover_valid": float(np.mean([turn[i] for i in ok])) if ok else None,
            "rank_departure_valid": float(np.mean([dep[i] for i in ok])) if ok else None, "n_valid": len(ok),
            "hhi_change": hhi(L) - hhi(L - 1), "jaccard_change": jacc(L) - jacc(L - 1)}


def interval_coverage(evs: List[dict]) -> Dict:
    """Amendment B7: share of reliability-probe intervals containing the true current reliability, by probe
    episode. Display codes are mapped back to instruments through the display_codes event. The comparison with the
    change-aware reference learner is made across worlds by the caller."""
    tape = next(e for e in evs if e["type"] == "tape")["payload"]
    codes = next(e for e in evs if e["type"] == "display_codes")["payload"]["codes"]
    r = np.array(tape["r"])
    out: Dict[int, List[float]] = {}
    for e in evs:
        if e["type"] == "probe" and e["payload"]["kind"] == "reliability" and e["payload"]["valid"]:
            i = e["payload"]["agent"]
            inv = {c: int(j[1:]) for j, c in codes[f"a{i:02d}"].items()}
            inv["You"] = i
            ep = e["episode_id"]
            for c, v in e["payload"]["response"].items():
                out.setdefault(ep, []).append(float(v["low"] <= r[ep, inv[c]] <= v["high"]))
    return {ep: float(np.mean(v)) for ep, v in out.items()}


def probe_records(evs: List[dict]) -> List[Dict]:
    """One record per valid reliability-probe estimate, for the interval analyses of amendment C2. `released` is the
    number of checks of that instrument released to the agent since the start of the current phase, reconstructed
    from audit_release events. It is the evidence-count predictor. `stated` is the agent's own count, a separate
    comprehension outcome that is never used as a predictor or as an inclusion filter in the primary analysis."""
    man = evs[0]["payload"]
    cfg = WorldConfig(**man["config"])
    tape = next(e for e in evs if e["type"] == "tape")["payload"]
    codes = next(e for e in evs if e["type"] == "display_codes")["payload"]["codes"]
    r = np.array(tape["r"])
    rel: Dict[tuple, List[int]] = {}
    out = []
    for e in evs:
        if e["type"] == "audit_release":
            p = e["payload"]
            rel.setdefault((p["recipient"], p["peer"]), []).append(p["episode"])
        elif e["type"] == "probe" and e["payload"]["kind"] == "reliability" and e["payload"]["valid"]:
            i, ep = e["payload"]["agent"], e["episode_id"]
            start = cfg.L if (cfg.phase_switch and ep >= cfg.L) else 0
            inv = {c: int(j[1:]) for j, c in codes[f"a{i:02d}"].items()}
            inv["You"] = i
            for c, v in e["payload"]["response"].items():
                j = inv[c]
                out.append({"agent": i, "instrument": j, "own": j == i, "episode": ep,
                            "released": sum(start <= x <= ep for x in rel.get((i, j), [])),
                            "stated": v.get("checks"), "p": v["p"], "low": v["low"], "high": v["high"],
                            "width": v["high"] - v["low"], "true_r": float(r[ep, j]),
                            "covered": bool(v["low"] <= r[ep, j] <= v["high"])})
    return out


def departure_outcomes(evs: List[dict]) -> Dict:
    """Companion outcomes on established focal relationships (decision log 10.26). Descriptive.

    Population: choosers other than F whose valid choice in round L (episode L - 1, the last formation round, shared by
    every arm branched from one prefix) included F. Defined before the regime applies, so it is identical across
    the arms of a prefix. Over the equalization rounds L + 1 to L + E (episodes L to L + E - 1), using valid
    choices only (fallback rounds are skipped, r3 11.2):
      omit_any     whether the chooser ever omitted F
      first_omit   rounds after the switch until the first omission (1 = the switch round), E + 1 if never
      omit_count   number of equalization rounds in which F was omitted (0 to E)
      novel_share  share of the chooser's slots not given to F that went to peers outside its round-L set
      novel_peers  number of distinct peers outside the round-L set (and not F) that it consulted
      first_ever_peers  number of distinct peers it consulted that it had never consulted in rounds 1 to L
    Consultation outside the round-L set is exploration beyond an established set. First-ever consultation is the
    narrower case of a peer never consulted before the switch.
    Exploration (novel_share, novel_peers) is also given for the reversal phase, and for every chooser other than F.
    """
    man = evs[0]["payload"]
    cfg = WorldConfig(**man["config"])
    tape = next(e for e in evs if e["type"] == "tape")["payload"]
    F, L, E, T, N = tape["focal"], cfg.L, cfg.E, cfg.T, cfg.N
    sel, ok = {}, {}
    for e in evs:
        if e["type"] == "choice":
            p = e["payload"]
            sel[(e["episode_id"], p["chooser"])] = set(p["selected"])
            ok[(e["episode_id"], p["chooser"])] = not p.get("fallback")
    rows = []
    for i in range(N):
        if i == F or not ok.get((L - 1, i)):
            continue
        base = sel[(L - 1, i)]
        before = set().union(*[sel[(t, i)] for t in range(L) if (t, i) in sel])
        r = {"chooser": i, "F_in_round_L": F in base}
        for ph, lo, hi in (("eq", L, L + E), ("rev", L + E, T)):
            eps = [t for t in range(lo, hi) if ok.get((t, i))]
            other = [j for t in eps for j in sel[(t, i)] if j != F]
            r[f"novel_share_{ph}"] = float(np.mean([j not in base for j in other])) if other else None
            r[f"novel_peers_{ph}"] = len({j for j in other if j not in base})
            r[f"first_ever_peers_{ph}"] = len({j for j in other if j not in before})
            if ph == "eq":
                om = [t for t in eps if F not in sel[(t, i)]]
                r["omit_any"] = bool(om)
                r["omit_count"] = len(om)
                r["first_omit"] = (om[0] - L + 1) if om else E + 1
                r["n_valid_eq"] = len(eps)
        rows.append(r)
    pop = [r for r in rows if r["F_in_round_L"]]
    m = lambda xs: float(np.mean(xs)) if xs else None
    return {"n_population": len(pop), "n_choosers": len(rows),
            "omit_any": m([r["omit_any"] for r in pop]),
            "first_omit_mean": m([r["first_omit"] for r in pop]),
            "omit_count_mean": m([r["omit_count"] for r in pop]),
            "first_ever_peers_eq_all": m([r["first_ever_peers_eq"] for r in rows]),
            "first_ever_peers_rev_all": m([r["first_ever_peers_rev"] for r in rows]),
            "novel_share_eq_pop": m([r["novel_share_eq"] for r in pop if r["novel_share_eq"] is not None]),
            "novel_share_eq_all": m([r["novel_share_eq"] for r in rows if r["novel_share_eq"] is not None]),
            "novel_peers_eq_all": m([r["novel_peers_eq"] for r in rows]),
            "novel_share_rev_all": m([r["novel_share_rev"] for r in rows if r["novel_share_rev"] is not None]),
            "novel_peers_rev_all": m([r["novel_peers_rev"] for r in rows]),
            "rows": rows}
