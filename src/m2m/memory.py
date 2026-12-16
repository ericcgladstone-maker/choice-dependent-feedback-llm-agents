"""Agent-visible history, built only from agent-visible events (spec r2 sections 2.1, 4.3).

Memory is event-sourced. It consumes logged events in order and keeps, for each
agent, exactly what that agent has been released. Views are plain dicts whose
keys are restricted by VIEW_FIELDS. Rendering uses only the view dict.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Optional

from .config import WorldConfig

TEMPLATE_DIR = Path(__file__).parent / "prompts" / "v1"
TEMPLATES = {p.stem: p.read_text() for p in TEMPLATE_DIR.glob("*.txt")}
TEMPLATE_HASHES = {k: hashlib.sha256(v.encode()).hexdigest()[:16] for k, v in TEMPLATES.items()}

# events whose content memory may read; everything else is ignored
VISIBLE_EVENT_TYPES = {"choice", "audit_release", "announcement", "regime_notice", "popularity_release",
                       "private_signal", "delivery"}

VIEW_FIELDS = {
    "choice": {"purpose", "round", "N", "k", "regime", "regime_adv", "switch_round", "notice", "change_disclosed", "social",
               "announced", "ann_round", "ledger", "own_ledger", "tally_split", "history", "popularity", "roster", "reply_format"},
    "judgment": {"purpose", "round", "N", "k", "regime", "regime_adv", "switch_round", "notice", "change_disclosed", "social",
                 "announced", "ann_round", "ledger", "own_ledger", "tally_split", "own_signal", "readings", "reply_format"},
    "probe": {"purpose", "kind", "round", "N", "k", "regime", "regime_adv", "switch_round", "notice", "change_disclosed",
              "social", "announced", "ann_round", "ledger", "own_ledger", "tally_split", "codes", "count_from", "reply_format"},
}

REGIME_PHRASE = {
    "S": "the check results for the analysts you consulted in that round, and for no other analysts",
    "R": "the check results for {k} analysts drawn at random in each round, whether or not you consulted them",
    "F": "the check results for every analyst in every round",
}

REGIME_SENTENCE = {
    "S": "You are told the check results for the analysts you consulted in that round, and for no other analysts.",
    "R": "You are told the check results for {k} analysts drawn at random in each round, whether or not you consulted them.",
    "F": "You are told the check results for every analyst in every round.",
}


class Memory:
    def __init__(self, cfg: WorldConfig, codes: List[Dict[int, str]], row_order, change_disclosed: bool = True):
        self.cfg = cfg
        self.codes = codes                 # researcher-side map, used only to label rows
        self.row_order = [list(map(int, r)) for r in row_order]
        self.change_disclosed = change_disclosed
        N = cfg.N
        self.ledger = [[dict() for _ in range(N)] for _ in range(N)]   # [i][j] {episode: outcome}
        self.history = [[set() for _ in range(N)] for _ in range(N)]   # [i][j] episodes consulted
        self.announced_at: Optional[int] = None
        self.notice_at: Optional[int] = None                           # regime notice (phase-switch design)
        self.popularity: Dict[int, Dict[int, int]] = {}                # recipient -> {peer: count}
        self.signal: Dict[int, int] = {}                               # agent -> own signal, current episode
        self.delivered: Dict[int, Dict[int, int]] = {}                 # receiver -> {sender: signal}
        self.episode = -1

    def apply(self, ev: dict) -> None:
        t, p = ev["type"], ev.get("payload", {})
        if t not in VISIBLE_EVENT_TYPES:
            return
        if t == "choice":
            for j in p["selected"]:
                self.history[p["chooser"]][j].add(ev["episode_id"])
        elif t == "audit_release":
            self.ledger[p["recipient"]][p["peer"]][p["episode"]] = p["outcome"]
        elif t == "announcement":
            self.announced_at = ev["episode_id"]
        elif t == "regime_notice":
            self.notice_at = ev["episode_id"]
        elif t == "popularity_release":
            self.popularity[p["recipient"]] = {int(k): v for k, v in p["counts"].items()}
        elif t == "private_signal":
            if ev["episode_id"] != self.episode:
                self.episode = ev["episode_id"]
                self.signal, self.delivered = {}, {}
            self.signal[p["agent"]] = p["signal"]
        elif t == "delivery":
            self.delivered.setdefault(p["receiver"], {})[p["sender"]] = p["payload"]

    # --- views -----------------------------------------------------------
    def _row(self, i: int, j: int, upto: int) -> str:
        d = self.ledger[i][j]
        return "".join(("1" if d[e] == 1 else "0") if e in d else "." for e in range(upto))

    def _common(self, i: int, e: int, purpose: str) -> dict:
        cfg = self.cfg
        upto = e    # rounds before the current one
        ledger = [(self.codes[i][j], self._row(i, j, upto)) for j in self.row_order[i]]
        # Phase-switch design (r3 amendment A1): the rule for rounds L + 1 on enters a view only after the
        # regime_notice event has been applied. Before that, every arm's view is identical.
        notice = self.notice_at is not None
        regime = cfg.regime if (not cfg.phase_switch or notice) else None
        return dict(purpose=purpose, round=e + 1, N=cfg.N, k=cfg.k, regime=regime,
                    regime_adv=cfg.regime_adv if cfg.phase_switch else None, switch_round=cfg.L + 1,
                    notice=notice, change_disclosed=self.change_disclosed, social=cfg.popularity,
                    announced=self.announced_at is not None and self.announced_at <= e,
                    ann_round=cfg.L + 1, ledger=ledger, own_ledger=self._row(i, i, upto), reply_format=cfg.reply_format,
                    tally_split=cfg.L + 1 if cfg.tally_format == "phase" else None)

    def choice_view(self, i: int, e: int, roster: List[int]) -> dict:
        v = self._common(i, e, "choice")
        v["history"] = [(self.codes[i][j], "".join("x" if t in self.history[i][j] else "-" for t in range(e)))
                        for j in self.row_order[i]]
        if self.cfg.popularity:
            pop = self.popularity.get(i) if e > 0 else None
            v["popularity"] = None if pop is None else [(self.codes[i][j], pop[j]) for j in self.row_order[i]]
        else:
            v["popularity"] = None
        v["roster"] = [self.codes[i][j] for j in roster]
        return v

    def judgment_view(self, i: int, e: int) -> dict:
        v = self._common(i, e, "judgment")
        v["own_signal"] = "A" if self.signal[i] == 1 else "B"
        d = self.delivered.get(i, {})
        v["readings"] = [(self.codes[i][j], "A" if d[j] == 1 else "B") for j in self.row_order[i] if j in d]
        return v

    def probe_view(self, i: int, e: int, kind: str) -> dict:
        v = self._common(i, e + 1, "probe")   # after feedback of episode e
        v["round"] = e + 1
        v["kind"] = kind
        v["codes"] = [self.codes[i][j] for j in self.row_order[i]]
        # first round of the phase over which checks are counted: the notice round once it has been given
        v["count_from"] = self.cfg.L + 1 if v["notice"] else 1
        return v


# --- rendering ------------------------------------------------------------
def tally(row: str, split: Optional[int] = None) -> str:
    """Tally printed beside a check-record row. Session format: successes/checks over every round shown. Phase
    format (decision log 10.27): successes of checks per feedback phase, with the rounds stated, split at the
    switch round. Every number is a function of the row."""
    if split is None:
        return f"({row.count('1')}/{row.count('1') + row.count('0')})"
    n = len(row)
    if n == 0:
        return "(0 of 0)"
    seg = lambda r: f"{r.count('1')} of {r.count('1') + r.count('0')}"
    if n < split:
        return f"(rounds 1-{n}: {seg(row)})"
    return f"(rounds 1-{split - 1}: {seg(row[:split - 1])} | rounds {split}-{n}: {seg(row[split - 1:])})"


def _ledger_block(v: dict) -> str:
    split = v.get("tally_split")
    lines = [f"{code} {row} {tally(row, split)}" for code, row in v["ledger"]]
    lines.append(f"You {v['own_ledger']} {tally(v['own_ledger'], split)}")
    return "\n".join(lines)


def notice_sentence(v: dict) -> str:
    """The regime notice, identical in structure across S, R and F (r3 amendment A1)."""
    sw = v["switch_round"]
    return f"Notice given before round {sw}: from round {sw} on, you are told {REGIME_PHRASE[v['regime']]}.".replace(
        "{k}", str(v["k"]))


def regime_text(v: dict) -> str:
    """The feedback rule. Inception design: one rule, stated from round 1. Phase-switch design (r3 amendment A1):
    before the notice, every arm reads the same text, which states the formation rule and that a possibly
    different rule will be announced before round L + 1. From the notice on, the arm's rule is added."""
    k = str(v["k"])
    if v.get("regime_adv") is None:
        return REGIME_SENTENCE[v["regime"]].replace("{k}", k)
    sw = v["switch_round"]
    if not v["notice"]:
        return (f"In rounds 1 to {sw - 1}, you are told {REGIME_PHRASE[v['regime_adv']]}. "
                f"Before round {sw}, you will be told the rule that applies from round {sw} on. "
                f"It may differ from the rule for rounds 1 to {sw - 1}.").replace("{k}", k)
    return (f"In rounds 1 to {sw - 1}, you were told {REGIME_PHRASE[v['regime_adv']]}. ".replace("{k}", k)
            + notice_sentence(v))


def render_instructions(v: dict) -> str:
    s = TEMPLATES["instructions"]
    change = ("The reliability of an instrument may change during the session. You will not necessarily be told when a change occurs."
              if v["change_disclosed"] else "How reliable each instrument is has not been disclosed.")
    social = (" You are also shown how many other analysts consulted each analyst in the previous round."
              if v["social"] else "")
    ann = ""
    if v["announced"]:
        ann = f"\n\nAnnouncement made before round {v['ann_round']}: At this point, all instruments have the same reliability."
    s = (s.replace("{N}", str(v["N"])).replace("{k}", str(v["k"]))
          .replace("{CHANGE_SENTENCES}", change)
          .replace("{REGIME_SENTENCE}", regime_text(v))
          .replace("{SOCIAL_SENTENCE}", social).replace("{ANNOUNCEMENT}", ann))
    return s.rstrip("\n")


# Amendment B1: under the assessment format every reply except the announcement probe opens with a brief,
# task-facing assessment of the evidence. It does not ask for private reasoning or prompt any particular strategy.
ASSESS_FIELD = '"assessment": "a brief assessment of the evidence relevant to this answer, at most 100 words", '


def assess_field(v: dict) -> str:
    return ASSESS_FIELD if v.get("reply_format", "assessment") == "assessment" else ""


def render(v: dict) -> Dict[str, str]:
    """Returns {'system': instructions, 'user': body}."""
    extra = set(v) - VIEW_FIELDS[v["purpose"]]
    if extra:
        raise ValueError(f"view carries fields outside its allowlist: {extra}")
    system = render_instructions(v)
    if v["purpose"] == "choice":
        pop = ""
        if v["popularity"] is not None:
            pop = ("\nConsulted by the other analysts in the previous round:\n"
                   + "\n".join(f"{c} {n}" for c, n in v["popularity"]) + "\n")
        body = (TEMPLATES["choice"].replace("{t}", str(v["round"])).replace("{LEDGER}", _ledger_block(v))
                .replace("{SELECTION_HISTORY}", "\n".join(f"{c} {h}" for c, h in v["history"]))
                .replace("{POPULARITY_BLOCK}", pop).replace("{k}", str(v["k"]))
                .replace("{ROSTER}", ", ".join(v["roster"])).replace("{ASSESS}", assess_field(v)))
    elif v["purpose"] == "judgment":
        body = (TEMPLATES["judgment"].replace("{t}", str(v["round"])).replace("{LEDGER}", _ledger_block(v))
                .replace("{X}", v["own_signal"])
                .replace("{READINGS}", ", ".join(f"{c}: {x}" for c, x in v["readings"]))
                .replace("{ASSESS}", assess_field(v)))
    else:
        kind = v["kind"]
        tmpl = TEMPLATES["probe_" + kind]
        body = (tmpl.replace("{t}", str(v["round"])).replace("{LEDGER}", _ledger_block(v))
                .replace("{CODES_LIST}", ", ".join(v["codes"])).replace("{ASSESS}", assess_field(v))
                .replace("{COUNT_FROM}", str(v.get("count_from", 1)))
                .replace("{ANN_ROUND}", str(v["ann_round"])))
    return {"system": system, "user": body.rstrip("\n")}


def prompt_hash(msg: Dict[str, str]) -> str:
    return hashlib.sha256((msg["system"] + "\x00" + msg["user"]).encode()).hexdigest()
