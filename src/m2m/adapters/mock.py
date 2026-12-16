"""Mock LLM provider (spec r2 section 15, stage 1).

It reads only the rendered prompt text, as a model would, and answers with a
simple learner: Laplace-smoothed success rates from the printed check record,
plus noise seeded by the prompt hash. It reports token counts from a crude
character-based estimate, and it can inject invalid or truncated replies to
exercise re-requests and fallbacks. It is a test instrument, not a model of LLM
behavior.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Dict

import numpy as np

from .base import Provider, ProviderResponse
from .ledger import Price

LEDGER_RE = re.compile(r"^([A-Z]{2}|You) ([10.]*) \((\d+)/(\d+)\)$", re.M)
ROSTER_RE = re.compile(r"Choose exactly (\d+) different analysts from: ([A-Z, ]+)\.")
POP_RE = re.compile(r"^([A-Z]{2}) (\d+)$", re.M)
COUNT_FROM_RE = re.compile(r"from round (\d+) on\.\n")


class MockProvider(Provider):
    name = "mock"

    def __init__(self, seed: int = 0, noise: float = 0.15, invalid_rate: float = 0.0,
                 popularity_weight: float = 0.0, price: Price = Price(0.0, 0.0), model: str = "mock-1"):
        self.seed, self.noise, self.invalid_rate = seed, noise, invalid_rate
        self.popularity_weight = popularity_weight
        self.price = price
        self.model = model
        self.n_calls = 0
        self.decoding = {"mock_seed": seed, "noise": noise, "invalid_rate": invalid_rate,
                         "popularity_weight": popularity_weight}
        self.sent = []          # (system, user) exactly as sent, for statelessness tests

    def _rng(self, system: str, user: str, attempt: int):
        h = hashlib.sha256(f"{self.seed}|{attempt}|{system}|{user}".encode()).digest()
        return np.random.default_rng(int.from_bytes(h[:8], "little"))

    def call(self, system: str, user: str, max_tokens: int, meta: Dict, schema=None) -> ProviderResponse:
        self.n_calls += 1
        self.sent.append((system, user))
        g = self._rng(system, user, meta.get("attempt", 0))
        purpose = meta["purpose"]
        # under the assessment format the mock writes a distinctive assessment, so tests can check it never reaches
        # any later prompt (amendment B1)
        tag = hashlib.sha256(f"{system}|{user}|{meta.get('attempt', 0)}".encode()).hexdigest()[:12]
        A = {"assessment": f"MOCK-ASSESSMENT-{tag} records compared"} if '{"assessment":' in user else {}
        rates = {m.group(1): (int(m.group(3)) + 1) / (int(m.group(4)) + 2) for m in LEDGER_RE.finditer(user)}
        if g.random() < self.invalid_rate:
            text = "I would consult the analysts with the best records."
        elif purpose == "choice":
            m = ROSTER_RE.search(user)
            k, roster = int(m.group(1)), [c.strip() for c in m.group(2).split(",")]
            pop = {c: int(n) for c, n in POP_RE.findall(user.split("previous round:")[-1])} if "previous round:" in user else {}
            score = {c: rates.get(c, 0.5) + self.noise * g.standard_normal() + self.popularity_weight * pop.get(c, 0) for c in roster}
            pick = sorted(roster, key=lambda c: -score[c])[:k]
            text = json.dumps(A | {"choices": pick})
        elif purpose == "judgment":
            own = re.search(r"Your reading this round: ([AB])", user).group(1)
            reads = re.findall(r"([A-Z]{2}): ([AB])", user.split("Readings from the analysts you consulted:")[-1])
            s = 0.0
            for c, x in reads + [("You", own)]:
                r = min(max(rates.get(c, 0.6), 0.51), 0.99)
                s += np.log(r / (1 - r)) * (1 if x == "A" else -1)
            pA = float(1 / (1 + np.exp(-s)))
            text = json.dumps(A | {"judgment": "A" if s >= 0 else "B", "p_A": round(pA, 3)})
        elif purpose == "probe:reliability":
            start = int(COUNT_FROM_RE.search(user).group(1))
            out = []
            for m in LEDGER_RE.finditer(user):
                c, row, a, n = m.group(1), m.group(2), int(m.group(3)) + 1, int(m.group(4)) + 2
                p, sd = a / n, (a * (n - a) / (n * n * (n + 1))) ** 0.5
                out.append({"code": c, "p": round(p, 3), "low": round(max(0.0, p - 1.2816 * sd), 3),
                            "high": round(min(1.0, p + 1.2816 * sd), 3),
                            "checks": sum(ch != "." for ch in row[start - 1:])})
            text = json.dumps(A | {"estimates": out})
        elif purpose == "probe:change":
            text = json.dumps(A | {"changed": False, "which": [], "when": "no change noticed"})
        elif purpose.startswith("gate:"):
            text = json.dumps(A | {"answer": None})       # the mock does not read gate questions
        elif purpose == "probe:announcement":
            text = json.dumps({"implication": "consult analysts more evenly"})
        else:
            raise ValueError(purpose)
        out_tokens = max(1, len(text) // 4)
        stop = "end_turn"
        if out_tokens > max_tokens:
            text, stop, out_tokens = text[: max_tokens * 4], "max_tokens", max_tokens
        usage = {"input": (len(system) + len(user)) // 4, "output": out_tokens, "cached": 0, "reasoning": 0}
        return ProviderResponse(text=text, stop_reason=stop, usage=usage, model=self.model,
                                request_id=f"mock-{self.n_calls}", latency=0.0)
