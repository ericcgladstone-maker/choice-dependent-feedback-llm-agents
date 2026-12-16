"""Persistent spending ledger with worst-case reservations (spec r2 section 14).

Every paid call reserves its worst-case nominal cost before it is sent. A call is
refused when committed spending plus open reservations would exceed the ceiling.
After the response, the reservation is replaced by the cost of the tokens actually
billed. The ledger is an append-only JSONL file kept off Drive. Reservations left
open by an interrupted process are treated as spent when the ledger is reopened,
because the provider may have billed them.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional


class BudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class Price:
    """Nominal dollars per million tokens."""
    input: float
    output: float
    cached_input: Optional[float] = None
    reasoning: Optional[float] = None    # if None, reasoning tokens are billed at the output price

    def cost(self, usage: Dict[str, int]) -> float:
        inp = usage.get("input", 0)
        cached = usage.get("cached", 0)
        out = usage.get("output", 0)
        reas = usage.get("reasoning", 0)
        c = (inp - cached) * self.input + cached * (self.cached_input if self.cached_input is not None else self.input)
        c += out * self.output + reas * (self.reasoning if self.reasoning is not None else self.output)
        return c / 1e6


_HELD: Dict[str, object] = {}     # ledger path -> lock file held by this process


class SpendLedger:
    def __init__(self, path: Path, ceiling: float, label: str = ""):
        self.path = Path(path)
        self.ceiling = float(ceiling)
        self.label = label
        self._lock = threading.Lock()
        # One process at a time: each process keeps its own running total, so two processes on one ledger could
        # each stay under the ceiling while together exceeding it, and the second would mark the first's open
        # reservations as spent. The lock is held until the process exits.
        # Reopening within the same process (a restart, in tests) reuses the lock this process already holds.
        import fcntl
        self.path.parent.mkdir(parents=True, exist_ok=True)
        key = str(self.path.resolve())
        if key not in _HELD:
            fh = open(key + ".lock", "w")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                fh.close()
                raise BudgetExceeded(f"ledger {self.path} is open in another process") from None
            _HELD[key] = fh
        self.committed = 0.0
        self.open: Dict[str, float] = {}
        self.calls = 0
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["kind"] == "reserve":
                    self.open[r["id"]] = r["amount"]
                elif r["kind"] in ("commit", "release"):
                    self.open.pop(r["id"], None)
                    if r["kind"] == "commit":
                        self.committed += r["amount"]
                        self.calls += 1
                elif r["kind"] == "assume_spent":
                    self.committed += r["amount"]
            stale = dict(self.open)
            self.open = {}
            for rid, amt in stale.items():
                self._append({"kind": "assume_spent", "id": rid, "amount": amt})
                self.committed += amt
        self._append({"kind": "open", "ceiling": self.ceiling, "label": label, "committed": self.committed})

    def _append(self, rec: dict) -> None:
        rec = dict(rec, t=time.time())
        with open(self.path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    @property
    def reserved(self) -> float:
        return sum(self.open.values())

    def remaining(self) -> float:
        return self.ceiling - self.committed - self.reserved

    def reserve(self, amount: float, meta: Optional[dict] = None) -> str:
        with self._lock:
            if self.committed + self.reserved + amount > self.ceiling + 1e-12:
                raise BudgetExceeded(
                    f"ceiling ${self.ceiling:.2f}: committed ${self.committed:.4f}, reserved ${self.reserved:.4f}, request ${amount:.4f}")
            rid = uuid.uuid4().hex
            self.open[rid] = amount
            self._append({"kind": "reserve", "id": rid, "amount": amount, "meta": meta or {}})
            return rid

    def commit(self, rid: str, amount: float, meta: Optional[dict] = None) -> None:
        with self._lock:
            self.open.pop(rid)
            self.committed += amount
            self.calls += 1
            self._append({"kind": "commit", "id": rid, "amount": amount, "meta": meta or {}})

    def release(self, rid: str, reason: str = "") -> None:
        """Only for a call that provably never reached the provider."""
        with self._lock:
            self.open.pop(rid)
            self._append({"kind": "release", "id": rid, "reason": reason})


def worst_case(price: Price, max_input_tokens: int, max_output_tokens: int, reasoning_allowance: int = 0,
               rerequests: int = 1) -> float:
    one = price.cost({"input": max_input_tokens, "output": max_output_tokens, "reasoning": reasoning_allowance})
    return one * (1 + rerequests)
