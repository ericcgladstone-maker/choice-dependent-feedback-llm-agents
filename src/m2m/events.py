"""Append-only JSONL event log with checkpoints and a rolling hash (spec r2 sections 13, 14)."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Iterator, List, Optional

from . import SCHEMA_VERSION


def _default(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, set):
        return sorted(o)
    raise TypeError(type(o))


def dumps(obj) -> str:
    return json.dumps(obj, sort_keys=True, default=_default, separators=(",", ":"))


class EventLog:
    def __init__(self, path: Path, world_id: str):
        self.path = Path(path)
        self.world_id = world_id
        self.clock = 0
        self.rolling = "0" * 64
        self.events: List[dict] = []
        self._fh = open(self.path, "a", encoding="utf-8")
        self.listeners = []

    def write(self, type_: str, payload: dict, episode: Optional[int] = None, wave: int = 0,
              parents: Optional[list] = None) -> dict:
        ev = {
            "event_id": f"{self.world_id}:{self.clock}",
            "schema_version": SCHEMA_VERSION,
            "world_id": self.world_id,
            "episode_id": episode,
            "wave_id": wave,
            "clock": self.clock,
            "ts": time.time(),
            "type": type_,
            "parent_ids": parents or [],
            "payload": payload,
        }
        line = dumps(ev)
        self._fh.write(line + "\n")
        self.rolling = hashlib.sha256((self.rolling + line).encode()).hexdigest()
        self.clock += 1
        self.events.append(ev)
        for f in self.listeners:
            f(ev)
        return ev

    def flush(self) -> None:
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def checkpoint(self, episode: int) -> dict:
        ev = self.write("checkpoint", {"episode_completed": episode, "event_count": self.clock,
                                       "rolling_hash_before": self.rolling}, episode=episode)
        self.flush()
        return ev

    def close(self) -> None:
        self.flush()
        self._fh.close()


def read_events(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def rolling_hash(path: Path) -> str:
    h = "0" * 64
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line:
                h = hashlib.sha256((h + line).encode()).hexdigest()
    return h
