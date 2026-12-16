"""Named random streams derived from a world seed (spec r2 section 3.4).

Each stream depends only on the world seed and its name, so adding or removing
draws in one stream never shifts another.
"""
from __future__ import annotations

import zlib

import numpy as np

STREAMS = (
    "states", "signals", "audits_shared", "audits_specific", "masks", "extra",
    "roles", "codes", "display_order", "roster_order", "policy", "policy_ts",
    "policy_judgment", "diagnostics", "mock_provider",
)


def stream(seed: int, name: str) -> np.random.Generator:
    if name not in STREAMS:
        raise KeyError(f"unknown stream {name}")
    return np.random.default_rng(np.random.SeedSequence([int(seed), zlib.crc32(name.encode())]))
