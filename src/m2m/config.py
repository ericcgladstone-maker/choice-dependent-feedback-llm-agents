"""World and cell configuration (spec r2 sections 3, 5, 6)."""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field, replace
from typing import Dict, Optional


@dataclass(frozen=True)
class WorldConfig:
    # population and task
    N: int = 12
    k: int = 3
    r0: float = 0.70
    d_adv: float = 0.25           # selected point, second mapping (r3 section 3.2)
    d_rev: float = 0.15
    L: int = 8
    E: int = 12
    P: int = 16
    # treatments
    history: str = "A"            # "A" advantage, "P" placebo
    regime: str = "S"             # "S" selective, "R" random fixed volume, "F" full
    regime_adv: Optional[str] = None   # regime during the advantage phase; None = same as regime (inception design)
    audit_mode: str = "shared"    # "shared" or "specific"
    reversal: bool = True
    announce: bool = False
    popularity: bool = False
    extra_m: int = 0
    extra_mode: str = "random"    # "random" or "targeted"
    focal_drop: float = 0.0       # robustness variant: F falls to r0 - focal_drop at reversal
    # diagnostics
    diag: str = "sampled"         # "sampled", "full", "none"
    reply_format: str = "assessment"  # amendment B1: "assessment" (primary) or "plain" (sensitivity)
    # tally beside each check-record row (decision log 10.27): "session" (primary), one successes/checks tally over
    # all rounds shown, or "phase" (sensitivity), one tally per feedback phase, split at the switch round
    tally_format: str = "session"
    judg_per_phase: int = 8
    # bookkeeping
    cell: str = "custom"

    @property
    def T(self) -> int:
        return self.L + self.E + self.P

    @property
    def phase_switch(self) -> bool:
        """Phase-switch design: a common advantage phase under regime_adv, then the cell's regime.
        The rule for rounds L + 1 on is disclosed only by a notice before round L + 1 (r3 amendment A1)."""
        return self.regime_adv is not None

    def validate(self) -> None:
        assert self.history in ("A", "P")
        assert self.regime in ("S", "R", "F")
        assert self.regime_adv in (None, "S", "R", "F")
        assert self.audit_mode in ("shared", "specific")
        assert self.extra_mode in ("random", "targeted")
        assert self.diag in ("sampled", "full", "none")
        assert self.tally_format in ("session", "phase")
        if self.tally_format == "phase" and not self.phase_switch:
            raise ValueError("the phase tally is defined for the phase-switch design")
        assert 1 <= self.k < self.N - 1 or (self.k == self.N - 1)
        assert self.N >= 3
        for r in self.reliability_levels():
            if not (0.55 - 1e-9 <= r <= 0.95 + 1e-9):
                raise ValueError(f"reliability {r} outside [0.55, 0.95] (spec 3.1)")
        if (self.regime != "S" or self.regime_adv not in (None, "S")) and self.extra_m:
            raise ValueError("extra feedback is defined on the selective regime only")

    def regime_at(self, e: int) -> str:
        """Feedback regime in force for episode e (0-based)."""
        if self.regime_adv is not None and e < self.L:
            return self.regime_adv
        return self.regime

    def reliability_levels(self):
        out = {self.r0, self.r0 + self.d_adv if self.history == "A" else self.r0}
        if self.reversal:
            out.add(self.r0 + self.d_rev)
        if self.focal_drop:
            out.add(self.r0 - self.focal_drop)
        return out

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        # the primary format is omitted, so configurations, hashes and fingerprints of worlds run before the field
        # existed are unchanged
        if d["tally_format"] == "session":
            del d["tally_format"]
        return d

    def hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:16]


BASE = WorldConfig()

# Program B cells (spec r2 section 6) plus mapping-only controls.
CELLS: Dict[str, dict] = {
    "C1": dict(history="P", regime="S"),
    "C2": dict(history="P", regime="R"),
    "C3": dict(history="P", regime="F"),
    "C4": dict(history="A", regime="S"),
    "C5": dict(history="A", regime="R"),
    "C6": dict(history="A", regime="F"),
    "C1n": dict(history="P", regime="S", reversal=False),
    "C4n": dict(history="A", regime="S", reversal=False),
    "A1": dict(history="P", regime="S", announce=True),
    "A4": dict(history="A", regime="S", announce=True),
    "I1": dict(history="P", regime="S", audit_mode="specific"),
    "I4": dict(history="A", regime="S", audit_mode="specific"),
    "P4S": dict(history="A", regime="S", popularity=True),
    "P4F": dict(history="A", regime="F", popularity=True),
    # mapping-only controls
    "C2n": dict(history="P", regime="R", reversal=False),
    "C3n": dict(history="P", regime="F", reversal=False),
    "C5n": dict(history="A", regime="R", reversal=False),
    "C6n": dict(history="A", regime="F", reversal=False),
    "I2": dict(history="P", regime="R", audit_mode="specific"),
    "I3": dict(history="P", regime="F", audit_mode="specific"),
    "I5": dict(history="A", regime="R", audit_mode="specific"),
    "I6": dict(history="A", regime="F", audit_mode="specific"),
}


def cell(name: str, base: Optional[WorldConfig] = None, **overrides) -> WorldConfig:
    """C, A, I and P cells use the inception design. A leading W gives the phase-switch
    version (spec r3): common full shared feedback in the advantage phase, the cell's
    regime from equalization on. W4 is C4 switched, WA4 is A4 switched, W1n is C1n switched."""
    base = base or BASE
    if name.startswith("W"):
        rest = name[1:]
        src = ("C" + rest) if rest[0].isdigit() else rest
        cfg = replace(base, cell=name, **CELLS[src], regime_adv="F")
        cfg = replace(cfg, **overrides)
        cfg.validate()
        return cfg
    cfg = replace(base, cell=name, **CELLS[name], **overrides)
    cfg.validate()
    return cfg
