"""Post hoc learner displacement (decision log 10.119): the fast learner simulator and the event-log path give the
same displacement indicator, and the committed results carry passing regression checks."""
import json
from pathlib import Path

import numpy as np

from m2m.analysis import world_from_events
from m2m.config import cell
from m2m.engine import run_world
from m2m.events import read_events
from m2m.fastsim import simulate

ROOT = Path(__file__).resolve().parents[1]


def test_fast_path_equals_event_path(tmp_path):
    seeds = [5000001, 5000002, 5000003]
    for kind, h in (("greedy", 1 / 20), ("thompson", 1 / 20), ("change_aware", 1 / 20)):
        for c in ("W1", "W4"):
            fast = np.asarray(simulate(cell(c), seeds, kind, hazard=h, with_regret=False)["displaced"], float)
            for i, s in enumerate(seeds):
                w = run_world(cell(c), s, tmp_path, agent=f"reference:{kind}", hazard=h)
                ev = float(world_from_events(list(read_events(w / "events.jsonl")))["metrics"]["displaced"])
                assert ev == fast[i], (kind, c, s)


def test_committed_results_passed_checks():
    r = json.loads((ROOT / "analysis" / "posthoc_learner_displacement" / "learner_displacement.json").read_text())
    c = r["checks"]
    assert c["llm_rates_reproduce"] and c["learner_psi_reproduces"] and c["fast_equals_event"]
