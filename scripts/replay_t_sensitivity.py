"""Post hoc sensitivity analysis for the fixed-history replay (SI S3.5), added 2026-12-18 after the main results
in response to a reader review. It adds seed-level t intervals (95%, df = 9) beside the planned percentile-bootstrap
intervals, which are unchanged. Reads analysis/evaluation/replay_analysis.json and writes
analysis/posthoc_reader_review/replay_t_intervals.json. No model calls.

Usage: python3 scripts/replay_t_sensitivity.py  (run from the repository root)
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

SRC = Path("analysis/evaluation/replay_analysis.json")
OUT = Path("analysis/posthoc_reader_review/replay_t_intervals.json")


def t95(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    m = x.mean()
    se = x.std(ddof=1) / np.sqrt(n)
    q = stats.t.ppf(0.975, n - 1)
    return {"n_seeds": n, "estimate": float(m), "t95": [float(m - q * se), float(m + q * se)]}


def main():
    d = json.loads(SRC.read_text())
    bs = d["by_seed"]
    seeds = sorted(bs, key=int)
    out = {"source": str(SRC), "status": "post hoc sensitivity, added after the main results",
           "outcome": "change in the probability of choosing F, segmented minus cumulative rendering",
           "W4_selective_records": t95([bs[s]["W4"]["dF"] for s in seeds]),
           "W5_random_records": t95([bs[s]["W5"]["dF"] for s in seeds]),
           "W5_minus_W4": t95([bs[s]["W5"]["dF"] - bs[s]["W4"]["dF"] for s in seeds]),
           "bootstrap_unchanged": d["presentation_F_phase_minus_session"]}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "bootstrap_unchanged"}, indent=1))


if __name__ == "__main__":
    main()
