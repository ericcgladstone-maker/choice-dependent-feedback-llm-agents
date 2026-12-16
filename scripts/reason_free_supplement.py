"""Reasons-omitted outcomes at interim review 1, computed with the analysis script's own functions (decision log 10.37).

The look-20 output (analysis/evaluation/haiku_look20.json) was produced before the departure and exploration contrasts
of protocol 8a were added to evaluation_analysis.py, and it is kept unchanged. This computes every reason_free_*
contrast over worlds with seed at most MAX_SEED, so that worlds completed after the review do not enter. reason_free_G
must reproduce the look-20 value exactly.
Usage: PYTHONPATH=src python3 scripts/reason_free_supplement.py STUDY_DIR OUT_JSON MAX_SEED
"""
import importlib.util
import json
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("ea", Path(__file__).resolve().parent / "evaluation_analysis.py")
ea = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ea)

if __name__ == "__main__":
    study, out, max_seed = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    rows = [r for r in ea.load(study) if r["seed"] <= max_seed]
    res = {"max_seed": max_seed, "n_worlds": len(rows),
           "modules": {k: ea.interval(k, ea.seed_values(rows, *v)) for k, v in ea.MODULES.items()
                       if k.startswith("reason_free_")}}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v["n"], round(v["estimate"], 4)) for k, v in res["modules"].items()}))
