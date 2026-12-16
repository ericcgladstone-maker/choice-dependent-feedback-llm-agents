"""Learner-prior sensitivity wrapper (decision log 10.83): prior checks, event canonicalization, JSON comparison."""
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("prior_sensitivity", Path(__file__).resolve().parents[1] / "scripts" / "prior_sensitivity.py")
ps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ps)


def test_selftest_checks_pass():
    r = ps.selftest()
    a = r["summary_alternative"]
    assert abs(a["grid_mean"] - 0.7005709) < 1e-6 and abs(a["grid_sd"] - 0.1412702) < 1e-6
    assert a["monotone_decreasing"] and abs(a["max_over_min_weight"] - 8.3089) < 1e-3


def test_canonical_drops_only_volatile_fields():
    ev = {"type": "world_manifest", "ts": 1.0, "payload": {"code_commit": "x", "seed": 1}}
    assert ps.canonical(ev) == {"type": "world_manifest", "payload": {"seed": 1}}
    ev2 = {"type": "choice", "ts": 2.0, "payload": {"rolling_hash_before": "h", "selected": [1]}}
    assert ps.canonical(ev2)["payload"] == {"rolling_hash_before": "h", "selected": [1]}


def test_compare_json_detects_value_change(tmp_path):
    a = {"x": {"estimate": 0.1, "events_sha256_combined": "a"}, "y": [1, 2]}
    b = {"x": {"estimate": 0.1, "events_sha256_combined": "b"}, "y": [1, 2]}
    c = {"x": {"estimate": 0.1000001, "events_sha256_combined": "a"}, "y": [1, 2]}
    for n, o in (("a", a), ("b", b), ("c", c)):
        (tmp_path / f"{n}.json").write_text(json.dumps(o))
    assert ps.compare_json(str(tmp_path / "a.json"), str(tmp_path / "b.json"))["pass"]
    r = ps.compare_json(str(tmp_path / "a.json"), str(tmp_path / "c.json"))
    assert not r["pass"] and r["differences"] == ["x/estimate"]
