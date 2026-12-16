"""Classification rules of the evaluation protocol, section 7 (decision log 10.34)."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("ea", Path(__file__).resolve().parents[1] / "scripts" / "evaluation_analysis.py")
ea = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ea)


def d(*ivs):
    return dict(zip(ea.PRIMARY_REFS, ivs))


def test_classes():
    assert ea.benchmark_class([0.001, 0.01], d([0.01, 0.02], [0.01, 0.02], [0.01, 0.02]))["class"] == "A"
    assert ea.benchmark_class([-0.004, 0.003], d([0.004, 0.02], [0.006, 0.02], [0.001, 0.02]))["class"] == "B0"
    b = ea.benchmark_class([-0.009, -0.002], d([0.001, 0.005], [0.002, 0.005], [0.0005, 0.004]))
    assert b["class"] == "B-" and b["also_equivalent"]
    assert ea.benchmark_class([-0.04, -0.03], d([-0.02, -0.01], [-0.02, -0.005], [-0.03, -0.01]))["class"] == "D"
    assert ea.benchmark_class([-0.02, -0.01], d([-0.004, 0.003], [-0.002, 0.005], [-0.005, 0.001]))["class"] == "C"
    assert ea.benchmark_class([-0.03, 0.02], d([-0.02, 0.02], [-0.01, 0.01], [-0.02, 0.01]))["class"] == "inconclusive"
    # above two learners, not the third: not B
    assert ea.benchmark_class([-0.01, 0.0], d([0.001, 0.01], [0.001, 0.01], [-0.001, 0.01]))["class"] == "inconclusive"


def test_replication_bounds():
    above = d([0.001, 0.02], [0.002, 0.03], [0.0001, 0.02])
    straddle = d([-0.01, 0.02], [0.002, 0.03], [0.001, 0.02])
    below = d([-0.01, -0.001], [0.002, 0.03], [0.001, 0.02])
    assert ea.satisfies("B-", [-0.01, -0.001], above)
    assert not ea.satisfies("B0", [-0.01, 0.01], straddle) and not ea.excludes("B0", [-0.01, 0.01], straddle)
    assert ea.excludes("B0", [-0.01, 0.01], below)
    assert ea.excludes("A", [-0.02, 0.0], above) and ea.satisfies("A", [0.001, 0.02], above)


def test_persistence_and_intervals():
    m = ea.MARGIN_G
    assert ea.persistence_class(d([0.01, 0.02], [0.001, 0.03], [0.02, 0.04]))["class"] == "above every learner"
    assert ea.persistence_class(d([-m / 2, m / 2], [-m / 3, m / 3], [-m / 4, m / 4]))["class"].startswith("equivalent")
    iv = {"boot95": [0.0, 1.0], "t95": [-0.1, 0.9], "boot_look_adjusted": [-0.2, 1.2]}
    assert ea.used_interval("haiku", iv) == [-0.2, 1.2]
    assert ea.used_interval("terra", iv) == [-0.1, 1.0]
