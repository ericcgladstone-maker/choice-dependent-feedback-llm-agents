"""Reasons-omitted check: G, departure and exploration, W4 plain minus W4 (protocol 8a, decision log 10.37)."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("ea", Path(__file__).resolve().parents[1] / "scripts" / "evaluation_analysis.py")
ea = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ea)


def test_reason_free_contrasts_defined():
    names = {k for k in ea.MODULES if k.startswith("reason_free_")}
    assert names == {"reason_free_G", *(f"reason_free_{k}" for k in ea.DEP)}
    for k in names:
        coefs, _ = ea.MODULES[k]
        assert coefs == {"W4@plain": 1, "W4": -1}
    assert ea.MODULES["reason_free_omit_any"][1] == "omit_any"
    assert ea.MODULES["reason_free_first_ever_peers_eq_all"][1] == "first_ever_peers_eq_all"


def test_reason_free_seed_values_plain_minus_standard():
    rows = [{"seed": 1, "label": "W4", "row": {"omit_any": 0.2, "G": 0.1}},
            {"seed": 1, "label": "W4@plain", "row": {"omit_any": 0.5, "G": 0.3}},
            {"seed": 2, "label": "W4", "row": {"omit_any": 0.4}},  # seed without the plain arm is excluded
            {"seed": 3, "label": "W4@phase", "row": {"omit_any": 0.9}},
            {"seed": 3, "label": "W4@plain", "row": {"omit_any": 0.1}}]  # phase world is not the comparator
    coefs, outc = ea.MODULES["reason_free_omit_any"]
    v = ea.seed_values(rows, coefs, outc)
    assert set(v) == {1} and abs(v[1] - 0.3) < 1e-12


def test_other_modules_unchanged():
    assert ea.MODULES["reason_free_G"] == ({"W4@plain": 1, "W4": -1}, "G")
    assert ea.MODULES["psi_SF"] == ({"W4": 1, "W1": -1, "W6": -1, "W3": 1}, "G")
    assert len([k for k in ea.MODULES if not k.startswith("reason_free_")]) == 12
