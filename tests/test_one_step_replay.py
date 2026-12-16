"""One-step replay: re-rendering changes only check-record tallies (protocol 8a, decision log 10.37)."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("osr", Path(__file__).resolve().parents[1] / "scripts" / "one_step_replay.py")
osr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(osr)

VIEW = """Round 11.

Check record, one symbol per round: 1 checked and right, 0 checked and wrong, . not checked.
VS 11011110.. (6/8)
RL 1101111111 (9/10)
EE 01010111.0 (5/9)
You 0011011011 (6/10)

Consulted by you, one symbol per round: x consulted, - not consulted.
VS x----xx---
RL -xx-xxxxxx (not a tally row)

Choose exactly 3 different analysts from: VS, RL, EE. You cannot choose yourself. (1/2)"""


def test_rerender_phase_tallies_only():
    new = osr.rerender(VIEW, 9)
    a, b = VIEW.split("\n"), new.split("\n")
    assert len(a) == len(b)
    changed = [(x, y) for x, y in zip(a, b) if x != y]
    assert [y for _, y in changed] == ["VS 11011110.. (rounds 1-8: 6 of 8 | rounds 9-10: 0 of 0)",
                                       "RL 1101111111 (rounds 1-8: 7 of 8 | rounds 9-10: 2 of 2)",
                                       "EE 01010111.0 (rounds 1-8: 5 of 8 | rounds 9-10: 0 of 1)",
                                       "You 0011011011 (rounds 1-8: 4 of 8 | rounds 9-10: 2 of 2)"]
    assert b[-1] == a[-1] and b[-3] == a[-3]


def test_block_extraction():
    blk = osr.block(VIEW).split("\n")
    assert blk[0] == osr.HEADER and len(blk) == 5 and blk[-1].startswith("You ")


def test_short_rows_single_phase():
    v = osr.HEADER + "\nAB 101 (2/3)\nYou  (0/0)"
    assert osr.rerender(v, 9).split("\n")[1:] == ["AB 101 (rounds 1-3: 2 of 3)", "You  (0 of 0)"]
