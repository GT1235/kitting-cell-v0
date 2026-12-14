"""Unit tests for the failure labeller and stats.  python -m pytest eval/tests -q"""
import copy

import pytest

from eval.metrics import EpisodeTracker, wilson_ci
from eval.run import main


def part(pid=0, **kw):
    p = dict(id=pid, type="red_cube", pos=(0.0, 0.0, 0.0), held=False, slot=None, correct_slot=False,
             seated=False, on_table=True, is_distractor=False)
    p.update(kw)
    return p


def info(t, parts, collision=False, grasp=False):
    return dict(sim_time=t, parts=copy.deepcopy(parts), collision=collision, grasp_attempted=grasp)


def run(seq):
    tr = EpisodeTracker(settle_steps=2, grasp_steps=2)
    tr.reset_batch(seq[0])
    for i in seq[1:]:
        tr.update(i)
    return tr.summary()


PLACED = dict(slot=0, correct_slot=True, seated=True)


def test_wilson_known_values():
    lo, hi = wilson_ci(45, 50)
    assert lo == pytest.approx(0.7864, abs=1e-3) and hi == pytest.approx(0.9565, abs=1e-3)
    assert wilson_ci(0, 50)[0] == 0.0 and wilson_ci(50, 50)[1] == pytest.approx(1.0)


def test_success():
    s = run([info(0, [part()]), info(1, [part(held=True)]), info(2, [part(**PLACED)])])
    assert s["success"] and s["label"] == "success" and s["n_placed"] == 1


def test_missed_grasp_then_timeout():
    seq = [info(0, [part()]), info(1, [part()], grasp=True)] + [info(t, [part()]) for t in range(2, 6)]
    s = run(seq)
    assert s["label"] == "missed_grasp" and s["events"]["missed_grasp"] == 1


def test_missed_grasp_recovered():
    seq = [info(0, [part()]), info(1, [part()], grasp=True)] + [info(t, [part()]) for t in range(2, 5)]
    seq += [info(5, [part(held=True)], grasp=True), info(6, [part(**PLACED)])]
    s = run(seq)
    assert s["success"] and s["events"]["missed_grasp"] == 1 and s["recoveries"] == 1


def test_drop_on_table():
    seq = [info(0, [part()]), info(1, [part(held=True)])] + [info(t, [part()]) for t in range(2, 6)]
    s = run(seq)
    assert s["label"] == "drop" and s["events"]["drop"] == 1


def test_off_table_is_drop():
    s = run([info(0, [part()]), info(1, [part(held=True)]), info(2, [part(on_table=False)])])
    assert s["label"] == "drop"


def released_into(**slot):
    return [info(0, [part()]), info(1, [part(held=True)]), info(2, [part(held=True, **slot)])] + \
        [info(t, [part(**slot)]) for t in range(3, 7)]


def test_wrong_slot_and_misaligned():
    s = run(released_into(slot=3, correct_slot=False, seated=True))
    assert s["label"] == "wrong_slot" and s["events"]["wrong_slot"] == 1
    s = run(released_into(slot=0, correct_slot=True, seated=False))
    assert s["label"] == "misaligned" and s["events"]["misaligned"] == 1


def test_slot_while_held_and_seat_flicker_is_not_a_failure():
    seq = [info(0, [part()]), info(1, [part(held=True)]), info(2, [part(held=True, slot=0, correct_slot=True)]),
           info(3, [part(held=True, **PLACED)]), info(4, [part(slot=0, correct_slot=True)])] + \
        [info(t, [part(**PLACED)]) for t in range(5, 9)]
    s = run(seq)
    assert s["success"] and sum(s["events"].values()) == 0


def test_collision_takes_priority():
    s = run([info(0, [part()]), info(1, [part()], collision=True), info(2, [part()], collision=True),
             info(3, [part(slot=0, correct_slot=True, seated=False)])])
    assert s["label"] == "collision" and s["events"]["collision"] == 1


def test_distractor_must_be_left_alone():
    d = part(1, type="distractor", is_distractor=True)
    ok = run([info(0, [part(), d]), info(1, [part(**PLACED), d])])
    assert ok["success"] and ok["n_target"] == 1
    bad = run([info(0, [part(), d]), info(1, [part(**PLACED), {**d, "slot": 2, "seated": True}])])
    assert bad["label"] == "wrong_slot"


def test_held_at_end_is_timeout():
    s = run([info(0, [part()]), info(1, [part(held=True)])])
    assert not s["success"] and s["label"] == "timeout"


def test_end_to_end_stub_is_deterministic(tmp_path):
    args = ["--policy", "expert", "--stub", "--episodes", "3", "--conditions", "nominal", "distractor", "--dataset-log",
            "--long-run-minutes", "1", "--videos", "1"]
    main(args + ["--out", str(tmp_path / "a")])
    main(args + ["--out", str(tmp_path / "b")])
    a = (tmp_path / "a/results/episodes_expert.csv").read_text()
    assert a == (tmp_path / "b/results/episodes_expert.csv").read_text()
    assert len(list((tmp_path / "a/plots").glob("*.png"))) == 4
    assert len(list((tmp_path / "a/videos").glob("*.mp4"))) >= 1
