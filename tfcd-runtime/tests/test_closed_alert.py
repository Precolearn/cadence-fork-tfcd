"""Check the action, receipt clock, remembered voter and three-way decomposition."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_closed_alert as audit
import closed_alert_eval as generate
import closed_alert_scores as score
from single_fault_eval import mask


def example(name="C", fault=-1, disagree=False, drop=False):
    # Two early wrong answers are known after issuing t=5.
    y = np.zeros(680, bool)
    y[:2] = True
    row = np.zeros((12, 680), bool)
    row[1] = mask("delayed", 1, 0)
    arrived = row[1].copy()
    arrived[676:] = False
    if fault >= 0:
        arrived[fault] = False
    row[3] = arrived
    if drop:
        row[4, 1] = True
        row[3, 1] = False
    row[10, (7 if drop or fault in (0, 1) else 6) :] = True
    if fault not in (0, 1) and not (drop and name == "K"):
        row[11, 6:13] = True
    if disagree:
        row[8, 9] = True
    if name == "G":
        row[9] = row[10]
    elif name not in "AD":
        row[9] = row[11] & row[10]
        if name == "E":
            row[9] &= row[8]
    row[0] = row[8] & row[9]
    row[5] = (row[0] == y) & arrived
    row[3] &= row[0] == row[4]
    row[6] = row[5] & row[3]
    return row, y, arrived


@pytest.mark.parametrize("name", list("ABCDEFGK"))
@pytest.mark.parametrize("disagree", [False, True])
def test_admit_only_matched_replay(name, disagree):
    row, y, arrived = example(name, disagree=disagree)
    tape = np.stack([row] * 8)
    assert np.array_equal(arrived, score.validate(row, name, tape, y, 1, -1))
    assert np.array_equal(arrived, audit.controls(row, name, 1, -1, y, tape))
    assert row[9, 6] == (name in "BCFGK")
    assert row[0, 9] == (disagree and name not in "AD")


@pytest.mark.parametrize("name", ["K", "C"])
def test_dropped_failure_still_seen_by_n2(name):
    row, y, arrived = example(name, drop=True)
    tape = np.stack([row] * 8)
    assert np.array_equal(score.validate(row, name, tape, y, 1, -1), arrived)
    assert row[11, 6] == (name == "C")
    assert not row[9, 6] and row[9, 7] == (name == "C")
    assert np.array_equal(audit.controls(row, name, 1, -1, y, tape), arrived)


@pytest.mark.parametrize("fault", [0, 1, 8])
def test_absence_is_not_a_failure(fault):
    row, y, arrived = example(fault=fault)
    tape = np.stack([row] * 8)
    assert np.array_equal(arrived, score.validate(row, "C", tape, y, 1, fault))
    assert np.array_equal(arrived, audit.controls(row, "C", 1, fault, y, tape))
    assert row[11].sum() == (7 if fault == 8 else 0)
    assert not row[3:7, fault].any()


@pytest.mark.parametrize(
    "channel,t",
    [(0, 9), (1, 77), (3, 0), (4, 676), (5, 1), (6, 0), (8, 0), (9, 6), (10, 5), (11, 5), (11, 13)],
)
def test_detect_counterfeit_control(channel, t):
    row, y, _ = example()
    tape = np.stack([row] * 8)
    row[channel, t] ^= True
    with pytest.raises(RuntimeError):
        score.validate(row, "C", tape, y, 1, -1)


@pytest.mark.parametrize("name,source", [("B", 0), ("D", 2)])
def test_crossed_schedule_requires_the_right_reference(name, source):
    row, y, _ = example(name)
    tape = np.stack([row] * 8)
    tape[source, 1, 65] = False
    with pytest.raises(RuntimeError, match="query"):
        score.validate(row, name, tape, y, 1, -1)


def test_decomposition_has_signed_interaction():
    v = np.array([[10, 20, 18], [13, 20, 18], [7, 16, 13], [9, 16, 15]])
    assert score.partition(v) == [[3, 0, 0], [-1, -4, -3], [-5, 0, -2], [-3, -4, -5]]
    assert score.partition(v) == audit.decomposition(v.tolist())


def test_never_and_current():
    assert score.first(np.array([False, False])) == -1
    assert score.first(np.array([True, False])) == 0
    assert score.first(np.array([False, True])) == 1


def test_dispute_is_not_a_normal_trial():
    rows = []
    for i in range(82):
        v = np.zeros((8, 14), int)
        v[2, 0] = 1 if i == 0 else 0
        if i == 81:
            v[2, [0, 10, 11]] = [-100, -5, 4]
        rows.append(
            dict(
                values=v.tolist(),
                phase=(i // 20) % 4,
                static=0,
                later=int(v[1, 0] - v[0, 0]),
                parts=score.partition(v),
            )
        )
    out = score.assess(rows)
    assert out["passed"] and out["groups"]["normal"]["n"] == 81
    assert out["groups"]["dispute"]["broken"][2] == 1
    rows[1]["values"][2][1] = 1
    assert not score.assess(rows)["checks"]["queries"]


def test_wrong_variant_rejected():
    with pytest.raises(RuntimeError, match="arm"):
        generate.instrument("future")
