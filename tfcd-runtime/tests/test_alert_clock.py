"""Check between-person and within-person alert shifts, denominators and integer weights."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from collections import Counter
from itertools import product

from alert_clock_scores import controls, distribution, rotate, temporal
from check_alert_clock import clocks, support
from check_alert_clock import product as multiply


@pytest.mark.parametrize("shift", [0, 1, 2, 3, 7, 11, 17, 18, 19])
def test_shift_places_alarm_in_all_four_phases(shift):
    raw = np.zeros((80, 6, 680), bool)
    raw[:, 0] = True
    alarms = np.zeros((80, 680), bool)
    for p in range(4):
        alarms[20 * p, 12 + p] = True
        raw[20 * p + shift, 2, 12 + p] = True
    result = controls(raw, alarms)
    assert [r[0] for r in result["scores"]] == [4] * 80
    assert [r[2] for r in result["scores"]] == [4 * int(j == shift) for j in range(80)]
    assert result["personal"] == (shift == 0)


def test_always_on_says_nothing_about_identity():
    raw = np.zeros((80, 6, 680), bool)
    raw[3, 2, 101] = True
    raw[23, 2, 101] = True
    activity = np.zeros((80, 680), bool)
    activity[:20, 101] = True
    out = controls(raw, activity)
    assert not out["personal"] and {q[2] for q in out["scores"][:20]} == {1}
    rows = [[set(np.flatnonzero(mask)) for mask in frame] for frame in raw]
    alarms = [set(np.flatnonzero(a)) for a in activity]
    assert support(rows, alarms, 2, out["scores"]) == [2, 1, 1, 0]


@pytest.mark.parametrize("person", [0, 1, 17, 19])
@pytest.mark.parametrize("change", [-1, 1])
def test_shifted_extra_record_bound_to_founder(person, change):
    raw = np.zeros((81, 6, 680), bool)
    a = np.zeros((81, 680), bool)
    raw[person, 2, 0] = True
    raw[80, 2 if change > 0 else 3, 0] = True
    a[[person, 80], 0] = True
    result = rotate(raw, a)
    assert result == clocks(
        [[set(np.flatnonzero(m)) for m in row] for row in raw], [set(np.flatnonzero(r)) for r in a]
    )
    assert result["observed"] == 1 + change and result["grouped"]["total"] == 680**20
    group = dict(result["grouped"]["counts"])
    assert (group == {k: v * 680**19 for k, v in result["common"]["counts"]}) == (person == 17)
    assert result["lower"] == ([1, 680] if change == 1 else None)


@pytest.mark.parametrize(
    "start,band",
    [
        (140, 0),
        (159, 0),
        (160, 1),
        (164, 1),
        (165, 2),
        (171, 2),
        (172, 3),
        (179, 3),
        (180, 4),
        (201, 4),
        (202, 5),
        (221, 5),
        (222, 6),
    ],
)
def test_time_edges(start, band):
    raw = np.ones((1, 6, 680), bool)
    active = np.zeros((1, 680), bool)
    active[0, start] = True
    d = temporal(raw, active, [160])
    assert sum(row[0] for row in d["windows"]) == 680
    assert [row[2] for row in d["windows"]] == [int(k == band) for k in range(7)]
    length = min(13, 222 - start)
    assert d["first"][0][0] == ([start - 159, length, length] if 160 <= start < 222 else [0, 0, 0])


def test_onsets_are_not_equal_to_alarm_duration():
    raw = np.ones((1, 6, 680), bool)
    a = np.zeros((1, 680), bool)
    a[0, [0, 1, 2, 679]] = True
    d = temporal(raw, a, [160])
    assert d["onset"] == [[1, 1]] * 12 + [[2, 2]] + [[1, 1]] * 12
    with pytest.raises(RuntimeError, match="cuts"):
        temporal(raw, a, [160, 171])


def test_signed_distribution_counts_ties_and_total_mass():
    groups = [[-2, -2, 0, 1], [0, 1, 1, 2], [-1, 0]]
    reference = Counter(map(sum, product(*groups)))
    assert multiply(list(map(Counter, groups))) == reference
    assert distribution({-1: 1, 0: 2, 2: 1}, 0) == dict(
        counts=[[-1, 1], [0, 2], [2, 1]], total=4, mean=[1, 4], tail=[3, 4]
    )
    assert multiply([{0: 2**50}] * 4) == {0: 2**200}
